package session

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// A session's durable identity is its artifact. A transfer between two dsh-go
// homes is a file-level operation: one session becomes one complete archive file
// (see the sessiontransfer package) and comes back as one complete archive. This
// file owns the store-level primitives those operations are built from: reading
// a consistent snapshot, rewriting a log's identity and cwd, creating a session
// from rewritten log bytes, and deleting one.
//
// Chunking, progress, cross-server idempotent retry and the decision of what to
// move are deliberately NOT here: they belong to the caller, not to the
// runner's storage.

var (
	// ErrSessionExists reports that an import target id is already taken.
	ErrSessionExists = errors.New("session: session already exists")
	// ErrCwdMissing reports that an import target directory does not exist and
	// the caller did not ask to create it.
	ErrCwdMissing = errors.New("session: cwd does not exist")
	// ErrCwdInvalid reports an import target cwd that is not an absolute path.
	ErrCwdInvalid = errors.New("session: cwd must be an absolute path")
)

// Snapshot is one session's complete durable state as read for export: the
// decoded header and events, the raw artifact bytes, the session's current
// working directory and the artifact encoding.
//
// It is taken under the session's write lease (Store.Open), so a second process
// cannot append while the artifact is read, and the handle's own lock is held
// across the read so an append in this process cannot land between the read and
// the state derived from it.
type Snapshot struct {
	ID       string
	Header   Header
	Cwd      string
	Encoding Compression
	Log      []byte
	LastSeq  int64
	Events   []Event
}

// ExportSnapshot reads one session's complete durable state.
//
// It refuses a session it cannot lease (ErrAlreadyOwned from another process)
// and a session that does not exist (ErrNotFound). A caller that also serves
// agent turns checks the runner's busy state first; the lease is the storage
// level guard the command line has.
func (s *Store) ExportSnapshot(ctx context.Context, id string) (Snapshot, error) {
	if err := ctx.Err(); err != nil {
		return Snapshot{}, err
	}
	normalized := NormalizeSessionID(id)
	if normalized == "" {
		return Snapshot{}, ErrNotFound
	}
	opened, err := s.Open(normalized)
	if err != nil {
		return Snapshot{}, err
	}
	opened.mu.Lock()
	raw, readErr := os.ReadFile(opened.path)
	compression := opened.compression
	opened.mu.Unlock()
	if readErr != nil {
		return Snapshot{}, fmt.Errorf("session: read artifact: %w", readErr)
	}
	header, events, _, err := decodeArtifact(raw, compression)
	if err != nil {
		return Snapshot{}, err
	}
	lastSeq := int64(-1)
	if len(events) > 0 {
		lastSeq = events[len(events)-1].Seq
	}
	cwd := header.Cwd
	for _, event := range events {
		if event.Type != EventWorkingDirectoryChange {
			continue
		}
		var payload struct {
			Cwd string `json:"cwd"`
		}
		if json.Unmarshal(event.Data, &payload) == nil && payload.Cwd != "" {
			cwd = payload.Cwd
		}
	}
	return Snapshot{
		ID:       normalized,
		Header:   header,
		Cwd:      cwd,
		Encoding: compression,
		Log:      raw,
		LastSeq:  lastSeq,
		Events:   events,
	}, nil
}

// RewriteInput is the decoded source log whose identity becomes a new session.
type RewriteInput struct {
	Encoding Compression
	Header   Header
	// Cwd is the session's current working directory (not necessarily the
	// header's creation cwd): the path a working-directory/change event set last.
	Cwd     string
	Log     []byte
	LastSeq int64
}

// RewriteResult is the log and header re-encoded for the target session.
type RewriteResult struct {
	Log        []byte
	Header     Header
	SourceCwd  string
	CwdChanged bool
	LastSeq    int64
}

// RewriteLogIdentity rewrites an archive's session log for a new session id and
// working directory:
//
//   - the header id becomes newID;
//   - every cwd field that equals the session's source cwd becomes newCwd: the
//     header's cwd (when it is the source cwd) and the data.cwd of every
//     working-directory/change event naming the source cwd;
//   - every other event is copied byte for byte, and seq/time are untouched.
//
// The log is re-encoded with its original encoding (zstd frames or plain jsonl)
// and deterministic framing, so importing the same archive twice yields the same
// bytes.
func RewriteLogIdentity(in RewriteInput, newID, newCwd string) (RewriteResult, error) {
	newID = NormalizeSessionID(newID)
	if newID == "" {
		return RewriteResult{}, errors.New("session: new session id is required")
	}
	newCwd = normalizeCwd(newCwd)
	if newCwd == "" || !filepath.IsAbs(newCwd) {
		return RewriteResult{}, fmt.Errorf("%w: %q", ErrCwdInvalid, newCwd)
	}
	if in.Encoding != CompressionZstd && in.Encoding != CompressionNone {
		return RewriteResult{}, fmt.Errorf("session: unsupported encoding %q", in.Encoding)
	}
	plain, err := decodeLog(in.Log, in.Encoding)
	if err != nil {
		return RewriteResult{}, err
	}
	lines := splitLogLines(plain)
	if len(lines) == 0 {
		return RewriteResult{}, errors.New("session: empty session log")
	}
	header, err := DecodeHeader(lines[0])
	if err != nil {
		return RewriteResult{}, err
	}
	sourceCwd := normalizeCwd(in.Cwd)
	if sourceCwd == "" {
		sourceCwd = normalizeCwd(header.Cwd)
	}
	changed := !sameCwd(sourceCwd, newCwd)
	// The header's cwd is the creation directory; rewrite it only when it is
	// the source cwd. A session that moved after creation keeps its creation
	// directory as history, while its newest cwd event carries the target cwd.
	if sameCwd(header.Cwd, sourceCwd) || (header.Cwd == "" && sourceCwd == "") {
		header.Cwd = newCwd
	}
	header.ID = newID
	encodedHeader, err := EncodeHeader(header)
	if err != nil {
		return RewriteResult{}, err
	}

	var out bytes.Buffer
	if in.Encoding == CompressionZstd {
		encoder, err := newFrameEncoder()
		if err != nil {
			return RewriteResult{}, err
		}
		defer encoder.release()
		// Header alone in the first frame, matching the store's own layout.
		out.Write(encoder.compressFrame(append(append([]byte(nil), encodedHeader...), '\n')))
		const maxFramePlain = 256 << 10
		var batch bytes.Buffer
		flush := func() {
			if batch.Len() == 0 {
				return
			}
			out.Write(encoder.compressFrame(batch.Bytes()))
			batch.Reset()
		}
		for index := 1; index < len(lines); index++ {
			line := rewriteCwdEventLine(lines[index], sourceCwd, newCwd)
			batch.Write(line)
			batch.WriteByte('\n')
			if batch.Len() >= maxFramePlain {
				flush()
			}
		}
		flush()
	} else {
		out.Write(encodedHeader)
		out.WriteByte('\n')
		for index := 1; index < len(lines); index++ {
			out.Write(rewriteCwdEventLine(lines[index], sourceCwd, newCwd))
			out.WriteByte('\n')
		}
	}
	return RewriteResult{
		Log:        out.Bytes(),
		Header:     header,
		SourceCwd:  sourceCwd,
		CwdChanged: changed,
		LastSeq:    in.LastSeq,
	}, nil
}

// splitLogLines splits decoded log text into non-empty physical lines.
func splitLogLines(plain []byte) [][]byte {
	var lines [][]byte
	start := 0
	for index := 0; index <= len(plain); index++ {
		if index == len(plain) || plain[index] == '\n' {
			line := bytes.TrimRight(plain[start:index], "\r")
			if len(line) > 0 {
				lines = append(lines, line)
			}
			start = index + 1
		}
	}
	return lines
}

// rewriteCwdEventLine rewrites one event line whose working-directory/change
// data.cwd equals sourceCwd. Every other line — and every other event type — is
// returned unchanged, byte for byte.
func rewriteCwdEventLine(line []byte, sourceCwd, newCwd string) []byte {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(line, &envelope); err != nil {
		return line
	}
	var typ string
	if err := json.Unmarshal(envelope["type"], &typ); err != nil || typ != EventWorkingDirectoryChange {
		return line
	}
	var data map[string]json.RawMessage
	if err := json.Unmarshal(envelope["data"], &data); err != nil {
		return line
	}
	var cwd string
	if err := json.Unmarshal(data["cwd"], &cwd); err != nil || cwd == "" {
		return line
	}
	if !sameCwd(cwd, sourceCwd) || sameCwd(cwd, newCwd) {
		return line
	}
	enc, err := json.Marshal(newCwd)
	if err != nil {
		return line
	}
	data["cwd"] = enc
	newData, err := json.Marshal(data)
	if err != nil {
		return line
	}
	envelope["data"] = newData
	rewritten, err := json.Marshal(envelope)
	if err != nil {
		return line
	}
	return rewritten
}

// ImportSpec is one session materialized from an archive. Header and Log are the
// already-rewritten identity (id = ID, cwd = Cwd); when ContextMessage is
// non-empty it is appended as a system/message event after the log.
type ImportSpec struct {
	ID             string
	Cwd            string
	CreateCwd      bool
	Encoding       Compression
	Header         Header
	Log            []byte
	ContextMessage string
}

// publishImportedLocked writes a session's log into a temporary directory beside
// its final location and publishes it with one rename. The caller holds the
// id's open lock. It refuses an id or directory that already exists, so an
// import never overwrites a session.
func (s *Store) publishImportedLocked(id, cwd string, encoding Compression, log []byte) error {
	if _, err := s.logDir(id); err == nil {
		return fmt.Errorf("%w: %s", ErrSessionExists, id)
	} else if !errors.Is(err, ErrNotFound) {
		return err
	}
	dir, err := SessionDir(s.root, cwd, id)
	if err != nil {
		return err
	}
	projectDir := filepath.Dir(dir)
	if err := os.MkdirAll(projectDir, 0o700); err != nil {
		return fmt.Errorf("session: create project directory: %w", err)
	}
	tmpDir, err := os.MkdirTemp(projectDir, ".importing-"+id+"-")
	if err != nil {
		return fmt.Errorf("session: create import directory: %w", err)
	}
	cleanup := func() { _ = os.RemoveAll(tmpDir) }
	artifactPath := filepath.Join(tmpDir, GenerationName(FormatVersion, encoding))
	if err := os.WriteFile(artifactPath, log, 0o600); err != nil {
		cleanup()
		return fmt.Errorf("session: write imported log: %w", err)
	}
	if _, err := os.Stat(dir); err == nil {
		cleanup()
		return fmt.Errorf("%w: %s", ErrSessionExists, id)
	}
	if err := os.Rename(tmpDir, dir); err != nil {
		cleanup()
		if _, statErr := os.Stat(dir); statErr == nil {
			return fmt.Errorf("%w: %s", ErrSessionExists, id)
		}
		return fmt.Errorf("session: publish imported session: %w", err)
	}
	return nil
}

// CreateImported writes a session from rewritten log bytes and returns its open
// handle (the caller closes it, releasing the lease).
//
// The session directory is assembled out of tree and published with one rename,
// so an interrupted import never leaves a half-written session the list can see.
// An existing id is ErrSessionExists; a missing cwd is ErrCwdMissing unless
// CreateCwd asked for it to be made.
func (s *Store) CreateImported(ctx context.Context, spec ImportSpec) (*Session, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	id := NormalizeSessionID(spec.ID)
	if id == "" {
		return nil, errors.New("session: import needs a session id")
	}
	cwd := normalizeCwd(spec.Cwd)
	if cwd == "" || !filepath.IsAbs(cwd) {
		return nil, fmt.Errorf("%w: %q", ErrCwdInvalid, spec.Cwd)
	}
	if spec.Encoding != CompressionZstd && spec.Encoding != CompressionNone {
		return nil, fmt.Errorf("session: unsupported encoding %q", spec.Encoding)
	}
	header := spec.Header
	if NormalizeSessionID(header.ID) != id {
		return nil, fmt.Errorf("session: imported header id %q does not match the session id %q", header.ID, id)
	}

	if info, err := os.Stat(cwd); err != nil {
		if !os.IsNotExist(err) {
			return nil, fmt.Errorf("session: inspect cwd: %w", err)
		}
		if !spec.CreateCwd {
			return nil, fmt.Errorf("%w: %s", ErrCwdMissing, cwd)
		}
		if err := os.MkdirAll(cwd, 0o755); err != nil {
			return nil, fmt.Errorf("session: create cwd: %w", err)
		}
	} else if !info.IsDir() {
		return nil, fmt.Errorf("%w: %s is not a directory", ErrCwdInvalid, cwd)
	}

	// Publish the directory under this id's lock, then release the lock before
	// opening: Store.Open takes the same per-id lock, and Store.openLock is not
	// reentrant.
	lock := s.openLock(id)
	lock.Lock()
	publishErr := s.publishImportedLocked(id, cwd, spec.Encoding, spec.Log)
	lock.Unlock()
	if publishErr != nil {
		return nil, publishErr
	}

	opened, err := s.Open(id)
	if err != nil {
		return nil, err
	}
	if message := strings.TrimSpace(spec.ContextMessage); message != "" {
		if _, err := opened.AppendSurface(EventSystemMessage, map[string]any{
			"turn": contextTurn(opened),
			"step": 1,
			"message": map[string]any{
				"role": "system",
				"id":   NewID(),
				"content": []any{
					map[string]any{"type": "text", "text": message},
				},
				"source": map[string]any{"kind": "session-transfer"},
			},
		}); err != nil {
			return nil, err
		}
	}
	return opened, nil
}

// contextTurn is the number the context message names: the newest turn the log
// already recorded (0 when the session has not opened a turn yet), so the row
// carries the same turn/step shape as every other system message.
func contextTurn(opened *Session) int {
	turn := 0
	for _, event := range opened.Events(EventTurnStart) {
		var data struct {
			Turn int `json:"turn"`
		}
		if json.Unmarshal(event.Data, &data) == nil && data.Turn > turn {
			turn = data.Turn
		}
	}
	return turn
}

// DeleteSession removes one session's directory and returns whether one was
// removed (false when the session was already absent).
//
// A session opened by this process is closed first; a write lease held by
// another process is ErrAlreadyOwned (the caller reports "in use"). The
// directory is renamed into the store's trash namespace before it is removed, so
// a crash mid-delete leaves no half-deleted session that a list could show and
// the next delete call sweeps the trash away.
func (s *Store) DeleteSession(ctx context.Context, id string) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	normalized := NormalizeSessionID(id)
	if normalized == "" {
		return false, errors.New("session: session id is required")
	}
	lock := s.openLock(normalized)
	lock.Lock()
	defer lock.Unlock()

	s.mu.Lock()
	opened := s.open[normalized]
	delete(s.open, normalized)
	s.mu.Unlock()
	if opened != nil {
		if err := opened.Close(); err != nil {
			return false, err
		}
	}
	sweepTrash(s.root)

	dir, err := s.logDir(normalized)
	if err != nil {
		if errors.Is(err, ErrNotFound) {
			return false, nil
		}
		return false, err
	}
	hold, err := acquireLease(dir, normalized)
	if err != nil {
		return false, err
	}
	trash := filepath.Join(s.root, ".trash-"+normalized+"-"+NewID())
	if err := os.Rename(dir, trash); err != nil {
		_ = hold.release()
		return false, fmt.Errorf("session: move session to trash: %w", err)
	}
	_ = hold.release()
	if err := os.RemoveAll(trash); err != nil {
		return true, fmt.Errorf("session: remove trashed session: %w", err)
	}
	return true, nil
}

// sweepTrash removes directories an earlier delete renamed but did not get to
// erase. It is best effort: a leftover trash directory is not a session.
func sweepTrash(root string) {
	entries, err := os.ReadDir(root)
	if err != nil {
		return
	}
	for _, entry := range entries {
		name := entry.Name()
		if !strings.HasPrefix(name, ".trash-") {
			continue
		}
		_ = os.RemoveAll(filepath.Join(root, name))
	}
}
