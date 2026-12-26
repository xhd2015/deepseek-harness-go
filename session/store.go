package session

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

// ErrNotFound reports an unknown session id.
var ErrNotFound = errors.New("session: not found")

// Store owns the sessions under one root directory.
type Store struct {
	root         string
	compression  Compression
	sessionBytes int
	idleTTL      time.Duration
	idleTimer    *time.Timer
	closed       bool
	openLocks    [64]sync.Mutex
	readSlots    chan struct{}

	mu       sync.Mutex
	createMu sync.Mutex
	open     map[string]*Session
}

// Config configures a Store.
type Config struct {
	// Root is the sessions directory. Required.
	Root string
	// Compression selects the physical encoding for sessions this store
	// creates. Empty detects an existing root and otherwise uses zstd.
	Compression Compression
	// SessionBytes limits retained read batches and the size of an event read.
	// A zero value uses 32 MiB.
	SessionBytes int
	// IdleTTL is the idle lifetime of a session handle. Zero uses ten minutes.
	IdleTTL time.Duration
}

// NewStore prepares root and returns a store that writes zstd, matching the
// DeepSeek Harness default.
func NewStore(root string) (*Store, error) {
	return NewStoreWithConfig(Config{Root: root})
}

// NewStoreWithConfig prepares root and returns a store.
func NewStoreWithConfig(cfg Config) (*Store, error) {
	if strings.TrimSpace(cfg.Root) == "" {
		return nil, errors.New("session: root directory is required")
	}
	abs, err := filepath.Abs(cfg.Root)
	if err != nil {
		return nil, fmt.Errorf("session: resolve root: %w", err)
	}
	compression := cfg.Compression
	if compression == "" {
		detected, err := detectCompression(abs)
		if err != nil {
			return nil, err
		}
		compression = detected
	}
	if compression != CompressionZstd && compression != CompressionNone {
		return nil, fmt.Errorf("session: unknown compression %q", compression)
	}
	if err := os.MkdirAll(abs, 0o700); err != nil {
		return nil, fmt.Errorf("session: create root: %w", err)
	}
	if cfg.SessionBytes < 0 || (cfg.SessionBytes > 0 && cfg.SessionBytes < 4<<20) {
		return nil, fmt.Errorf("session: read budget must be at least 4 MiB")
	}
	if cfg.IdleTTL < 0 {
		return nil, fmt.Errorf("session: idle lifetime must be positive")
	}
	if cfg.SessionBytes == 0 {
		cfg.SessionBytes = defaultSessionBytes
	}
	if cfg.IdleTTL == 0 {
		cfg.IdleTTL = 10 * time.Minute
	}
	return &Store{root: abs, compression: compression, open: map[string]*Session{},
		sessionBytes: cfg.SessionBytes, idleTTL: cfg.IdleTTL, readSlots: make(chan struct{}, 4)}, nil
}

// detectCompression inspects an existing root and answers the encoding a session
// created now should use.
//
// It counts every artifact and picks the majority. It used to return the first
// artifact it met, which made a new session's encoding depend on directory-name
// order: the same home answered "jsonl" or "zstd" depending on whether the one
// zstd project sorted before the jsonl ones, so a home could drift to a second
// encoding on its own after a directory was renamed. A count has no such
// dependency, and for a home that is genuinely one encoding it answers that
// encoding, which is the case that matters.
//
// A home holding a minority encoding is not an error: every read path decodes an
// artifact by its own encoding, so those sessions keep working and keep their
// format. Only sessions created from now on follow this answer. The minority is
// reported on stderr, because it is the one thing an operator can act on.
func detectCompression(root string) (Compression, error) {
	projects, err := os.ReadDir(root)
	if err != nil {
		if os.IsNotExist(err) {
			return CompressionZstd, nil
		}
		return "", fmt.Errorf("session: list root: %w", err)
	}
	var zstd, plain int
	for _, project := range projects {
		if !project.IsDir() {
			continue
		}
		projectPath := filepath.Join(root, project.Name())
		sessions, err := os.ReadDir(projectPath)
		if err != nil {
			continue
		}
		for _, dir := range sessions {
			if !dir.IsDir() {
				continue
			}
			entries, err := os.ReadDir(filepath.Join(projectPath, dir.Name()))
			if err != nil {
				continue
			}
			for _, entry := range entries {
				// Count every generation, not one per session: an interrupted
				// re-encode leaves both, and the artifact that will be read is
				// the highest generation, so generations are what the count is
				// about.
				if _, compression, ok := ParseGenerationName(entry.Name()); ok {
					if compression == CompressionZstd {
						zstd++
					} else {
						plain++
					}
				}
			}
		}
	}
	switch {
	case zstd == 0 && plain == 0:
		// An empty root has no history to keep.
		return CompressionZstd, nil
	case zstd > plain:
		warnMinorityEncoding(root, plain, "jsonl", zstd, "zstd")
		return CompressionZstd, nil
	default:
		warnMinorityEncoding(root, zstd, "zstd", plain, "jsonl")
		return CompressionNone, nil
	}
}

// warnMinorityEncoding reports artifacts whose encoding differs from the one new
// sessions will use. It is a warning and not a refusal: those sessions are
// readable and keep their own format.
func warnMinorityEncoding(root string, minority int, minorityName string, majority int, majorityName string) {
	if minority == 0 {
		return
	}
	fmt.Fprintf(os.Stderr,
		"warning: %s holds %d %s and %d %s artifacts; new sessions will be written as %s, "+
			"and the existing %s logs keep their own encoding\n",
		root, minority, minorityName, majority, majorityName, majorityName, minorityName)
}

// Root returns the absolute sessions root.
func (s *Store) Root() string { return s.root }

// Compression returns the encoding this store writes.
func (s *Store) Compression() Compression { return s.compression }

// Create writes a new session log and returns the opened session.
func (s *Store) Create(cwd, agentPreset string) (*Session, error) {
	return s.create(cwd, agentPreset, "")
}

// CreateWithID is Create with a caller-supplied id. Retrying with the same
// id and cwd while the session is still blank returns the existing session,
// which lets clients safely retry a create whose response they lost.
func (s *Store) CreateWithID(cwd, agentPreset, id string) (*Session, error) {
	id = strings.TrimSpace(id)
	if id == "" {
		return nil, errors.New("session: id is required")
	}
	if len(id) > 256 {
		return nil, fmt.Errorf("session: invalid id %q", id)
	}
	return s.create(cwd, agentPreset, NormalizeSessionID(id))
}

func (s *Store) create(cwd, agentPreset, forcedID string) (*Session, error) {
	s.createMu.Lock()
	defer s.createMu.Unlock()

	id := forcedID
	if id == "" {
		id = SessionPrefix + NewID()
	}
	if strings.TrimSpace(cwd) == "" {
		if current, err := os.Getwd(); err == nil {
			cwd = current
		}
	}
	cwd = normalizeCwd(cwd)
	dir, err := SessionDir(s.root, cwd, id)
	if err != nil {
		return nil, err
	}
	if forcedID != "" {
		if _, err := os.Stat(dir); err == nil {
			// A client that retries create with the same id must observe the
			// session it already made, not a spurious "already exists" error.
			// Only a still-blank session in the same cwd is reused; a session
			// that already has history is never silently reopened as new.
			existing, openErr := s.Open(forcedID)
			if openErr == nil && existing.LastSeq() < 0 &&
				sameCwd(existing.Cwd(), cwd) && existing.Header().AgentPreset == agentPreset {
				return existing, nil
			}
			return nil, fmt.Errorf("session: session %s already exists", forcedID)
		} else if !os.IsNotExist(err) {
			return nil, fmt.Errorf("session: inspect session directory: %w", err)
		}
	}
	header := Header{
		Type:        "session",
		Version:     FormatVersion,
		ID:          id,
		CreatedAt:   time.Now().UnixMilli(),
		Cwd:         cwd,
		IsSeeded:    false,
		AgentPreset: agentPreset,
	}
	hold, err := acquireLease(dir, id)
	if err != nil {
		return nil, err
	}
	path := filepath.Join(dir, GenerationName(FormatVersion, s.compression))
	file, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		_ = hold.release()
		return nil, fmt.Errorf("session: create log: %w", err)
	}
	line, err := EncodeHeader(header)
	if err != nil {
		file.Close()
		_ = hold.release()
		return nil, fmt.Errorf("session: encode header: %w", err)
	}
	encoder, err := newFrameEncoder()
	if err != nil {
		file.Close()
		_ = hold.release()
		return nil, err
	}
	var first []byte
	if s.compression == CompressionZstd {
		first = encoder.CompressFrame(append(line, '\n'))
	} else {
		first = append(line, '\n')
	}
	if _, err := file.Write(first); err != nil {
		encoder.Close()
		file.Close()
		_ = hold.release()
		return nil, fmt.Errorf("session: write header: %w", err)
	}
	if err := file.Sync(); err != nil {
		encoder.Close()
		file.Close()
		_ = hold.release()
		return nil, fmt.Errorf("session: sync log: %w", err)
	}
	opened, err := newSession(s, dir, path, header, s.compression, file, encoder, hold)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	s.trackLocked(opened)
	s.mu.Unlock()
	return opened, nil
}

// CreateSeeded writes a fork child that inherits an exact event prefix. The
// header records the parent lineage, and the inherited cut is marked in the log
// by a session/end-seed event carrying inherited:true.
func (s *Store) CreateSeeded(cwd string, parent Header, events []Event) (*Session, error) {
	return s.createSeeded(cwd, parent, func(child *Session) error {
		if len(events) == 0 {
			return nil
		}
		_, err := child.AppendEvents(events)
		return err
	})
}

// Fork copies an inclusive durable prefix in bounded batches.
func (s *Store) Fork(ctx context.Context, cwd string, source *Session, through int64) (*Session, error) {
	return s.createSeeded(cwd, source.Header(), forkSeed(ctx, source, through, nil))
}

// ForkSideChat creates a side-chat child seeded at through. It uses the DSH
// side origin and inherits the source's workspace and agent preset without
// carrying its delegation depth. after runs once the seed marker and fork
// closers are written, before the child is published, so a caller can append
// the child's own cleanup and title events without exposing a half-ready child.
func (s *Store) ForkSideChat(ctx context.Context, cwd string, source *Session, through int64, after func(*Session) error) (*Session, error) {
	parent := source.Header()
	return s.createSeededWithHeader(cwd, func(id, cwd string) Header {
		return Header{
			Type:            "session",
			Version:         FormatVersion,
			ID:              id,
			CreatedAt:       time.Now().UnixMilli(),
			Cwd:             cwd,
			ParentSession:   parent.ID,
			IsSeeded:        true,
			DelegationDepth: 0,
			AgentPreset:     parent.AgentPreset,
			Origin:          "side",
		}
	}, forkSeed(ctx, source, through, after))
}

func forkSeed(ctx context.Context, source *Session, through int64, after func(*Session) error) func(*Session) error {
	return func(child *Session) error {
		recovery := newTurnRecovery(CloseCauseForked)
		var pending []Event
		size := 0
		flush := func() error {
			if len(pending) == 0 {
				return nil
			}
			_, err := child.AppendEvents(pending)
			clear(pending)
			pending, size = pending[:0], 0
			return err
		}
		err := source.WalkThrough(ctx, through, func(event Event) error {
			cost := len(event.Data) + 256 + len(event.SourceEventSeqs)*24
			if size+cost > 512<<10 {
				if err := flush(); err != nil {
					return err
				}
			}
			recovery.observe(event)
			pending = append(pending, event)
			size += cost
			return nil
		})
		if err != nil {
			return err
		}
		if err := flush(); err != nil {
			return err
		}
		marker := Event{Type: EventSessionEndSeed, Seq: recovery.last.Seq + 1, Time: recovery.last.Time,
			Data: json.RawMessage(`{"inherited":true}`)}
		recovery.observe(marker)
		if _, err := child.AppendEvents(append([]Event{marker}, recovery.closers()...)); err != nil {
			return err
		}
		if after != nil {
			return after(child)
		}
		return nil
	}
}

func (s *Store) createSeeded(cwd string, parent Header, appendSeed func(*Session) error) (*Session, error) {
	return s.createSeededWithHeader(cwd, func(id, cwd string) Header {
		return Header{
			Type:            "session",
			Version:         FormatVersion,
			ID:              id,
			CreatedAt:       time.Now().UnixMilli(),
			Cwd:             cwd,
			ParentSession:   parent.ID,
			IsSeeded:        true,
			DelegationDepth: parent.DelegationDepth + 1,
			AgentPreset:     parent.AgentPreset,
			Origin:          "subagent",
		}
	}, appendSeed)
}

func (s *Store) createSeededWithHeader(cwd string, buildHeader func(id, cwd string) Header, appendSeed func(*Session) error) (*Session, error) {
	s.createMu.Lock()
	defer s.createMu.Unlock()

	id := SessionPrefix + NewID()
	cwd = normalizeCwd(cwd)
	dir, err := SessionDir(s.root, cwd, id)
	if err != nil {
		return nil, err
	}
	header := buildHeader(id, cwd)
	hold, err := acquireLease(dir, id)
	if err != nil {
		return nil, err
	}
	path := filepath.Join(dir, GenerationName(FormatVersion, s.compression))
	file, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		_ = hold.release()
		return nil, fmt.Errorf("session: create log: %w", err)
	}
	encoder, err := newFrameEncoder()
	if err != nil {
		file.Close()
		_ = hold.release()
		return nil, err
	}
	headerLine, err := EncodeHeader(header)
	if err != nil {
		encoder.Close()
		file.Close()
		_ = hold.release()
		return nil, err
	}
	var payload []byte
	if s.compression == CompressionZstd {
		payload = encoder.CompressFrame(append(headerLine, '\n'))
	} else {
		payload = append(headerLine, '\n')
	}
	if _, err := file.Write(payload); err != nil {
		encoder.Close()
		file.Close()
		_ = hold.release()
		return nil, fmt.Errorf("session: write header: %w", err)
	}
	opened, err := newSession(s, dir, path, header, s.compression, file, encoder, hold)
	if err != nil {
		return nil, err
	}
	if err := appendSeed(opened); err != nil {
		_ = opened.Close()
		_ = os.Remove(path)
		return nil, err
	}
	s.mu.Lock()
	s.trackLocked(opened)
	s.mu.Unlock()
	return opened, nil
}

// Open loads a session by id, reusing an already open handle.
func (s *Store) Open(id string) (*Session, error) {
	return s.openSession(id, true)
}

// OpenRead opens a session for reading only, without taking the write lease.
// Observers must not block a live writer, and must never mutate the log.
func (s *Store) OpenRead(id string) (*Session, error) {
	return s.openSession(id, false)
}

func (s *Store) openSession(id string, writable bool) (*Session, error) {
	normalized := NormalizeSessionID(id)
	lock := s.openLock(normalized)
	lock.Lock()
	defer lock.Unlock()
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil, errors.New("session: store is closed")
	}
	existing := s.open[normalized]
	s.mu.Unlock()
	if existing != nil {
		existing.mu.Lock()
		if !existing.closed && (!writable || existing.Writable()) {
			existing.lastAccess = time.Now()
			existing.mu.Unlock()
			return existing, nil
		}
		if err := existing.closeLocked(); err != nil {
			existing.mu.Unlock()
			return nil, err
		}
		existing.mu.Unlock()
		s.mu.Lock()
		delete(s.open, normalized)
		s.mu.Unlock()
	}

	dir, err := s.logDir(normalized)
	if err != nil {
		return nil, err
	}
	artifact, err := resolveGeneration(dir, s.compression)
	if err != nil {
		return nil, err
	}
	header, err := (artifactReader{artifact: artifact, budget: s.sessionBytes}).header()
	if err != nil {
		return nil, fmt.Errorf("session: %s: %w", artifact.path, err)
	}
	// A log written before ids carried the canonical prefix keeps its bare
	// header id; it is still this session, and the next write open repairs it.
	storedID := header.ID
	if NormalizeSessionID(storedID) != normalized {
		return nil, fmt.Errorf("session: corrupt log %s: header id %q does not match %q",
			artifact.path, storedID, normalized)
	}
	header.ID = normalized

	var (
		file    *os.File
		encoder *frameEncoder
		hold    *lease
	)
	if writable {
		hold, err = acquireLease(dir, normalized)
		if err != nil {
			return nil, err
		}
		if storedID != normalized {
			// A log written before ids carried the canonical prefix keeps its
			// bare header id. Repairing it while this handle owns the lease is
			// what lets the Harness host open the artifact by its own identity
			// rule afterwards.
			if err := rewriteIdentity(artifact, header); err != nil {
				_ = hold.release()
				return nil, err
			}
		}
		file, err = os.OpenFile(artifact.path, os.O_WRONLY|os.O_APPEND, 0o600)
		if err != nil {
			_ = hold.release()
			return nil, fmt.Errorf("session: open log: %w", err)
		}
		encoder, err = newFrameEncoder()
		if err != nil {
			file.Close()
			_ = hold.release()
			return nil, err
		}
	}
	opened, err := newSession(s, dir, artifact.path, header, artifact.compression, file, encoder, hold)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		_ = opened.Close()
		return nil, errors.New("session: store is closed")
	}
	s.trackLocked(opened)
	s.mu.Unlock()
	return opened, nil
}

// rewriteIdentity replaces only the header record of an artifact whose header
// id is not canonical. The log content is preserved byte-for-byte otherwise, and
// the new file is published by rename so a crash cannot leave a partial header.
// The caller holds the session's write lease.
func rewriteIdentity(selected artifact, header Header) error {
	source, err := os.Open(selected.path)
	if err != nil {
		return err
	}
	defer source.Close()
	tmp, err := os.CreateTemp(selected.dir, ".identity-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()
	line, err := EncodeHeader(header)
	if err != nil {
		return err
	}
	line = append(line, '\n')
	if selected.compression == CompressionZstd {
		if err := rewriteCompressedHeader(source, tmp, line); err != nil {
			return err
		}
	} else {
		reader := bufio.NewReaderSize(source, 32<<10)
		if _, err := readLogLine(reader, headerMaxBytes); err != nil {
			return err
		}
		if _, err := tmp.Write(line); err != nil {
			return err
		}
		if _, err := io.Copy(tmp, reader); err != nil {
			return err
		}
	}
	if err := tmp.Sync(); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := source.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), selected.path)
}

// Forget drops the cached handle for a session without closing it; callers
// must have closed it first.
func (s *Store) Forget(id string) {
	s.mu.Lock()
	delete(s.open, NormalizeSessionID(id))
	s.mu.Unlock()
}

// OpenIDs lists the sessions this process currently has loaded. It reads only
// the in-memory handle table and never touches the disk: a status batch needs
// the sessions the daemon can answer for, not every session under the root.
func (s *Store) OpenIDs() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	ids := make([]string, 0, len(s.open))
	for id := range s.open {
		ids = append(ids, id)
	}
	return ids
}

// IsOpen reports whether one session is currently loaded in memory. It is the
// in-memory counterpart of Exists: same id normalization, no disk I/O.
func (s *Store) IsOpen(id string) bool {
	normalized := NormalizeSessionID(id)
	if strings.TrimSpace(normalized) == "" {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.open[normalized]
	return ok
}

// Exists reports whether the store holds a readable generation for the id.
func (s *Store) Exists(id string) bool {
	return s.CheckExists(id) == nil
}

// CheckExists resolves the current generation without reading events or taking
// a write lease. It distinguishes a missing session from a storage error.
func (s *Store) CheckExists(id string) error {
	normalized := NormalizeSessionID(id)
	if normalized == "" {
		return ErrNotFound
	}
	dir, err := s.logDir(normalized)
	if err != nil {
		return err
	}
	_, err = resolveGeneration(dir, s.compression)
	return err
}

// Close closes every cached session.
func (s *Store) Close() error {
	s.mu.Lock()
	s.closed = true
	if s.idleTimer != nil {
		s.idleTimer.Stop()
		s.idleTimer = nil
	}
	opened := s.open
	s.open = map[string]*Session{}
	s.mu.Unlock()
	var firstErr error
	for _, item := range opened {
		if err := item.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// artifact is one resolved session generation.
type artifact struct {
	path        string
	dir         string
	version     int
	compression Compression
}

// resolveGeneration selects the highest canonical generation in one session
// directory. An unsupported newer generation is refused rather than replaced by
// an older readable one.
func resolveGeneration(dir string, compression Compression) (artifact, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return artifact{}, fmt.Errorf("session: read session directory: %w", err)
	}
	best := artifact{dir: dir, version: -1}
	for _, entry := range entries {
		version, enc, ok := ParseGenerationName(entry.Name())
		if !ok {
			continue
		}
		if version <= best.version {
			continue
		}
		best = artifact{
			path:        filepath.Join(dir, entry.Name()),
			dir:         dir,
			version:     version,
			compression: enc,
		}
	}
	if best.version < 0 {
		return artifact{}, ErrNotFound
	}
	if best.version > FormatVersion {
		return artifact{}, fmt.Errorf("session: %s uses unsupported format v%d (this build reads v%d)",
			best.path, best.version, FormatVersion)
	}
	if best.version < MinReadableVersion {
		return artifact{}, fmt.Errorf("session: %s uses unsupported format v%d (this build reads v%d or newer)",
			best.path, best.version, MinReadableVersion)
	}
	return best, nil
}

// List summarizes every session under the root, newest activity first. Sessions
// are scanned by a small worker pool: a real root holds over a thousand
// artifacts, and listing is on the path of every page load.
func (s *Store) List() ([]ListEntry, error) {
	dirs, err := s.sessionDirs()
	if err != nil {
		return nil, err
	}
	type result struct {
		entry ListEntry
		err   error
	}
	results := make([]result, len(dirs))
	workers := runtime.GOMAXPROCS(0)
	if workers > 8 {
		workers = 8
	}
	if workers < 1 {
		workers = 1
	}
	jobs := make(chan int)
	var wg sync.WaitGroup
	for worker := 0; worker < workers; worker++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for index := range jobs {
				selected, err := resolveGeneration(dirs[index], s.compression)
				if err != nil {
					// One unreadable log must not hide the rest of the list.
					continue
				}
				entry, err := summarizeArtifact(selected)
				results[index] = result{entry: entry, err: err}
			}
		}()
	}
	for index := range dirs {
		jobs <- index
	}
	close(jobs)
	wg.Wait()

	var entries []ListEntry
	seen := map[string]bool{}
	for _, item := range results {
		if item.err != nil || item.entry.Header.ID == "" {
			continue
		}
		if seen[item.entry.Header.ID] {
			return nil, fmt.Errorf("session: duplicate session id %q under %s", item.entry.Header.ID, s.root)
		}
		seen[item.entry.Header.ID] = true
		s.mu.Lock()
		if opened, ok := s.open[item.entry.Header.ID]; ok {
			item.entry.Busy = opened.Busy()
		}
		s.mu.Unlock()
		entries = append(entries, item.entry)
	}
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].UpdatedAt != entries[j].UpdatedAt {
			return entries[i].UpdatedAt > entries[j].UpdatedAt
		}
		return entries[i].Header.ID < entries[j].Header.ID
	})
	return entries, nil
}

// sessionDirs lists every candidate session directory under the root.
func (s *Store) sessionDirs() ([]string, error) {
	projects, err := os.ReadDir(s.root)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("session: list root: %w", err)
	}
	var dirs []string
	for _, project := range projects {
		if !project.IsDir() {
			continue
		}
		projectPath := filepath.Join(s.root, project.Name())
		entries, err := os.ReadDir(projectPath)
		if err != nil {
			continue
		}
		for _, entry := range entries {
			if entry.IsDir() {
				dirs = append(dirs, filepath.Join(projectPath, entry.Name()))
			}
		}
	}
	return dirs, nil
}

const (
	// summarizeFullLimit is the artifact size up to which a listing folds the
	// whole log. Larger logs are sampled instead of decoded.
	summarizeFullLimit = 1 << 20
	// summarizeHeadBytes bounds the plaintext folded from a large log's head.
	summarizeHeadBytes = 128 << 10
	// summarizeTailBytes bounds the plaintext folded from a large log's tail.
	summarizeTailBytes = 256 << 10
	// headerPrefixBytes is the first read for a header; headerMaxBytes bounds
	// growth when the first frame also carries a fork seed.
	headerPrefixBytes = 64 << 10
	headerMaxBytes    = 8 << 20
)

// summarizeArtifact folds only the facts a list row needs.
func summarizeArtifact(selected artifact) (ListEntry, error) {
	info, err := os.Stat(selected.path)
	if err != nil {
		return ListEntry{}, err
	}
	header, err := readHeaderFile(selected.path, selected.compression)
	if err != nil {
		return ListEntry{}, err
	}
	entry := ListEntry{Header: header, LastSeq: -1, UpdatedAt: header.CreatedAt, Blank: true}
	events, err := foldArtifact(selected, info.Size())
	if err != nil {
		return ListEntry{}, err
	}
	for _, event := range events {
		entry.apply(event)
	}
	if entry.UpdatedAt < header.CreatedAt {
		entry.UpdatedAt = header.CreatedAt
	}
	return entry, nil
}

// apply folds one event into the list row.
func (e *ListEntry) apply(event Event) {
	e.LastSeq = event.Seq
	if event.Time > 0 {
		e.UpdatedAt = event.Time
	}
	switch event.Type {
	case EventTurnStart:
		e.Blank = false
	case EventSessionTitle:
		if title, ok := eventData[struct {
			Title string `json:"title"`
		}](event); ok && strings.TrimSpace(title.Title) != "" {
			e.Title = title.Title
		}
	case EventUserMessage:
		e.Blank = false
		if event.SurfaceOp != nil && event.Time > 0 {
			at := event.Time
			e.LastPromptAt = &at
		}
	case EventModelSelection:
		if selection, ok := eventData[ModelSelection](event); ok && selection.Provider != "" {
			current := selection
			e.ModelSelection = &current
		}
	case EventRequestHeader:
		if used, ok := requestHeaderSelection(event); ok {
			e.LastUsed = used
		}
	}
}

// readHeaderFile reads just the first record of an artifact. The first frame
// may hold more than a header, so the read grows until that frame is complete.
func readHeaderFile(path string, compression Compression) (Header, error) {
	for limit := int64(headerPrefixBytes); limit <= headerMaxBytes; limit *= 2 {
		prefix, err := readRange(path, 0, limit)
		if err != nil {
			return Header{}, err
		}
		header, _, err := readHeaderPrefix(compression, prefix)
		if err == nil {
			return header, nil
		}
		if !errors.Is(err, errTornTail) || int64(len(prefix)) < limit {
			return Header{}, err
		}
	}
	prefix, err := readRange(path, 0, headerMaxBytes)
	if err != nil {
		return Header{}, err
	}
	header, _, err := readHeaderPrefix(compression, prefix)
	return header, err
}

// foldArtifact reads the events needed for one list row. Small logs are folded
// whole. A large log folds its head, where the policy preamble and first model
// selection live, plus its tail, where the latest title and activity live, so a
// root of hundreds of megabytes still lists quickly.
func foldArtifact(selected artifact, size int64) ([]Event, error) {
	if size <= summarizeFullLimit {
		raw, err := os.ReadFile(selected.path)
		if err != nil {
			return nil, err
		}
		_, events, _, err := decodeArtifact(raw, selected.compression)
		return events, err
	}
	head, err := readRange(selected.path, 0, summarizeHeadBytes)
	if err != nil {
		return nil, err
	}
	tail, err := readRange(selected.path, max64(0, size-summarizeTailBytes), summarizeTailBytes)
	if err != nil {
		return nil, err
	}
	headPlain, err := decodePartial(head, selected.compression, false)
	if err != nil {
		return nil, err
	}
	tailPlain, err := decodePartial(tail, selected.compression, true)
	if err != nil {
		return nil, err
	}
	return append(decodeEventTail(headPlain), decodeEventTail(tailPlain)...), nil
}

// decodePartial decompresses the complete frames in a byte range read from the
// middle of an artifact. A tail slice starts before a frame boundary, so the
// leading garbage is skipped to the first frame that scans.
func decodePartial(raw []byte, compression Compression, fromTail bool) ([]byte, error) {
	if compression == CompressionNone {
		return raw, nil
	}
	if fromTail {
		start, err := frameStartIn(raw)
		if err != nil {
			return nil, err
		}
		if start < 0 {
			return nil, nil
		}
		raw = raw[start:]
	}
	frames, _, err := zstdFrames(raw)
	if err != nil {
		return nil, err
	}
	decoder, err := newFrameDecoder()
	if err != nil {
		return nil, err
	}
	defer decoder.Close()
	var plain []byte
	for _, frame := range frames {
		part, err := decoder.DecompressFrame(raw[frame.Start:frame.End])
		if err != nil {
			return nil, err
		}
		plain = append(plain, part...)
	}
	return plain, nil
}

// frameStartIn returns the first offset that begins a complete frame, or -1.
func frameStartIn(raw []byte) (int, error) {
	for offset := 0; offset+4 <= len(raw); offset++ {
		if uint32(raw[offset])|uint32(raw[offset+1])<<8|uint32(raw[offset+2])<<16|uint32(raw[offset+3])<<24 != zstdMagic {
			continue
		}
		frames, torn, err := zstdFrames(raw[offset:])
		if err == nil && len(frames) > 0 {
			return offset, nil
		}
		if err == nil && torn >= 0 && len(frames) == 0 {
			continue
		}
	}
	return -1, nil
}

// readRange reads at most limit bytes starting at offset.
func readRange(path string, offset, limit int64) ([]byte, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	if limit <= 0 {
		return nil, nil
	}
	buf := make([]byte, limit)
	read, err := file.ReadAt(buf, offset)
	if err != nil && err != io.EOF {
		return nil, err
	}
	return buf[:read], nil
}

func max64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}

// decodeEventTail parses event rows from a slice that does not start at seq 0.
// Rows that fail validation are skipped: a tail fold is a summary, not proof of
// the whole log.
func decodeEventTail(plain []byte) []Event {
	var events []Event
	for len(plain) > 0 {
		var line []byte
		line, plain, _ = splitLine(plain)
		if len(line) == 0 {
			continue
		}
		var event Event
		if err := json.Unmarshal(line, &event); err != nil || event.Type == "" {
			continue
		}
		if event.Seq < 0 {
			continue
		}
		events = append(events, event)
	}
	return events
}

// readLog parses one session artifact from disk.
func readLog(path string) (Header, []Event, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return Header{}, nil, fmt.Errorf("session: read log: %w", err)
	}
	compression := CompressionNone
	if strings.HasSuffix(path, ".zstd") {
		compression = CompressionZstd
	}
	header, events, _, err := decodeArtifact(raw, compression)
	return header, events, err
}
