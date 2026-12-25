package session

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// A session's durable identity is its artifact. Transfer between two homes is a
// file-level operation (see the shared transfer core in
// agent-pro/agent/sessiontransfer), and this file is the store's thin side of
// it: read one artifact under the session's write lease, publish a new session
// from complete log bytes, and remove one. The archive format, the DSH log
// identity/cwd rewrite and the context event live in the shared core, so a
// Node dsh adapter can reuse them with its own store of these three operations.

var (
	// ErrSessionExists reports that an import target id is already taken.
	ErrSessionExists = errors.New("session: session already exists")
	// ErrCwdMissing reports that an import target directory does not exist and
	// the caller did not ask to create it.
	ErrCwdMissing = errors.New("session: cwd does not exist")
	// ErrCwdInvalid reports an import target cwd that is not an absolute path.
	ErrCwdInvalid = errors.New("session: cwd must be an absolute path")
)

// Snapshot is one session's raw artifact as read for export: the complete log
// bytes and their encoding. Parsing the log (header, cwd, last seq, attachment
// references) is the shared transfer core's job.
//
// It is taken under the session's write lease (Store.Open), so a second process
// cannot append while the artifact is read, and the handle's own lock is held
// across the read so an append in this process cannot land between the read and
// the bytes returned.
type Snapshot struct {
	ID       string
	Encoding Compression
	Log      []byte
}

// ExportSnapshot reads one session's raw artifact bytes.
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
	return Snapshot{ID: normalized, Encoding: compression, Log: raw}, nil
}

// ImportedSpec is one session to publish from complete log bytes. The shared
// transfer core has already rewritten the header id and cwd and appended any
// context event.
type ImportedSpec struct {
	ID       string
	Cwd      string
	Encoding Compression
	Log      []byte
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

// PublishImported writes a new session from complete log bytes.
//
// The session directory is assembled out of tree and published with one rename,
// so an interrupted import never leaves a half-written session the list can see.
// The session is then opened and closed like any other: that validates the log
// (its header id must name this session) and releases the lease.
//
// An existing id is ErrSessionExists; a missing cwd is ErrCwdMissing; a cwd that
// is not an absolute directory is ErrCwdInvalid.
func (s *Store) PublishImported(ctx context.Context, spec ImportedSpec) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	id := NormalizeSessionID(spec.ID)
	if id == "" {
		return errors.New("session: import needs a session id")
	}
	cwd := normalizeCwd(spec.Cwd)
	if cwd == "" || !filepath.IsAbs(cwd) {
		return fmt.Errorf("%w: %q", ErrCwdInvalid, spec.Cwd)
	}
	if spec.Encoding != CompressionZstd && spec.Encoding != CompressionNone {
		return fmt.Errorf("session: unsupported encoding %q", spec.Encoding)
	}
	if info, err := os.Stat(cwd); err != nil {
		if !os.IsNotExist(err) {
			return fmt.Errorf("session: inspect cwd: %w", err)
		}
		return fmt.Errorf("%w: %s", ErrCwdMissing, cwd)
	} else if !info.IsDir() {
		return fmt.Errorf("%w: %s is not a directory", ErrCwdInvalid, cwd)
	}

	// Publish the directory under this id's lock, then release the lock before
	// opening: Store.Open takes the same per-id lock, and Store.openLock is not
	// reentrant.
	lock := s.openLock(id)
	lock.Lock()
	publishErr := s.publishImportedLocked(id, cwd, spec.Encoding, spec.Log)
	lock.Unlock()
	if publishErr != nil {
		return publishErr
	}

	opened, err := s.Open(id)
	if err != nil {
		return err
	}
	if err := opened.Close(); err != nil {
		return err
	}
	s.Forget(id)
	return nil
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
