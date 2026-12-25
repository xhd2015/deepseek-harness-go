package session

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	core "github.com/xhd2015/agent-pro/agent/sessiontransfer"
)

// newTransferStore opens a store over a fresh root for one transfer test.
func newTransferStore(t *testing.T, compression Compression) (*Store, string) {
	t.Helper()
	root := filepath.Join(t.TempDir(), "sessions")
	store, err := NewStoreWithConfig(Config{Root: root, Compression: compression})
	if err != nil {
		t.Fatalf("NewStoreWithConfig: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	return store, root
}

// transferSeed creates one session whose current cwd moved away from its
// creation cwd, so both flavors of cwd field are present in the log.
func transferSeed(t *testing.T, store *Store) (opened *Session, creationCwd, currentCwd string) {
	t.Helper()
	creationCwd = t.TempDir()
	currentCwd = t.TempDir()
	opened, err := store.Create(creationCwd, "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if _, err := opened.AppendSurface(EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatalf("append turn/start: %v", err)
	}
	if _, err := opened.AppendSurface(EventUserMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"role": "user", "id": NewID(),
			"content": []any{map[string]any{"type": "text", "text": "hello"}},
		},
	}); err != nil {
		t.Fatalf("append user/message: %v", err)
	}
	if _, err := opened.AppendSurface(EventWorkingDirectoryChange, map[string]any{"cwd": currentCwd}); err != nil {
		t.Fatalf("append working-directory/change: %v", err)
	}
	return opened, creationCwd, currentCwd
}

// importedLog builds complete log bytes for one header and event lines in the
// given encoding, the shape the shared transfer core publishes.
func importedLog(t *testing.T, encoding Compression, header Header, eventLines ...string) []byte {
	t.Helper()
	headerLine, err := EncodeHeader(header)
	if err != nil {
		t.Fatalf("EncodeHeader: %v", err)
	}
	var events bytes.Buffer
	for _, line := range eventLines {
		events.WriteString(line)
		events.WriteByte('\n')
	}
	if encoding == CompressionZstd {
		encoder, err := core.NewFrameEncoder()
		if err != nil {
			t.Fatalf("NewFrameEncoder: %v", err)
		}
		defer encoder.Close()
		out := encoder.CompressFrame(append(append([]byte(nil), headerLine...), '\n'))
		if events.Len() > 0 {
			out = append(out, encoder.CompressFrame(events.Bytes())...)
		}
		return out
	}
	var out bytes.Buffer
	out.Write(headerLine)
	out.WriteByte('\n')
	out.Write(events.Bytes())
	return out.Bytes()
}

func TestExportSnapshotReturnsTheRawLogAndEncoding(t *testing.T) {
	store, _ := newTransferStore(t, CompressionZstd)
	opened, _, currentCwd := transferSeed(t, store)

	snapshot, err := store.ExportSnapshot(context.Background(), opened.ID())
	if err != nil {
		t.Fatalf("ExportSnapshot: %v", err)
	}
	if snapshot.ID != opened.ID() {
		t.Fatalf("snapshot id = %q, want %q", snapshot.ID, opened.ID())
	}
	if snapshot.Encoding != CompressionZstd {
		t.Fatalf("snapshot encoding = %q", snapshot.Encoding)
	}
	if len(snapshot.Log) == 0 {
		t.Fatal("snapshot has no log bytes")
	}
	header, events, _, err := decodeArtifact(snapshot.Log, snapshot.Encoding)
	if err != nil {
		t.Fatalf("decoded snapshot log: %v", err)
	}
	if NormalizeSessionID(header.ID) != opened.ID() {
		t.Fatalf("decoded header id = %q", header.ID)
	}
	if got := events[len(events)-1].Seq; got != opened.LastSeq() {
		t.Fatalf("decoded last seq = %d, want %d", got, opened.LastSeq())
	}
	// The raw bytes are the artifact as stored (not re-encoded).
	onDisk, err := os.ReadFile(opened.Path())
	if err != nil {
		t.Fatalf("read artifact: %v", err)
	}
	if !bytes.Equal(onDisk, snapshot.Log) {
		t.Fatal("ExportSnapshot returned bytes other than the stored artifact")
	}
	var cwd string
	for _, event := range events {
		if event.Type != EventWorkingDirectoryChange {
			continue
		}
		var payload struct {
			Cwd string `json:"cwd"`
		}
		if err := json.Unmarshal(event.Data, &payload); err == nil && payload.Cwd != "" {
			cwd = payload.Cwd
		}
	}
	if cwd != currentCwd {
		t.Fatalf("log's newest cwd = %q, want %q", cwd, currentCwd)
	}

	plainStore, _ := newTransferStore(t, CompressionNone)
	plain, err := plainStore.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatalf("Create plain: %v", err)
	}
	if _, err := plain.AppendSurface(EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatalf("append turn/start: %v", err)
	}
	plainSnapshot, err := plainStore.ExportSnapshot(context.Background(), plain.ID())
	if err != nil {
		t.Fatalf("ExportSnapshot plain: %v", err)
	}
	if plainSnapshot.Encoding != CompressionNone {
		t.Fatalf("plain snapshot encoding = %q", plainSnapshot.Encoding)
	}
	if !bytes.HasPrefix(plainSnapshot.Log, []byte("{")) {
		t.Fatal("plain artifact is not plain jsonl")
	}
}

func TestExportSnapshotRefusesUnknownAndLeased(t *testing.T) {
	store, root := newTransferStore(t, CompressionZstd)
	if _, err := store.ExportSnapshot(context.Background(), "session-missing"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("unknown session = %v, want ErrNotFound", err)
	}

	opened, _, _ := transferSeed(t, store)
	other, err := NewStoreWithConfig(Config{Root: root, Compression: CompressionZstd})
	if err != nil {
		t.Fatalf("second store: %v", err)
	}
	t.Cleanup(func() { _ = other.Close() })
	if _, err := other.ExportSnapshot(context.Background(), opened.ID()); !errors.Is(err, ErrAlreadyOwned) {
		t.Fatalf("leased session = %v, want ErrAlreadyOwned", err)
	}
}

func TestPublishImportedWritesTheSessionAtCwd(t *testing.T) {
	store, _ := newTransferStore(t, CompressionZstd)
	cwd := t.TempDir()
	newID := NormalizeSessionID(NewID())
	header := Header{
		Type: "session", Version: FormatVersion, ID: newID,
		CreatedAt: time.Now().UnixMilli(), Cwd: cwd, IsSeeded: true,
	}
	logBytes := importedLog(t, CompressionZstd, header,
		`{"type":"turn/start","seq":0,"time":1,"data":{"turn":1}}`,
		`{"type":"system/message","seq":1,"time":2,"data":{"turn":1,"step":1,"message":{"role":"system","id":"m1","content":[{"type":"text","text":"hello"}]}},"surfaceOp":"append"}`,
	)
	if err := store.PublishImported(context.Background(), ImportedSpec{
		ID: newID, Cwd: cwd, Encoding: CompressionZstd, Log: logBytes,
	}); err != nil {
		t.Fatalf("PublishImported: %v", err)
	}
	opened, err := store.Open(newID)
	if err != nil {
		t.Fatalf("open published session: %v", err)
	}
	if opened.ID() != newID || opened.Header().ID != newID {
		t.Fatalf("published id = %q / %q, want %q", opened.ID(), opened.Header().ID, newID)
	}
	if normalizeCwd(opened.Header().Cwd) != normalizeCwd(cwd) {
		t.Fatalf("published cwd = %q, want %q", opened.Header().Cwd, cwd)
	}
	if opened.LastSeq() != 1 {
		t.Fatalf("lastSeq = %d, want 1", opened.LastSeq())
	}
	if events := opened.Events(); len(events) != 2 || events[1].Type != EventSystemMessage {
		t.Fatalf("events = %+v", events)
	}
	// The published bytes are the bytes handed in (the store does not re-encode).
	if onDisk, err := os.ReadFile(opened.Path()); err != nil || !bytes.Equal(onDisk, logBytes) {
		t.Fatalf("published artifact differs: %v", err)
	}
	_ = opened.Close()
	store.Forget(newID)

	// The same id again is refused.
	if err := store.PublishImported(context.Background(), ImportedSpec{ID: newID, Cwd: cwd, Encoding: CompressionZstd, Log: logBytes}); !errors.Is(err, ErrSessionExists) {
		t.Fatalf("duplicate publish = %v, want ErrSessionExists", err)
	}
	// A missing cwd is ErrCwdMissing; a non-directory or relative cwd is ErrCwdInvalid.
	if err := store.PublishImported(context.Background(), ImportedSpec{ID: NormalizeSessionID(NewID()), Cwd: filepath.Join(t.TempDir(), "missing"), Encoding: CompressionZstd, Log: logBytes}); !errors.Is(err, ErrCwdMissing) {
		t.Fatalf("publish missing cwd = %v, want ErrCwdMissing", err)
	}
	fileNotDir := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(fileNotDir, []byte("x"), 0o600); err != nil {
		t.Fatalf("write file: %v", err)
	}
	if err := store.PublishImported(context.Background(), ImportedSpec{ID: NormalizeSessionID(NewID()), Cwd: fileNotDir, Encoding: CompressionZstd, Log: logBytes}); !errors.Is(err, ErrCwdInvalid) {
		t.Fatalf("publish file cwd = %v, want ErrCwdInvalid", err)
	}
	if err := store.PublishImported(context.Background(), ImportedSpec{ID: NormalizeSessionID(NewID()), Cwd: "relative/cwd", Encoding: CompressionZstd, Log: logBytes}); !errors.Is(err, ErrCwdInvalid) {
		t.Fatalf("publish relative cwd = %v, want ErrCwdInvalid", err)
	}
	if err := store.PublishImported(context.Background(), ImportedSpec{ID: "", Cwd: cwd, Encoding: CompressionZstd, Log: logBytes}); err == nil {
		t.Fatal("publish without an id accepted")
	}

	// A log whose header id names another session is refused by the open.
	otherID := NormalizeSessionID(NewID())
	otherCwd := t.TempDir()
	mismatch := importedLog(t, CompressionZstd, Header{
		Type: "session", Version: FormatVersion, ID: newID,
		CreatedAt: time.Now().UnixMilli(), Cwd: otherCwd, IsSeeded: true,
	}, `{"type":"turn/start","seq":0,"time":1,"data":{"turn":1}}`)
	if err := store.PublishImported(context.Background(), ImportedSpec{ID: otherID, Cwd: otherCwd, Encoding: CompressionZstd, Log: mismatch}); err == nil {
		t.Fatal("publish with a mismatched header id accepted")
	}

	// A plain-jsonl log is published under the canonical jsonl generation name.
	plainID := NormalizeSessionID(NewID())
	plainCwd := t.TempDir()
	plainLog := importedLog(t, CompressionNone, Header{
		Type: "session", Version: FormatVersion, ID: plainID,
		CreatedAt: time.Now().UnixMilli(), Cwd: plainCwd, IsSeeded: true,
	}, `{"type":"turn/start","seq":0,"time":1,"data":{"turn":1}}`)
	if err := store.PublishImported(context.Background(), ImportedSpec{ID: plainID, Cwd: plainCwd, Encoding: CompressionNone, Log: plainLog}); err != nil {
		t.Fatalf("publish plain: %v", err)
	}
	plainOpened, err := store.Open(plainID)
	if err != nil {
		t.Fatalf("open plain published session: %v", err)
	}
	if filepath.Base(plainOpened.Path()) != "session.v4.jsonl" {
		t.Fatalf("plain artifact name = %q", filepath.Base(plainOpened.Path()))
	}
	_ = plainOpened.Close()
	store.Forget(plainID)
}

func TestDeleteSessionRemovesTheDirectoryOrReportsAbsent(t *testing.T) {
	store, root := newTransferStore(t, CompressionZstd)
	opened, _, _ := transferSeed(t, store)
	id := opened.ID()
	// The handle is open in this store: delete closes it first.
	deleted, err := store.DeleteSession(context.Background(), id)
	if err != nil {
		t.Fatalf("DeleteSession: %v", err)
	}
	if !deleted {
		t.Fatal("DeleteSession = false, want true")
	}
	if store.Exists(id) {
		t.Fatal("session still exists after delete")
	}
	if _, err := store.Open(id); !errors.Is(err, ErrNotFound) {
		t.Fatalf("open after delete = %v, want ErrNotFound", err)
	}
	again, err := store.DeleteSession(context.Background(), id)
	if err != nil {
		t.Fatalf("second DeleteSession: %v", err)
	}
	if again {
		t.Fatal("second DeleteSession = true, want false (already absent)")
	}
	if entries, err := os.ReadDir(root); err == nil {
		for _, entry := range entries {
			if len(entry.Name()) > 7 && entry.Name()[:7] == ".trash-" {
				t.Fatalf("trash left behind: %s", entry.Name())
			}
		}
	}
}

func TestDeleteSessionRefusesAnotherStoresLease(t *testing.T) {
	store, root := newTransferStore(t, CompressionZstd)
	cwd := t.TempDir()
	opened, err := store.Create(cwd, "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	id := opened.ID()
	if err := opened.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	store.Forget(id)

	holder, err := NewStoreWithConfig(Config{Root: root, Compression: CompressionZstd})
	if err != nil {
		t.Fatalf("holder store: %v", err)
	}
	t.Cleanup(func() { _ = holder.Close() })
	held, err := holder.Open(id)
	if err != nil {
		t.Fatalf("holder open: %v", err)
	}
	if _, err := store.DeleteSession(context.Background(), id); !errors.Is(err, ErrAlreadyOwned) {
		t.Fatalf("delete with a foreign lease = %v, want ErrAlreadyOwned", err)
	}
	if err := held.Close(); err != nil {
		t.Fatalf("release: %v", err)
	}
	holder.Forget(id)
	if deleted, err := store.DeleteSession(context.Background(), id); err != nil || !deleted {
		t.Fatalf("delete after release = %v, %v", deleted, err)
	}
}

func TestDeleteSessionSweepsInterruptedTrash(t *testing.T) {
	store, root := newTransferStore(t, CompressionZstd)
	trash := filepath.Join(root, ".trash-session-old-deadbeef")
	if err := os.MkdirAll(trash, 0o700); err != nil {
		t.Fatalf("make trash: %v", err)
	}
	if _, err := store.DeleteSession(context.Background(), "session-absent"); err != nil {
		t.Fatalf("DeleteSession absent: %v", err)
	}
	if _, err := os.Stat(trash); !os.IsNotExist(err) {
		t.Fatalf("interrupted trash survived: %v", err)
	}
}
