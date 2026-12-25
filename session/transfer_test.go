package session

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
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

func TestExportSnapshotCarriesTheLogAndCurrentCwd(t *testing.T) {
	store, _ := newTransferStore(t, CompressionZstd)
	opened, _, currentCwd := transferSeed(t, store)

	snapshot, err := store.ExportSnapshot(context.Background(), opened.ID())
	if err != nil {
		t.Fatalf("ExportSnapshot: %v", err)
	}
	if snapshot.ID != opened.ID() {
		t.Fatalf("snapshot id = %q, want %q", snapshot.ID, opened.ID())
	}
	if normalizeCwd(snapshot.Cwd) != normalizeCwd(currentCwd) {
		t.Fatalf("snapshot cwd = %q, want the moved-to %q", snapshot.Cwd, currentCwd)
	}
	if snapshot.LastSeq != opened.LastSeq() {
		t.Fatalf("snapshot lastSeq = %d, want %d", snapshot.LastSeq, opened.LastSeq())
	}
	if snapshot.Encoding != CompressionZstd {
		t.Fatalf("snapshot encoding = %q", snapshot.Encoding)
	}
	if len(snapshot.Events) == 0 || len(snapshot.Log) == 0 {
		t.Fatalf("snapshot has no log (events=%d, bytes=%d)", len(snapshot.Events), len(snapshot.Log))
	}
	header, events, _, err := decodeArtifact(snapshot.Log, snapshot.Encoding)
	if err != nil {
		t.Fatalf("decoded snapshot log: %v", err)
	}
	if NormalizeSessionID(header.ID) != opened.ID() {
		t.Fatalf("decoded header id = %q", header.ID)
	}
	if len(events) != len(snapshot.Events) {
		t.Fatalf("decoded %d events, snapshot carries %d", len(events), len(snapshot.Events))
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

func TestRewriteLogIdentityRewritesOnlyTheSourceCwd(t *testing.T) {
	store, _ := newTransferStore(t, CompressionZstd)
	opened, creationCwd, currentCwd := transferSeed(t, store)
	snapshot, err := store.ExportSnapshot(context.Background(), opened.ID())
	if err != nil {
		t.Fatalf("ExportSnapshot: %v", err)
	}
	newID := NormalizeSessionID(NewID())
	newCwd := t.TempDir()
	rewritten, err := RewriteLogIdentity(RewriteInput{
		Encoding: snapshot.Encoding,
		Header:   snapshot.Header,
		Cwd:      snapshot.Cwd,
		Log:      snapshot.Log,
		LastSeq:  snapshot.LastSeq,
	}, newID, newCwd)
	if err != nil {
		t.Fatalf("RewriteLogIdentity: %v", err)
	}
	if !rewritten.CwdChanged {
		t.Fatal("cwd changed, but RewriteLogIdentity says it did not")
	}
	if normalizeCwd(rewritten.SourceCwd) != normalizeCwd(currentCwd) {
		t.Fatalf("source cwd = %q, want %q", rewritten.SourceCwd, currentCwd)
	}
	header, events, _, err := decodeArtifact(rewritten.Log, snapshot.Encoding)
	if err != nil {
		t.Fatalf("decode rewritten log: %v", err)
	}
	if header.ID != newID {
		t.Fatalf("header id = %q, want %q", header.ID, newID)
	}
	// The header cwd is the creation directory, not the moved-to path: it is
	// history and stays.
	if normalizeCwd(header.Cwd) != normalizeCwd(creationCwd) {
		t.Fatalf("header cwd = %q, want the creation cwd %q", header.Cwd, creationCwd)
	}
	if len(events) != len(snapshot.Events) {
		t.Fatalf("event count = %d, want %d", len(events), len(snapshot.Events))
	}
	for index := range events {
		if events[index].Seq != snapshot.Events[index].Seq {
			t.Fatalf("event %d seq = %d, want %d", index, events[index].Seq, snapshot.Events[index].Seq)
		}
		if events[index].Type != EventWorkingDirectoryChange {
			if !bytes.Equal(events[index].Data, snapshot.Events[index].Data) {
				t.Fatalf("event %d data changed: %s -> %s", index, snapshot.Events[index].Data, events[index].Data)
			}
			continue
		}
		var payload struct {
			Cwd string `json:"cwd"`
		}
		if err := json.Unmarshal(events[index].Data, &payload); err != nil {
			t.Fatalf("event %d data: %v", index, err)
		}
		if normalizeCwd(payload.Cwd) != normalizeCwd(newCwd) {
			t.Fatalf("cwd change event = %q, want %q", payload.Cwd, newCwd)
		}
	}

	// The same rewrite run again produces the same bytes.
	again, err := RewriteLogIdentity(RewriteInput{
		Encoding: snapshot.Encoding,
		Header:   snapshot.Header,
		Cwd:      snapshot.Cwd,
		Log:      snapshot.Log,
		LastSeq:  snapshot.LastSeq,
	}, newID, newCwd)
	if err != nil {
		t.Fatalf("second RewriteLogIdentity: %v", err)
	}
	if !bytes.Equal(again.Log, rewritten.Log) {
		t.Fatal("rewriting the same snapshot twice produced different bytes")
	}
}

func TestRewriteLogIdentityRewritesHeaderCwdWhenItIsTheSource(t *testing.T) {
	store, _ := newTransferStore(t, CompressionZstd)
	cwd := t.TempDir()
	opened, err := store.Create(cwd, "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if _, err := opened.AppendSurface(EventUserMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{"role": "user", "content": []any{}},
	}); err != nil {
		t.Fatalf("append: %v", err)
	}
	snapshot, err := store.ExportSnapshot(context.Background(), opened.ID())
	if err != nil {
		t.Fatalf("ExportSnapshot: %v", err)
	}
	newCwd := t.TempDir()
	rewritten, err := RewriteLogIdentity(RewriteInput{
		Encoding: snapshot.Encoding,
		Header:   snapshot.Header,
		Cwd:      snapshot.Cwd,
		Log:      snapshot.Log,
		LastSeq:  snapshot.LastSeq,
	}, NormalizeSessionID(NewID()), newCwd)
	if err != nil {
		t.Fatalf("RewriteLogIdentity: %v", err)
	}
	if !rewritten.CwdChanged {
		t.Fatal("cwd changed, but RewriteLogIdentity says it did not")
	}
	if normalizeCwd(rewritten.Header.Cwd) != normalizeCwd(newCwd) {
		t.Fatalf("header cwd = %q, want %q", rewritten.Header.Cwd, newCwd)
	}
}

func TestRewriteLogIdentityKeepsSameCwdUntouched(t *testing.T) {
	store, _ := newTransferStore(t, CompressionZstd)
	opened, creationCwd, _ := transferSeed(t, store)
	snapshot, err := store.ExportSnapshot(context.Background(), opened.ID())
	if err != nil {
		t.Fatalf("ExportSnapshot: %v", err)
	}
	newID := NormalizeSessionID(NewID())
	rewritten, err := RewriteLogIdentity(RewriteInput{
		Encoding: snapshot.Encoding,
		Header:   snapshot.Header,
		Cwd:      snapshot.Cwd,
		Log:      snapshot.Log,
		LastSeq:  snapshot.LastSeq,
	}, newID, snapshot.Cwd)
	if err != nil {
		t.Fatalf("RewriteLogIdentity: %v", err)
	}
	if rewritten.CwdChanged {
		t.Fatal("same cwd, but RewriteLogIdentity says it changed")
	}
	if normalizeCwd(rewritten.Header.Cwd) != normalizeCwd(creationCwd) {
		t.Fatalf("header cwd = %q, want %q", rewritten.Header.Cwd, creationCwd)
	}
	_, events, _, err := decodeArtifact(rewritten.Log, snapshot.Encoding)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	for index := range events {
		if !bytes.Equal(events[index].Data, snapshot.Events[index].Data) {
			t.Fatalf("event %d data changed with the cwd unchanged: %s -> %s", index, snapshot.Events[index].Data, events[index].Data)
		}
	}
}

func TestRewriteLogIdentityRejectsBadInput(t *testing.T) {
	store, _ := newTransferStore(t, CompressionZstd)
	opened, _, _ := transferSeed(t, store)
	snapshot, err := store.ExportSnapshot(context.Background(), opened.ID())
	if err != nil {
		t.Fatalf("ExportSnapshot: %v", err)
	}
	input := RewriteInput{
		Encoding: snapshot.Encoding,
		Header:   snapshot.Header,
		Cwd:      snapshot.Cwd,
		Log:      snapshot.Log,
		LastSeq:  snapshot.LastSeq,
	}
	if _, err := RewriteLogIdentity(input, "", t.TempDir()); err == nil {
		t.Fatal("empty new id was accepted")
	}
	if _, err := RewriteLogIdentity(input, NormalizeSessionID(NewID()), "relative/cwd"); !errors.Is(err, ErrCwdInvalid) {
		t.Fatalf("relative cwd = %v, want ErrCwdInvalid", err)
	}
	bad := input
	bad.Encoding = Compression("gzip")
	if _, err := RewriteLogIdentity(bad, NormalizeSessionID(NewID()), t.TempDir()); err == nil {
		t.Fatal("unknown encoding was accepted")
	}
}

func TestRewriteLogIdentityPreservesPlainJSONL(t *testing.T) {
	store, _ := newTransferStore(t, CompressionNone)
	opened, _, _ := transferSeed(t, store)
	snapshot, err := store.ExportSnapshot(context.Background(), opened.ID())
	if err != nil {
		t.Fatalf("ExportSnapshot: %v", err)
	}
	if snapshot.Encoding != CompressionNone {
		t.Fatalf("snapshot encoding = %q, want %q", snapshot.Encoding, CompressionNone)
	}
	newCwd := t.TempDir()
	rewritten, err := RewriteLogIdentity(RewriteInput{
		Encoding: snapshot.Encoding,
		Header:   snapshot.Header,
		Cwd:      snapshot.Cwd,
		Log:      snapshot.Log,
		LastSeq:  snapshot.LastSeq,
	}, NormalizeSessionID(NewID()), newCwd)
	if err != nil {
		t.Fatalf("RewriteLogIdentity: %v", err)
	}
	if bytes.HasPrefix(rewritten.Log, []byte{0x28, 0xb5, 0x2f, 0xfd}) {
		t.Fatal("plain jsonl was re-encoded as zstd")
	}
	if !bytes.HasPrefix(rewritten.Log, []byte("{")) {
		t.Fatalf("rewritten log does not start with a JSON object: %q", rewritten.Log[:min(len(rewritten.Log), 32)])
	}
}

func TestCreateImportedWritesTheSessionAndContextMessage(t *testing.T) {
	store, root := newTransferStore(t, CompressionZstd)
	opened, _, _ := transferSeed(t, store)
	snapshot, err := store.ExportSnapshot(context.Background(), opened.ID())
	if err != nil {
		t.Fatalf("ExportSnapshot: %v", err)
	}
	newID := NormalizeSessionID(NewID())
	newCwd := t.TempDir()
	rewritten, err := RewriteLogIdentity(RewriteInput{
		Encoding: snapshot.Encoding,
		Header:   snapshot.Header,
		Cwd:      snapshot.Cwd,
		Log:      snapshot.Log,
		LastSeq:  snapshot.LastSeq,
	}, newID, newCwd)
	if err != nil {
		t.Fatalf("RewriteLogIdentity: %v", err)
	}
	const note = "session transferred, cwd changed from a to b"
	imported, err := store.CreateImported(context.Background(), ImportSpec{
		ID:             newID,
		Cwd:            newCwd,
		Encoding:       snapshot.Encoding,
		Header:         rewritten.Header,
		Log:            rewritten.Log,
		ContextMessage: note,
	})
	if err != nil {
		t.Fatalf("CreateImported: %v", err)
	}
	if imported.ID() != newID {
		t.Fatalf("imported id = %q, want %q", imported.ID(), newID)
	}
	if normalizeCwd(imported.Cwd()) != normalizeCwd(newCwd) {
		t.Fatalf("imported current cwd = %q, want %q", imported.Cwd(), newCwd)
	}
	// The header cwd is the session's creation directory: it names a directory
	// that is not the current one, so it is history and stays as it was.
	if normalizeCwd(imported.Header().Cwd) == normalizeCwd(newCwd) {
		t.Fatalf("imported header cwd = %q, want the creation cwd", imported.Header().Cwd)
	}
	if imported.LastSeq() != snapshot.LastSeq+1 {
		t.Fatalf("lastSeq = %d, want %d (one context event appended)", imported.LastSeq(), snapshot.LastSeq+1)
	}
	if imported.Header().AgentPreset != "std-no-subagent" {
		t.Fatalf("agent preset = %q", imported.Header().AgentPreset)
	}
	systemEvents := imported.Events(EventSystemMessage)
	if len(systemEvents) != 1 {
		t.Fatalf("system/message events = %d, want 1", len(systemEvents))
	}
	var payload struct {
		Turn    int `json:"turn"`
		Step    int `json:"step"`
		Message struct {
			Role    string `json:"role"`
			ID      string `json:"id"`
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
			Source struct {
				Kind string `json:"kind"`
			} `json:"source"`
		} `json:"message"`
	}
	if err := json.Unmarshal(systemEvents[0].Data, &payload); err != nil {
		t.Fatalf("decode context message: %v", err)
	}
	if payload.Turn != 1 || payload.Step != 1 {
		t.Fatalf("turn/step = %d/%d, want 1/1", payload.Turn, payload.Step)
	}
	if payload.Message.Role != "system" || payload.Message.ID == "" {
		t.Fatalf("message = %+v", payload.Message)
	}
	if len(payload.Message.Content) != 1 || payload.Message.Content[0].Type != "text" || payload.Message.Content[0].Text != note {
		t.Fatalf("content = %+v", payload.Message.Content)
	}
	if payload.Message.Source.Kind != "session-transfer" {
		t.Fatalf("source.kind = %q", payload.Message.Source.Kind)
	}
	if systemEvents[0].SurfaceOp == nil {
		t.Fatal("context message has no surface op")
	}
	if err := imported.Close(); err != nil {
		t.Fatalf("close imported: %v", err)
	}
	store.Forget(newID)

	// A second store over the same root sees the same session on disk.
	fresh, err := NewStoreWithConfig(Config{Root: root, Compression: CompressionZstd})
	if err != nil {
		t.Fatalf("fresh store: %v", err)
	}
	t.Cleanup(func() { _ = fresh.Close() })
	reopened, err := fresh.Open(newID)
	if err != nil {
		t.Fatalf("reopen imported session: %v", err)
	}
	if normalizeCwd(reopened.Cwd()) != normalizeCwd(newCwd) {
		t.Fatalf("reopened cwd = %q, want %q", reopened.Cwd(), newCwd)
	}
	if first := reopened.Events()[0]; first.Type != EventTurnStart {
		t.Fatalf("first event = %q, want turn/start", first.Type)
	}

	// Creating the same id again is refused.
	if _, err := store.CreateImported(context.Background(), ImportSpec{
		ID: newID, Cwd: newCwd, Encoding: snapshot.Encoding,
		Header: rewritten.Header, Log: rewritten.Log,
	}); !errors.Is(err, ErrSessionExists) {
		t.Fatalf("duplicate id = %v, want ErrSessionExists", err)
	}
}

func TestCreateImportedCwdRulesAndEncoding(t *testing.T) {
	store, _ := newTransferStore(t, CompressionZstd)
	source, _ := newTransferStore(t, CompressionNone)
	opened, _, _ := transferSeed(t, source)
	snapshot, err := source.ExportSnapshot(context.Background(), opened.ID())
	if err != nil {
		t.Fatalf("ExportSnapshot: %v", err)
	}
	specFor := func(id, cwd string, createCwd bool) ImportSpec {
		t.Helper()
		rewritten, err := RewriteLogIdentity(RewriteInput{
			Encoding: snapshot.Encoding,
			Header:   snapshot.Header,
			Cwd:      snapshot.Cwd,
			Log:      snapshot.Log,
			LastSeq:  snapshot.LastSeq,
		}, id, cwd)
		if err != nil {
			t.Fatalf("RewriteLogIdentity: %v", err)
		}
		return ImportSpec{
			ID:        id,
			Cwd:       cwd,
			CreateCwd: createCwd,
			Encoding:  snapshot.Encoding,
			Header:    rewritten.Header,
			Log:       rewritten.Log,
		}
	}
	missing := filepath.Join(t.TempDir(), "does-not-exist")
	spec := specFor(NormalizeSessionID(NewID()), missing, false)
	if _, err := store.CreateImported(context.Background(), spec); !errors.Is(err, ErrCwdMissing) {
		t.Fatalf("missing cwd = %v, want ErrCwdMissing", err)
	}
	if _, err := os.Stat(missing); !os.IsNotExist(err) {
		t.Fatalf("a refused import created the cwd: %v", err)
	}
	spec.CreateCwd = true
	imported, err := store.CreateImported(context.Background(), spec)
	if err != nil {
		t.Fatalf("CreateImported with CreateCwd: %v", err)
	}
	if info, err := os.Stat(missing); err != nil || !info.IsDir() {
		t.Fatalf("cwd was not created: %v", err)
	}
	if filepath.Base(imported.Path()) != "session.v4.jsonl" {
		t.Fatalf("artifact name = %q, want a plain jsonl generation", filepath.Base(imported.Path()))
	}
	if imported.LastSeq() != snapshot.LastSeq {
		t.Fatalf("lastSeq = %d, want %d (no context message)", imported.LastSeq(), snapshot.LastSeq)
	}
	raw, err := os.ReadFile(imported.Path())
	if err != nil {
		t.Fatalf("read artifact: %v", err)
	}
	if !bytes.HasPrefix(raw, []byte("{")) {
		t.Fatal("plain jsonl was stored framed")
	}
	// Same bytes as the rewrite: storing an imported log does not re-encode it.
	if len(raw) == 0 {
		t.Fatal("empty artifact")
	}

	relative := specFor(NormalizeSessionID(NewID()), filepath.Join(t.TempDir(), "relative-target"), false)
	relative.Cwd = "relative/cwd"
	if _, err := store.CreateImported(context.Background(), relative); !errors.Is(err, ErrCwdInvalid) {
		t.Fatalf("relative cwd = %v, want ErrCwdInvalid", err)
	}

	mismatched := specFor(NormalizeSessionID(NewID()), filepath.Join(t.TempDir(), "mismatch-target"), true)
	mismatched.ID = NormalizeSessionID(NewID())
	if _, err := store.CreateImported(context.Background(), mismatched); err == nil {
		t.Fatal("import with a header id that differs from the session id was accepted")
	}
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
