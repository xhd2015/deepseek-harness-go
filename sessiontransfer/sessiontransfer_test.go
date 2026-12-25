package sessiontransfer

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// transferEnv is one harness home with a store over its sessions directory.
type transferEnv struct {
	home  string
	store *session.Store
}

func newTransferEnv(t *testing.T, compression session.Compression) *transferEnv {
	t.Helper()
	home := t.TempDir()
	store, err := session.NewStoreWithConfig(session.Config{
		Root:        filepath.Join(home, "sessions"),
		Compression: compression,
	})
	if err != nil {
		t.Fatalf("NewStoreWithConfig: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	return &transferEnv{home: home, store: store}
}

// seed creates a session in the env with one stored attachment referenced by a
// tool/result and one attachment reference that was never stored.
func (e *transferEnv) seed(t *testing.T) (opened *session.Session, cwd, attachmentID, missingID string) {
	t.Helper()
	cwd = t.TempDir()
	opened, err := e.store.Create(cwd, "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	image := []byte("attachment bytes for the transfer test")
	attachmentID, wrote, err := agent.SaveStoredAttachment(e.home, image)
	if err != nil || !wrote {
		t.Fatalf("SaveStoredAttachment: %v (wrote=%v)", err, wrote)
	}
	missingID = "sha256:" + strings.Repeat("ab", 32)
	for _, event := range []struct {
		typ  string
		data any
	}{
		{session.EventTurnStart, map[string]any{"turn": 1}},
		{session.EventUserMessage, map[string]any{
			"turn": 1, "step": 1,
			"message": map[string]any{
				"role": "user", "id": session.NewID(),
				"content": []any{map[string]any{"type": "text", "text": "what is this?"}},
			},
		}},
		{session.EventToolResult, map[string]any{
			"turn": 1, "step": 1,
			"message": map[string]any{
				"role": "tool", "toolCallId": "call-1",
				"content": []any{map[string]any{
					"type": "image",
					"attachment": map[string]any{
						"attachmentId": attachmentID,
						"mediaType":    "image/png",
						"name":         "shot.png",
					},
				}},
			},
		}},
		{session.EventToolResult, map[string]any{
			"turn": 1, "step": 1,
			"message": map[string]any{
				"role": "tool", "toolCallId": "call-2",
				"content": []any{map[string]any{
					"type": "text", "text": "and a lost one: " + missingID,
				}},
			},
		}},
	} {
		if _, err := opened.AppendSurface(event.typ, event.data); err != nil {
			t.Fatalf("append %s: %v", event.typ, err)
		}
	}
	return opened, cwd, attachmentID, missingID
}

// sampleArchive builds one archive from a seeded env.
func sampleArchive(t *testing.T, env *transferEnv) (manifest Manifest, log []byte, objects []AttachmentObject, headerLine []byte, snapshot session.Snapshot, opened *session.Session, cwd, attachmentID, missingID string) {
	t.Helper()
	opened, cwd, attachmentID, missingID = env.seed(t)
	snapshot, err := env.store.ExportSnapshot(context.Background(), opened.ID())
	if err != nil {
		t.Fatalf("ExportSnapshot: %v", err)
	}
	headerLine, err = session.EncodeHeader(snapshot.Header)
	if err != nil {
		t.Fatalf("EncodeHeader: %v", err)
	}
	data, err := agent.LoadStoredAttachment(env.home, attachmentID)
	if err != nil {
		t.Fatalf("LoadStoredAttachment: %v", err)
	}
	manifest = Manifest{
		Format:             FormatV1,
		Compression:        CompressionGzip,
		Encoding:           string(snapshot.Encoding),
		SourceSessionID:    snapshot.ID,
		SourceCwd:          snapshot.Cwd,
		LastSeq:            snapshot.LastSeq,
		Header:             headerLine,
		Attachments:        []Attachment{{ID: attachmentID, Size: int64(len(data))}},
		MissingAttachments: []string{missingID},
	}
	objects = []AttachmentObject{{ID: attachmentID, Data: data}}
	return manifest, snapshot.Log, objects, headerLine, snapshot, opened, cwd, attachmentID, missingID
}

func TestArchiveIsDeterministicAndRoundTrips(t *testing.T) {
	env := newTransferEnv(t, session.CompressionZstd)
	manifest, logBytes, objects, _, _, _, _, attachmentID, missingID := sampleArchive(t, env)
	image := objects[0].Data

	var first bytes.Buffer
	size, digest, err := EncodeArchive(&first, manifest, logBytes, objects)
	if err != nil {
		t.Fatalf("EncodeArchive: %v", err)
	}
	if size != int64(first.Len()) {
		t.Fatalf("size = %d, want %d", size, first.Len())
	}
	sum := sha256.Sum256(first.Bytes())
	if hex.EncodeToString(sum[:]) != digest {
		t.Fatalf("sha = %s, want the bytes' digest", digest)
	}
	// Encoding again (attachments handed in the other order) is byte identical.
	reversed := []AttachmentObject{{ID: objects[0].ID, Data: objects[0].Data}}
	var second bytes.Buffer
	if _, digest2, err := EncodeArchive(&second, manifest, logBytes, reversed); err != nil {
		t.Fatalf("second EncodeArchive: %v", err)
	} else if digest2 != digest || !bytes.Equal(first.Bytes(), second.Bytes()) {
		t.Fatal("the same archive content encoded to different bytes")
	}

	decoded, err := DecodeArchive(bytes.NewReader(first.Bytes()))
	if err != nil {
		t.Fatalf("DecodeArchive: %v", err)
	}
	if decoded.Manifest.Format != FormatV1 || decoded.Manifest.Compression != CompressionGzip {
		t.Fatalf("decoded manifest = %+v", decoded.Manifest)
	}
	if decoded.Manifest.SourceSessionID != manifest.SourceSessionID || decoded.Manifest.SourceCwd != manifest.SourceCwd {
		t.Fatalf("decoded manifest source = %s / %s", decoded.Manifest.SourceSessionID, decoded.Manifest.SourceCwd)
	}
	if decoded.Manifest.LastSeq != manifest.LastSeq {
		t.Fatalf("decoded lastSeq = %d, want %d", decoded.Manifest.LastSeq, manifest.LastSeq)
	}
	if !bytes.Equal(decoded.Log, logBytes) {
		t.Fatal("decoded log differs from the exported log")
	}
	if len(decoded.Attachments) != 1 || decoded.Attachments[0].ID != attachmentID || !bytes.Equal(decoded.Attachments[0].Data, image) {
		t.Fatalf("decoded attachments = %+v", decoded.Attachments)
	}
	if len(decoded.Manifest.MissingAttachments) != 1 || decoded.Manifest.MissingAttachments[0] != missingID {
		t.Fatalf("decoded missing = %v", decoded.Manifest.MissingAttachments)
	}
	if _, err := decoded.Manifest.HeaderValue(); err != nil {
		t.Fatalf("HeaderValue: %v", err)
	}
}

// writeTarGz builds an arbitrary tar.gz from entries, for the invalid cases.
func writeTarGz(t *testing.T, entries []struct {
	name string
	data []byte
}) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for _, entry := range entries {
		if err := tw.WriteHeader(&tar.Header{
			Name: entry.name, Mode: 0o600, Size: int64(len(entry.data)),
			Typeflag: tar.TypeReg,
		}); err != nil {
			t.Fatalf("tar header: %v", err)
		}
		if _, err := tw.Write(entry.data); err != nil {
			t.Fatalf("tar write: %v", err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatalf("tar close: %v", err)
	}
	if err := gz.Close(); err != nil {
		t.Fatalf("gzip close: %v", err)
	}
	return buf.Bytes()
}

func TestArchiveValidationRefusesBrokenArchives(t *testing.T) {
	env := newTransferEnv(t, session.CompressionZstd)
	manifest, logBytes, objects, _, _, _, _, attachmentID, _ := sampleArchive(t, env)
	validManifest, err := json.Marshal(manifest)
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	hexID := strings.TrimPrefix(attachmentID, "sha256:")
	entry := func(name string, data []byte) struct {
		name string
		data []byte
	} {
		return struct {
			name string
			data []byte
		}{name: name, data: data}
	}
	good := []struct {
		name string
		data []byte
	}{
		entry(manifestName, validManifest),
		entry(logName, logBytes),
		entry(attachmentsDir+hexID, objects[0].Data),
	}
	// Baseline: the hand-built archive decodes.
	if _, err := DecodeArchive(bytes.NewReader(writeTarGz(t, good))); err != nil {
		t.Fatalf("baseline archive: %v", err)
	}

	manifestWith := func(mutate func(*Manifest)) []byte {
		copied := manifest
		copied.Attachments = append([]Attachment(nil), manifest.Attachments...)
		copied.MissingAttachments = append([]string(nil), manifest.MissingAttachments...)
		mutate(&copied)
		raw, err := json.Marshal(copied)
		if err != nil {
			t.Fatalf("marshal manifest: %v", err)
		}
		return raw
	}
	cases := map[string][]byte{
		"not gzip": []byte("this is not a gzip stream"),
		"manifest missing": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(logName, logBytes)}),
		"log missing": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(manifestName, validManifest)}),
		"unexpected entry": writeTarGz(t, append(append([]struct {
			name string
			data []byte
		}{}, good...), entry("notes.txt", []byte("hi")))),
		"path traversal entry": writeTarGz(t, append(append([]struct {
			name string
			data []byte
		}{}, good...), entry("attachments/../escape", []byte("hi")))),
		"duplicate manifest": writeTarGz(t, append(append([]struct {
			name string
			data []byte
		}{}, good...), entry(manifestName, validManifest))),
		"attachment absent": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(manifestName, validManifest), entry(logName, logBytes)}),
		"unlisted attachment": writeTarGz(t, good[:2]),
		"attachment content wrong": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(manifestName, validManifest), entry(logName, logBytes), entry(attachmentsDir+hexID, []byte("tampered"))}),
		"bad format": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(manifestName, manifestWith(func(m *Manifest) { m.Format = "v0" })), entry(logName, logBytes), entry(attachmentsDir+hexID, objects[0].Data)}),
		"bad compression": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(manifestName, manifestWith(func(m *Manifest) { m.Compression = "zstd" })), entry(logName, logBytes), entry(attachmentsDir+hexID, objects[0].Data)}),
		"bad encoding": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(manifestName, manifestWith(func(m *Manifest) { m.Encoding = "jsonl.gzip" })), entry(logName, logBytes), entry(attachmentsDir+hexID, objects[0].Data)}),
		"bad header": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(manifestName, manifestWith(func(m *Manifest) { m.Header = json.RawMessage(`{"type":"not-session"}`) })), entry(logName, logBytes), entry(attachmentsDir+hexID, objects[0].Data)}),
		"header id mismatch": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(manifestName, manifestWith(func(m *Manifest) { m.SourceSessionID = "session-somebody-else" })), entry(logName, logBytes), entry(attachmentsDir+hexID, objects[0].Data)}),
		"bad attachment id": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(manifestName, manifestWith(func(m *Manifest) { m.Attachments[0].ID = "sha256:zz" })), entry(logName, logBytes), entry(attachmentsDir+hexID, objects[0].Data)}),
		"attachment size mismatch": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(manifestName, manifestWith(func(m *Manifest) { m.Attachments[0].Size++ })), entry(logName, logBytes), entry(attachmentsDir+hexID, objects[0].Data)}),
		"relative source cwd": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(manifestName, manifestWith(func(m *Manifest) { m.SourceCwd = "relative" })), entry(logName, logBytes), entry(attachmentsDir+hexID, objects[0].Data)}),
		"manifest not json": writeTarGz(t, []struct {
			name string
			data []byte
		}{entry(manifestName, []byte("{not json")), entry(logName, logBytes), entry(attachmentsDir+hexID, objects[0].Data)}),
	}
	for name, archive := range cases {
		if _, err := DecodeArchive(bytes.NewReader(archive)); !errors.Is(err, ErrArchiveInvalid) {
			t.Errorf("%s: err = %v, want ErrArchiveInvalid", name, err)
		}
	}
}

func TestExportImportRoundTrip(t *testing.T) {
	source := newTransferEnv(t, session.CompressionZstd)
	opened, sourceCwd, attachmentID, missingID := source.seed(t)
	lastSeq := opened.LastSeq()
	archiveDir := t.TempDir()
	outPath := filepath.Join(archiveDir, "session.tar.gz")

	summary, err := Export(context.Background(), source.store, source.home, ExportRequest{
		SessionID: opened.ID(),
		Path:      outPath,
	})
	if err != nil {
		t.Fatalf("Export: %v", err)
	}
	if summary.SessionID != opened.ID() || summary.Path != outPath {
		t.Fatalf("summary = %+v", summary)
	}
	if summary.Format != FormatV1 || summary.Compression != CompressionGzip {
		t.Fatalf("format = %s/%s", summary.Format, summary.Compression)
	}
	if summary.Attachments != 1 || len(summary.MissingAttachments) != 1 || summary.MissingAttachments[0] != missingID {
		t.Fatalf("attachments = %d, missing = %v", summary.Attachments, summary.MissingAttachments)
	}
	rawArchive, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read archive: %v", err)
	}
	if int64(len(rawArchive)) != summary.Size {
		t.Fatalf("size = %d, file = %d", summary.Size, len(rawArchive))
	}
	sum := sha256.Sum256(rawArchive)
	if hex.EncodeToString(sum[:]) != summary.SHA256 {
		t.Fatalf("sha = %s, want %s", summary.SHA256, hex.EncodeToString(sum[:]))
	}

	// The same session exports to the same bytes, and an existing file is
	// replaced atomically.
	secondPath := filepath.Join(archiveDir, "second.tar.gz")
	if err := os.WriteFile(secondPath, []byte("old content"), 0o600); err != nil {
		t.Fatalf("seed target: %v", err)
	}
	second, err := Export(context.Background(), source.store, source.home, ExportRequest{SessionID: opened.ID(), Path: secondPath})
	if err != nil {
		t.Fatalf("second Export: %v", err)
	}
	if second.SHA256 != summary.SHA256 || second.Size != summary.Size {
		t.Fatalf("second export differs: %+v vs %+v", second, summary)
	}
	secondRaw, err := os.ReadFile(secondPath)
	if err != nil {
		t.Fatalf("read second: %v", err)
	}
	if !bytes.Equal(secondRaw, rawArchive) {
		t.Fatal("deterministic export differs byte for byte")
	}

	// Import into another home, with a new cwd.
	target := newTransferEnv(t, session.CompressionZstd)
	newCwd := t.TempDir()
	result, err := Import(context.Background(), target.store, target.home, ImportRequest{
		Path: outPath,
		Cwd:  newCwd,
	})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	if !strings.HasPrefix(result.SessionID, "session-") || result.SessionID == opened.ID() {
		t.Fatalf("imported id = %q", result.SessionID)
	}
	if result.Cwd != newCwd || !result.CwdChanged || !result.ContextInjected {
		t.Fatalf("import result = %+v", result)
	}
	if result.AttachmentsWritten != 1 || result.AttachmentsReused != 0 {
		t.Fatalf("attachments written/reused = %d/%d", result.AttachmentsWritten, result.AttachmentsReused)
	}
	if result.LastSeq != lastSeq+1 {
		t.Fatalf("lastSeq = %d, want %d (context injected)", result.LastSeq, lastSeq+1)
	}
	stored, err := agent.LoadStoredAttachment(target.home, attachmentID)
	if err != nil {
		t.Fatalf("target attachment: %v", err)
	}
	if string(stored) != "attachment bytes for the transfer test" {
		t.Fatalf("stored attachment bytes = %q", stored)
	}
	imported, err := target.store.Open(result.SessionID)
	if err != nil {
		t.Fatalf("open imported: %v", err)
	}
	if imported.Cwd() != newCwd {
		t.Fatalf("imported cwd = %q, want %q", imported.Cwd(), newCwd)
	}
	if imported.Header().AgentPreset != "std-no-subagent" {
		t.Fatalf("agent preset = %q", imported.Header().AgentPreset)
	}
	contextEvents := imported.Events(session.EventSystemMessage)
	if len(contextEvents) != 1 {
		t.Fatalf("system/message = %d, want 1", len(contextEvents))
	}
	var note struct {
		Message struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		} `json:"message"`
	}
	if err := json.Unmarshal(contextEvents[0].Data, &note); err != nil {
		t.Fatalf("decode note: %v", err)
	}
	wantNote := "session transferred, cwd changed from " + sourceCwd + " to " + newCwd
	if len(note.Message.Content) != 1 || note.Message.Content[0].Text != wantNote {
		t.Fatalf("note text = %q, want %q", note.Message.Content, wantNote)
	}
	if err := imported.Close(); err != nil {
		t.Fatalf("close imported handle: %v", err)
	}
	target.store.Forget(result.SessionID)
	// A fresh store instance over the same home sees the imported session too.
	reopenedStore, err := session.NewStoreWithConfig(session.Config{
		Root:        filepath.Join(target.home, "sessions"),
		Compression: session.CompressionZstd,
	})
	if err != nil {
		t.Fatalf("reopen store: %v", err)
	}
	defer reopenedStore.Close()
	if reopened, err := reopenedStore.Open(result.SessionID); err != nil || reopened.Cwd() != newCwd {
		t.Fatalf("reopen imported session: %v", err)
	}
}

func TestImportReusesAttachmentsAndKeepsSameCwdContextFree(t *testing.T) {
	source := newTransferEnv(t, session.CompressionZstd)
	opened, sourceCwd, _, _ := source.seed(t)
	archivePath := filepath.Join(t.TempDir(), "a.tar.gz")
	if _, err := Export(context.Background(), source.store, source.home, ExportRequest{SessionID: opened.ID(), Path: archivePath}); err != nil {
		t.Fatalf("Export: %v", err)
	}
	target := newTransferEnv(t, session.CompressionZstd)
	first, err := Import(context.Background(), target.store, target.home, ImportRequest{Path: archivePath, Cwd: sourceCwd})
	if err != nil {
		t.Fatalf("first Import: %v", err)
	}
	if first.CwdChanged || first.ContextInjected {
		t.Fatalf("same cwd still rewrote or injected: %+v", first)
	}
	second, err := Import(context.Background(), target.store, target.home, ImportRequest{Path: archivePath, Cwd: sourceCwd})
	if err != nil {
		t.Fatalf("second Import: %v", err)
	}
	if second.SessionID == first.SessionID {
		t.Fatal("two imports without a pinned id produced the same session id")
	}
	if second.AttachmentsWritten != 0 || second.AttachmentsReused != 1 {
		t.Fatalf("attachments written/reused = %d/%d, want 0/1", second.AttachmentsWritten, second.AttachmentsReused)
	}
	pinned := "pinned-transfer-id"
	pinnedResult, err := Import(context.Background(), target.store, target.home, ImportRequest{Path: archivePath, Cwd: sourceCwd, SessionID: pinned})
	if err != nil {
		t.Fatalf("pinned Import: %v", err)
	}
	if pinnedResult.SessionID != session.NormalizeSessionID(pinned) {
		t.Fatalf("pinned id = %q, want %q", pinnedResult.SessionID, session.NormalizeSessionID(pinned))
	}
	if _, err := Import(context.Background(), target.store, target.home, ImportRequest{Path: archivePath, Cwd: sourceCwd, SessionID: pinned}); !errors.Is(err, ErrSessionExists) {
		t.Fatalf("duplicate pinned import = %v, want ErrSessionExists", err)
	}
}

func TestExportAndImportRefusals(t *testing.T) {
	env := newTransferEnv(t, session.CompressionZstd)
	opened, sourceCwd, _, _ := env.seed(t)

	if _, err := Export(context.Background(), env.store, env.home, ExportRequest{SessionID: "session-absent", Path: filepath.Join(t.TempDir(), "x.tar.gz")}); !errors.Is(err, ErrNotFound) {
		t.Fatalf("export absent = %v, want ErrNotFound", err)
	}
	if _, err := Export(context.Background(), env.store, env.home, ExportRequest{SessionID: opened.ID(), Path: "relative.tar.gz"}); !errors.Is(err, ErrPathInvalid) {
		t.Fatalf("export relative path = %v, want ErrPathInvalid", err)
	}
	if _, err := Export(context.Background(), env.store, env.home, ExportRequest{SessionID: opened.ID(), Path: filepath.Join(t.TempDir(), "no-such-dir", "x.tar.gz")}); !errors.Is(err, ErrPathInvalid) {
		t.Fatalf("export missing parent = %v, want ErrPathInvalid", err)
	}
	if _, err := Export(context.Background(), env.store, env.home, ExportRequest{SessionID: opened.ID(), Path: t.TempDir()}); !errors.Is(err, ErrPathInvalid) {
		t.Fatalf("export to a directory = %v, want ErrPathInvalid", err)
	}
	if _, err := Export(context.Background(), env.store, env.home, ExportRequest{Path: filepath.Join(t.TempDir(), "x.tar.gz")}); !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("export without an id = %v, want ErrInvalidRequest", err)
	}

	// A foreign lease is the "in use" answer.
	other, err := session.NewStoreWithConfig(session.Config{Root: filepath.Join(env.home, "sessions"), Compression: session.CompressionZstd})
	if err != nil {
		t.Fatalf("second store: %v", err)
	}
	defer other.Close()
	if _, err := Export(context.Background(), other, env.home, ExportRequest{SessionID: opened.ID(), Path: filepath.Join(t.TempDir(), "x.tar.gz")}); !errors.Is(err, ErrSessionActive) {
		t.Fatalf("export under a foreign lease = %v, want ErrSessionActive", err)
	}

	archivePath := filepath.Join(t.TempDir(), "a.tar.gz")
	if _, err := Export(context.Background(), env.store, env.home, ExportRequest{SessionID: opened.ID(), Path: archivePath}); err != nil {
		t.Fatalf("Export: %v", err)
	}
	target := newTransferEnv(t, session.CompressionZstd)
	if _, err := Import(context.Background(), target.store, target.home, ImportRequest{Path: "relative.tar.gz", Cwd: t.TempDir()}); !errors.Is(err, ErrPathInvalid) {
		t.Fatalf("import relative archive = %v, want ErrPathInvalid", err)
	}
	if _, err := Import(context.Background(), target.store, target.home, ImportRequest{Path: filepath.Join(t.TempDir(), "absent.tar.gz"), Cwd: t.TempDir()}); !errors.Is(err, ErrPathInvalid) {
		t.Fatalf("import absent archive = %v, want ErrPathInvalid", err)
	}
	if _, err := Import(context.Background(), target.store, target.home, ImportRequest{Path: archivePath, Cwd: "relative/cwd"}); !errors.Is(err, ErrCwdInvalid) {
		t.Fatalf("import relative cwd = %v, want ErrCwdInvalid", err)
	}
	missingCwd := filepath.Join(t.TempDir(), "no-such-dir")
	if _, err := Import(context.Background(), target.store, target.home, ImportRequest{Path: archivePath, Cwd: missingCwd}); !errors.Is(err, ErrCwdMissing) {
		t.Fatalf("import missing cwd = %v, want ErrCwdMissing", err)
	}
	garbage := filepath.Join(t.TempDir(), "garbage.tar.gz")
	if err := os.WriteFile(garbage, []byte("not an archive"), 0o600); err != nil {
		t.Fatalf("write garbage: %v", err)
	}
	if _, err := Import(context.Background(), target.store, target.home, ImportRequest{Path: garbage, Cwd: t.TempDir()}); !errors.Is(err, ErrArchiveInvalid) {
		t.Fatalf("import garbage = %v, want ErrArchiveInvalid", err)
	}
	// A refused import left no session directory behind.
	if entries, err := target.store.List(); err != nil || len(entries) != 0 {
		t.Fatalf("refused imports created sessions: %v, %v", entries, err)
	}

	result, err := Import(context.Background(), target.store, target.home, ImportRequest{Path: archivePath, Cwd: missingCwd, CreateCwd: true})
	if err != nil {
		t.Fatalf("import with CreateCwd: %v", err)
	}
	if info, err := os.Stat(missingCwd); err != nil || !info.IsDir() {
		t.Fatalf("create cwd: %v", err)
	}
	// DefaultImportCwd answers the source cwd; garbage is an invalid archive.
	if cwd, ok, err := DefaultImportCwd(archivePath); err != nil || !ok || cwd != sourceCwd {
		t.Fatalf("DefaultImportCwd = %q, %v, %v", cwd, ok, err)
	}
	if _, _, err := DefaultImportCwd(garbage); !errors.Is(err, ErrArchiveInvalid) {
		t.Fatalf("DefaultImportCwd garbage = %v, want ErrArchiveInvalid", err)
	}
	if _, _, err := DefaultImportCwd(filepath.Join(t.TempDir(), "absent.tar.gz")); !errors.Is(err, ErrPathInvalid) {
		t.Fatalf("DefaultImportCwd absent = %v, want ErrPathInvalid", err)
	}
	if _, err := ReadManifest(archivePath); err != nil {
		t.Fatalf("ReadManifest: %v", err)
	}
	_ = result
}

func TestDeleteRemovesSessionAndSidecarRecords(t *testing.T) {
	env := newTransferEnv(t, session.CompressionZstd)
	opened, cwd, _, _ := env.seed(t)
	archivePath := filepath.Join(t.TempDir(), "a.tar.gz")
	if _, err := Export(context.Background(), env.store, env.home, ExportRequest{SessionID: opened.ID(), Path: archivePath}); err != nil {
		t.Fatalf("Export: %v", err)
	}
	target := newTransferEnv(t, session.CompressionZstd)
	result, err := Import(context.Background(), target.store, target.home, ImportRequest{Path: archivePath, Cwd: cwd})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	id := result.SessionID

	// Sidecar records keyed by the session id: the archive set and its draft.
	archivedPath := filepath.Join(target.home, archivedSetFileName)
	if err := os.WriteFile(archivedPath, []byte(`{"archivedSessionIds":["session-keep","`+id+`"]}`), 0o644); err != nil {
		t.Fatalf("write archive set: %v", err)
	}
	draftPath := filepath.Join(target.home, filepath.FromSlash(draftsDirPath), id+".json")
	if err := os.MkdirAll(filepath.Dir(draftPath), 0o700); err != nil {
		t.Fatalf("make drafts dir: %v", err)
	}
	if err := os.WriteFile(draftPath, []byte(`{"version":1,"record":{"text":"draft"}}`), 0o600); err != nil {
		t.Fatalf("write draft: %v", err)
	}

	deleted, err := Delete(context.Background(), target.store, target.home, DeleteRequest{SessionID: id})
	if err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if !deleted.Deleted || deleted.AlreadyAbsent || deleted.SessionID != id {
		t.Fatalf("delete result = %+v", deleted)
	}
	if target.store.Exists(id) {
		t.Fatal("session files survived delete")
	}
	archivedRaw, err := os.ReadFile(archivedPath)
	if err != nil {
		t.Fatalf("read archive set: %v", err)
	}
	var archived struct {
		ArchivedSessionIDs []string `json:"archivedSessionIds"`
	}
	if err := json.Unmarshal(archivedRaw, &archived); err != nil {
		t.Fatalf("decode archive set: %v", err)
	}
	if len(archived.ArchivedSessionIDs) != 1 || archived.ArchivedSessionIDs[0] != "session-keep" {
		t.Fatalf("archive set = %v, want only session-keep", archived.ArchivedSessionIDs)
	}
	if _, err := os.Stat(draftPath); !os.IsNotExist(err) {
		t.Fatalf("draft survived delete: %v", err)
	}

	again, err := Delete(context.Background(), target.store, target.home, DeleteRequest{SessionID: id})
	if err != nil {
		t.Fatalf("second Delete: %v", err)
	}
	if again.Deleted || !again.AlreadyAbsent {
		t.Fatalf("second delete result = %+v", again)
	}
	if _, err := Delete(context.Background(), target.store, target.home, DeleteRequest{}); !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("delete without id = %v, want ErrInvalidRequest", err)
	}

	// A foreign lease is the "in use" answer.
	if _, err := Delete(context.Background(), target.store, target.home, DeleteRequest{SessionID: opened.ID()}); err != nil {
		// opened belongs to the source env, absent in target: a successful no-op.
		t.Fatalf("delete of an absent foreign session: %v", err)
	}
	holder, err := session.NewStoreWithConfig(session.Config{Root: filepath.Join(target.home, "sessions"), Compression: session.CompressionZstd})
	if err != nil {
		t.Fatalf("holder store: %v", err)
	}
	defer holder.Close()
	importedAgain, err := Import(context.Background(), holder, target.home, ImportRequest{Path: archivePath, Cwd: cwd})
	if err != nil {
		t.Fatalf("same-process import: %v", err)
	}
	held, err := target.store.Open(importedAgain.SessionID)
	if err != nil {
		t.Fatalf("open held: %v", err)
	}
	if _, err := Delete(context.Background(), holder, target.home, DeleteRequest{SessionID: held.ID()}); !errors.Is(err, ErrSessionActive) {
		t.Fatalf("delete under a foreign lease = %v, want ErrSessionActive", err)
	}
}
