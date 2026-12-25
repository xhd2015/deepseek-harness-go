package api

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// invokeTransfer drives one session-transfer unary method with the gateway's
// {"request": {...}} envelope.
func invokeTransfer(f *fixture, t *testing.T, endpoint string, args map[string]any) result {
	t.Helper()
	return f.invoke(t, endpoint, map[string]any{"request": args})
}

func mustJSON(t *testing.T, raw json.RawMessage, out any) {
	t.Helper()
	if err := json.Unmarshal(raw, out); err != nil {
		t.Fatalf("decode %s: %v", raw, err)
	}
}

func TestSessionExportWritesCompleteArchive(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"role": "user", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": "hello"}},
		},
	}); err != nil {
		t.Fatalf("append: %v", err)
	}
	outPath := filepath.Join(t.TempDir(), "session.tar.gz")
	var summary struct {
		SessionID          string   `json:"sessionId"`
		Path               string   `json:"path"`
		Format             string   `json:"format"`
		Compression        string   `json:"compression"`
		Size               int64    `json:"size"`
		SHA256             string   `json:"sha256"`
		Attachments        int      `json:"attachments"`
		MissingAttachments []string `json:"missingAttachments"`
	}
	mustJSON(t, invokeTransfer(f, t, "session/export", map[string]any{
		"sessionId": opened.ID(), "path": outPath,
	}).mustSucceed(t), &summary)
	if summary.SessionID != opened.ID() || summary.Path != outPath {
		t.Fatalf("summary = %+v", summary)
	}
	if summary.Format != "dsh-session-archive/v1" || summary.Compression != "gzip" {
		t.Fatalf("format = %s/%s", summary.Format, summary.Compression)
	}
	if summary.Attachments != 0 || summary.MissingAttachments == nil {
		t.Fatalf("attachments=%d missing=%v", summary.Attachments, summary.MissingAttachments)
	}
	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("archive: %v", err)
	}
	if int64(len(raw)) != summary.Size {
		t.Fatalf("size = %d, file = %d", summary.Size, len(raw))
	}
	sum := sha256.Sum256(raw)
	if hex.EncodeToString(sum[:]) != summary.SHA256 {
		t.Fatalf("sha = %s", summary.SHA256)
	}
	// The same session exports to the same bytes.
	secondPath := filepath.Join(t.TempDir(), "again.tar.gz")
	var second struct {
		SHA256 string `json:"sha256"`
		Size   int64  `json:"size"`
	}
	mustJSON(t, invokeTransfer(f, t, "session/export", map[string]any{
		"sessionId": opened.ID(), "path": secondPath,
	}).mustSucceed(t), &second)
	if second.SHA256 != summary.SHA256 || second.Size != summary.Size {
		t.Fatalf("second export = %+v, want %+v", second, summary)
	}

	invokeTransfer(f, t, "session/export", map[string]any{
		"sessionId": "session-absent", "path": outPath,
	}).mustFail(t, CodeNotFound)
	invokeTransfer(f, t, "session/export", map[string]any{
		"sessionId": opened.ID(), "path": "relative.tar.gz",
	}).mustFail(t, CodePathInvalid)
	invokeTransfer(f, t, "session/export", map[string]any{
		"sessionId": opened.ID(), "path": filepath.Join(t.TempDir(), "no-dir", "x.tar.gz"),
	}).mustFail(t, CodePathInvalid)
	invokeTransfer(f, t, "session/export", map[string]any{
		"path": outPath,
	}).mustFail(t, CodeBadRequest)
}

func TestSessionImportCreatesSessionAndRefusals(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	archivePath := filepath.Join(t.TempDir(), "session.tar.gz")
	invokeTransfer(f, t, "session/export", map[string]any{
		"sessionId": opened.ID(), "path": archivePath,
	}).mustSucceed(t)

	newCwd := filepath.Join(t.TempDir(), "project-two")
	var result struct {
		SessionID          string `json:"sessionId"`
		Cwd                string `json:"cwd"`
		CwdChanged         bool   `json:"cwdChanged"`
		ContextInjected    bool   `json:"contextInjected"`
		AttachmentsWritten int    `json:"attachmentsWritten"`
		AttachmentsReused  int    `json:"attachmentsReused"`
		LastSeq            int64  `json:"lastSeq"`
	}
	// A missing cwd without createCwd is refused and creates nothing.
	invokeTransfer(f, t, "session/import", map[string]any{
		"path": archivePath, "cwd": newCwd,
	}).mustFail(t, CodeCwdMissing)
	if _, err := os.Stat(newCwd); !os.IsNotExist(err) {
		t.Fatalf("refused import created the cwd: %v", err)
	}
	mustJSON(t, invokeTransfer(f, t, "session/import", map[string]any{
		"path": archivePath, "cwd": newCwd, "createCwd": true,
	}).mustSucceed(t), &result)
	if result.SessionID == "" || result.SessionID == opened.ID() || result.SessionID == "session-absent" {
		t.Fatalf("imported id = %q", result.SessionID)
	}
	if result.Cwd != newCwd || !result.CwdChanged || !result.ContextInjected {
		t.Fatalf("import result = %+v", result)
	}
	if result.AttachmentsWritten != 0 || result.AttachmentsReused != 0 {
		t.Fatalf("attachments = %d/%d", result.AttachmentsWritten, result.AttachmentsReused)
	}
	if result.LastSeq != opened.LastSeq()+1 {
		t.Fatalf("lastSeq = %d, want %d", result.LastSeq, opened.LastSeq()+1)
	}
	imported, err := f.store.Open(result.SessionID)
	if err != nil {
		t.Fatalf("open imported: %v", err)
	}
	if imported.Cwd() != newCwd {
		t.Fatalf("imported cwd = %q, want %q", imported.Cwd(), newCwd)
	}
	if len(imported.Events(session.EventSystemMessage)) != 1 {
		t.Fatal("imported session has no context message")
	}
	_ = imported.Close()
	f.store.Forget(result.SessionID)

	// Pin the id: importing again onto the same id is refused.
	pinned := session.NormalizeSessionID("imported-pinned")
	invokeTransfer(f, t, "session/import", map[string]any{
		"path": archivePath, "cwd": newCwd, "sessionId": pinned,
	}).mustSucceed(t)
	invokeTransfer(f, t, "session/import", map[string]any{
		"path": archivePath, "cwd": newCwd, "sessionId": pinned,
	}).mustFail(t, CodeSessionExists)

	invokeTransfer(f, t, "session/import", map[string]any{
		"path": archivePath, "cwd": "relative/cwd",
	}).mustFail(t, CodeCwdInvalid)
	invokeTransfer(f, t, "session/import", map[string]any{
		"path": archivePath, "cwd": newCwd, "createCwd": true, "sessionId": "   ",
	}).mustSucceed(t)
	invokeTransfer(f, t, "session/import", map[string]any{
		"path": "relative.tar.gz", "cwd": newCwd,
	}).mustFail(t, CodePathInvalid)

	garbage := filepath.Join(t.TempDir(), "garbage.tar.gz")
	if err := os.WriteFile(garbage, []byte("not an archive"), 0o600); err != nil {
		t.Fatalf("write garbage: %v", err)
	}
	invokeTransfer(f, t, "session/import", map[string]any{
		"path": garbage, "cwd": newCwd,
	}).mustFail(t, CodeArchiveInvalid)
}

func TestSessionDeleteRemovesSessionDraftAndArchiveEntry(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	id := opened.ID()
	if f.service.archived == nil {
		t.Fatal("fixture has no archive store")
	}
	if err := f.service.archived.add(id); err != nil {
		t.Fatalf("archive add: %v", err)
	}
	if err := f.service.drafts.Set(id, "a saved draft"); err != nil {
		t.Fatalf("draft set: %v", err)
	}
	var result struct {
		SessionID     string `json:"sessionId"`
		Deleted       bool   `json:"deleted"`
		AlreadyAbsent bool   `json:"alreadyAbsent"`
	}
	mustJSON(t, invokeTransfer(f, t, "session/delete", map[string]any{"sessionId": id}).mustSucceed(t), &result)
	if result.SessionID != id || !result.Deleted || result.AlreadyAbsent {
		t.Fatalf("delete result = %+v", result)
	}
	if f.store.Exists(id) {
		t.Fatal("session files survived delete")
	}
	if f.service.archived.contains(id) {
		t.Fatal("archive set still lists the deleted session")
	}
	if got := f.service.drafts.Get(id); got != "" {
		t.Fatalf("draft survived delete: %q", got)
	}
	mustJSON(t, invokeTransfer(f, t, "session/delete", map[string]any{"sessionId": id}).mustSucceed(t), &result)
	if result.Deleted || !result.AlreadyAbsent {
		t.Fatalf("second delete result = %+v", result)
	}
	// An id that was never here is a successful delete too.
	mustJSON(t, invokeTransfer(f, t, "session/delete", map[string]any{"sessionId": "session-never"}).mustSucceed(t), &result)
	if result.Deleted || !result.AlreadyAbsent {
		t.Fatalf("absent delete result = %+v", result)
	}
	invokeTransfer(f, t, "session/delete", map[string]any{}).mustFail(t, CodeBadRequest)
}

func TestSessionTransferRefusesBusyDraining(t *testing.T) {
	block := make(chan struct{})
	t.Cleanup(func() { close(block) })
	f := newBlockingFixture(t, block)
	opened := f.createSession(t)
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(),
			"content":   []map[string]any{{"type": "text", "text": "go"}},
		},
	}).mustSucceed(t)
	deadline := time.Now().Add(5 * time.Second)
	for !f.runner.Busy(opened.ID()) && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if !f.runner.Busy(opened.ID()) {
		t.Fatal("the turn never started")
	}
	invokeTransfer(f, t, "session/export", map[string]any{
		"sessionId": opened.ID(), "path": filepath.Join(t.TempDir(), "x.tar.gz"),
	}).mustFail(t, CodeSessionActive)
	invokeTransfer(f, t, "session/delete", map[string]any{"sessionId": opened.ID()}).mustFail(t, CodeSessionActive)

	quiet := newFixture(t)
	quiet.service.cfg.Draining = func() bool { return true }
	invokeTransfer(quiet, t, "session/import", map[string]any{"path": "/tmp/x.tar.gz", "cwd": "/tmp"}).mustFail(t, CodeShuttingDown)
}
