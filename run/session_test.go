package run

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/host"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// seedCLIHome writes one session into a fresh dsh-go home and returns the home,
// the session id and the session's cwd.
func seedCLIHome(t *testing.T) (home, id, cwd string) {
	t.Helper()
	t.Setenv(EnvSessionsRoot, "")
	home = t.TempDir()
	cwd = t.TempDir()
	store, err := host.OpenStore(Options{DataDir: home})
	if err != nil {
		t.Fatalf("OpenStore: %v", err)
	}
	opened, err := store.Create(cwd, "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	id = opened.ID()
	if _, err := opened.AppendSurface(session.EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatalf("append: %v", err)
	}
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"role": "user", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": "hi"}},
		},
	}); err != nil {
		t.Fatalf("append: %v", err)
	}
	if err := opened.Close(); err != nil {
		t.Fatalf("close session: %v", err)
	}
	if err := store.Close(); err != nil {
		t.Fatalf("close store: %v", err)
	}
	return home, id, cwd
}

func runCLI(t *testing.T, opts Options, args ...string) (code int, stdout, stderr string) {
	t.Helper()
	var out, errOut bytes.Buffer
	code = runSession(args, opts, &out, &errOut)
	return code, out.String(), errOut.String()
}

func TestSessionCLIExport(t *testing.T) {
	home, id, _ := seedCLIHome(t)
	outPath := filepath.Join(t.TempDir(), "one.tar.gz")

	code, stdout, stderr := runCLI(t, Options{}, "export", id, "-o", outPath, "--home", home)
	if code != 0 {
		t.Fatalf("export exit = %d, stderr = %s", code, stderr)
	}
	if stderr != "" {
		t.Fatalf("export stderr = %q", stderr)
	}
	if strings.Count(stdout, "\n") != 1 {
		t.Fatalf("export stdout is not one line: %q", stdout)
	}
	for _, want := range []string{"exported", id, "sha256"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("export stdout = %q, missing %q", stdout, want)
		}
	}
	if strings.Contains(stdout, "\x1b") {
		t.Fatalf("export stdout has ANSI escapes: %q", stdout)
	}
	if raw, err := os.ReadFile(outPath); err != nil || len(raw) == 0 {
		t.Fatalf("archive = %d bytes, %v", len(raw), err)
	}

	// --json prints one JSON line carrying the file and digest.
	jsonPath := filepath.Join(t.TempDir(), "two.tar.gz")
	code, stdout, stderr = runCLI(t, Options{}, "export", id, "--json", "-o", jsonPath, "--home", home)
	if code != 0 {
		t.Fatalf("export --json exit = %d, stderr = %s", code, stderr)
	}
	if strings.Contains(stdout, "\x1b") {
		t.Fatalf("export --json stdout has ANSI escapes: %q", stdout)
	}
	var described struct {
		SessionID   string `json:"sessionId"`
		File        string `json:"file"`
		Format      string `json:"format"`
		Compression string `json:"compression"`
		Size        int64  `json:"size"`
		SHA256      string `json:"sha256"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &described); err != nil {
		t.Fatalf("export --json stdout = %q: %v", stdout, err)
	}
	if described.SessionID != id || described.File != jsonPath || described.Format != "dsh-session-archive/v1" || described.SHA256 == "" {
		t.Fatalf("--json descriptor = %+v", described)
	}

	// Without -o the archive lands in the current directory as <id>.tar.gz.
	chdir := t.TempDir()
	t.Chdir(chdir)
	code, stdout, stderr = runCLI(t, Options{DataDir: home}, "export", id)
	if code != 0 {
		t.Fatalf("default-target export exit = %d, stderr = %s", code, stderr)
	}
	if _, err := os.Stat(filepath.Join(chdir, id+".tar.gz")); err != nil {
		t.Fatalf("default target: %v", err)
	}
	if !strings.Contains(stdout, "./"+id+".tar.gz") {
		t.Fatalf("default-target stdout = %q", stdout)
	}

	// Refusals: missing session and relative path exit 1 with a message.
	code, _, stderr = runCLI(t, Options{}, "export", "session-absent", "--home", home)
	if code != 1 || !strings.Contains(stderr, "dsh-go: session export:") {
		t.Fatalf("export absent: code=%d stderr=%q", code, stderr)
	}
	// A relative -o is resolved against the current directory.
	relativeDir := t.TempDir()
	t.Chdir(relativeDir)
	code, stdout, stderr = runCLI(t, Options{}, "export", id, "-o", "relative.tar.gz", "--home", home)
	if code != 0 {
		t.Fatalf("export relative: code=%d stderr=%q", code, stderr)
	}
	if _, err := os.Stat(filepath.Join(relativeDir, "relative.tar.gz")); err != nil {
		t.Fatalf("relative -o target: %v", err)
	}

	// Usage errors exit 2 with the command's help.
	code, _, stderr = runCLI(t, Options{}, "export")
	if code != 2 || !strings.Contains(stderr, "Usage: dsh-go session export") {
		t.Fatalf("export usage: code=%d stderr=%q", code, stderr)
	}
	code, stdout, _ = runCLI(t, Options{}, "export", "-h")
	if code != 0 || !strings.Contains(stdout, "Usage: dsh-go session export") {
		t.Fatalf("export -h: code=%d stdout=%q", code, stdout)
	}
}

func TestSessionCLIImport(t *testing.T) {
	sourceHome, id, sourceCwd := seedCLIHome(t)
	archive := filepath.Join(t.TempDir(), "session.tar.gz")
	if code, _, stderr := runCLI(t, Options{}, "export", id, "-o", archive, "--home", sourceHome); code != 0 {
		t.Fatalf("export exit = %d, stderr = %s", code, stderr)
	}
	targetHome := t.TempDir()
	newCwd := filepath.Join(t.TempDir(), "work")

	// A missing cwd without --create-cwd is refused.
	code, _, stderr := runCLI(t, Options{}, "import", archive, "--cwd", newCwd, "--home", targetHome)
	if code != 1 || !strings.Contains(stderr, "dsh-go: session import:") {
		t.Fatalf("import missing cwd: code=%d stderr=%q", code, stderr)
	}

	// --create-cwd creates it and reports it; the new session id is printed.
	code, stdout, stderr := runCLI(t, Options{}, "import", archive, "--cwd", newCwd, "--create-cwd", "--home", targetHome)
	if code != 0 {
		t.Fatalf("import exit = %d, stderr = %s", code, stderr)
	}
	if !strings.Contains(stdout, "imported") || !strings.Contains(stdout, newCwd) {
		t.Fatalf("import stdout = %q", stdout)
	}
	for _, note := range []string{"cwd created", "context note injected"} {
		if !strings.Contains(stdout, note) {
			t.Errorf("import stdout = %q, missing %q", stdout, note)
		}
	}
	if strings.Contains(stdout, "\x1b") {
		t.Fatalf("import stdout has ANSI escapes: %q", stdout)
	}

	// --json gives the machine-readable result, including the new id.
	code, stdout, stderr = runCLI(t, Options{}, "import", archive, "--cwd", newCwd, "--json", "--home", targetHome)
	if code != 0 {
		t.Fatalf("import --json exit = %d, stderr = %s", code, stderr)
	}
	var described struct {
		File               string `json:"file"`
		SessionID          string `json:"sessionId"`
		Cwd                string `json:"cwd"`
		CwdChanged         bool   `json:"cwdChanged"`
		ContextInjected    bool   `json:"contextInjected"`
		AttachmentsWritten int    `json:"attachmentsWritten"`
		AttachmentsReused  int    `json:"attachmentsReused"`
		LastSeq            int64  `json:"lastSeq"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &described); err != nil {
		t.Fatalf("import --json stdout = %q: %v", stdout, err)
	}
	if described.File != archive || described.SessionID == "" || described.Cwd != newCwd || !described.CwdChanged || !described.ContextInjected {
		t.Fatalf("import --json = %+v", described)
	}
	if described.LastSeq != 2 {
		t.Fatalf("import --json lastSeq = %d, want 2 (turn/start, user/message, context)", described.LastSeq)
	}
	store, err := host.OpenStore(Options{DataDir: targetHome})
	if err != nil {
		t.Fatalf("OpenStore(target): %v", err)
	}
	defer store.Close()
	imported, err := store.Open(described.SessionID)
	if err != nil {
		t.Fatalf("imported session not found: %v", err)
	}
	if imported.Cwd() != newCwd {
		t.Fatalf("imported cwd = %q, want %q", imported.Cwd(), newCwd)
	}
	if err := imported.Close(); err != nil {
		t.Fatalf("close imported: %v", err)
	}

	// Without --cwd the import uses the archive's source cwd, which is unchanged,
	// so no context note is injected.
	sameHome := t.TempDir()
	code, stdout, stderr = runCLI(t, Options{}, "import", archive, "--home", sameHome)
	if code != 0 {
		t.Fatalf("import default cwd exit = %d, stderr = %s", code, stderr)
	}
	if !strings.Contains(stdout, sourceCwd) {
		t.Fatalf("import default cwd stdout = %q, want source cwd %s", stdout, sourceCwd)
	}
	if strings.Contains(stdout, "context note injected") {
		t.Fatalf("importing at the source cwd injected a context note: %q", stdout)
	}

	// --id pins the new id; importing the same id again is refused.
	pinned := "cli-pinned"
	code, stdout, stderr = runCLI(t, Options{}, "import", archive, "--cwd", newCwd, "--id", pinned, "--json", "--home", targetHome)
	if code != 0 {
		t.Fatalf("pinned import exit = %d, stderr = %s", code, stderr)
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &described); err != nil {
		t.Fatalf("pinned import json: %v", err)
	}
	if described.SessionID != session.NormalizeSessionID(pinned) {
		t.Fatalf("pinned id = %q", described.SessionID)
	}
	code, _, stderr = runCLI(t, Options{}, "import", archive, "--cwd", newCwd, "--id", pinned, "--home", targetHome)
	if code != 1 || !strings.Contains(stderr, "dsh-go: session import:") {
		t.Fatalf("duplicate pinned import: code=%d stderr=%q", code, stderr)
	}

	// An unreadable archive is an archive error, not a crash.
	garbage := filepath.Join(t.TempDir(), "garbage.tar.gz")
	if err := os.WriteFile(garbage, []byte("nope"), 0o600); err != nil {
		t.Fatalf("write garbage: %v", err)
	}
	code, _, stderr = runCLI(t, Options{}, "import", garbage, "--cwd", newCwd, "--home", targetHome)
	if code != 1 || !strings.Contains(stderr, "dsh-go: session import:") {
		t.Fatalf("garbage import: code=%d stderr=%q", code, stderr)
	}
}

func TestSessionCLIDeleteAndHelp(t *testing.T) {
	home, id, _ := seedCLIHome(t)

	code, stdout, stderr := runCLI(t, Options{}, "delete", id, "--home", home)
	if code != 0 {
		t.Fatalf("delete exit = %d, stderr = %s", code, stderr)
	}
	if strings.TrimSpace(stdout) != "deleted  "+id {
		t.Fatalf("delete stdout = %q", stdout)
	}
	code, stdout, stderr = runCLI(t, Options{}, "delete", id, "--home", home)
	if code != 0 {
		t.Fatalf("second delete exit = %d, stderr = %s", code, stderr)
	}
	if !strings.Contains(stdout, "already absent") {
		t.Fatalf("second delete stdout = %q", stdout)
	}

	// --json reports the machine-readable result; Options.DataDir is honoured.
	home2, id2, _ := seedCLIHome(t)
	code, stdout, stderr = runCLI(t, Options{DataDir: home2}, "delete", id2, "--json")
	if code != 0 {
		t.Fatalf("delete --json exit = %d, stderr = %s", code, stderr)
	}
	var deleted struct {
		SessionID     string `json:"sessionId"`
		Deleted       bool   `json:"deleted"`
		AlreadyAbsent bool   `json:"alreadyAbsent"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &deleted); err != nil {
		t.Fatalf("delete --json stdout = %q: %v", stdout, err)
	}
	if deleted.SessionID != id2 || !deleted.Deleted || deleted.AlreadyAbsent {
		t.Fatalf("delete --json = %+v", deleted)
	}
	code, _, stderr = runCLI(t, Options{DataDir: home2}, "delete")
	if code != 2 || !strings.Contains(stderr, "Usage: dsh-go session delete") {
		t.Fatalf("delete usage: code=%d stderr=%q", code, stderr)
	}

	code, _, stderr = runCLI(t, Options{}, "session-no-such-command")
	if code != 2 || !strings.Contains(stderr, "Usage: dsh-go session") {
		t.Fatalf("unknown session command: code=%d stderr=%q", code, stderr)
	}
	code, stdout, _ = runCLI(t, Options{})
	if code != 0 || !strings.Contains(stdout, "Usage: dsh-go session") {
		t.Fatalf("session help: code=%d stdout=%q", code, stdout)
	}
	code, stdout, _ = runCLI(t, Options{}, "-h")
	if code != 0 || !strings.Contains(stdout, "export") {
		t.Fatalf("session -h: code=%d stdout=%q", code, stdout)
	}
}

func TestSplitCommandRecognizesSession(t *testing.T) {
	head, command, tail := splitCommand([]string{"--home", "/tmp/h", "session", "export", "session-abc"})
	if command != "session" {
		t.Fatalf("command = %q", command)
	}
	if strings.Join(head, " ") != "--home /tmp/h" {
		t.Fatalf("head = %v", head)
	}
	if strings.Join(tail, " ") != "export session-abc" {
		t.Fatalf("tail = %v", tail)
	}
}
