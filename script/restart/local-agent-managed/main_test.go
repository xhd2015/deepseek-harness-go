package main

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeDeps records every command and answers HTTP from a scripted server, so the
// whole sequence runs without local-agent, go, or a live dsh-go.
type fakeDeps struct {
	deps

	mu       sync.Mutex
	commands []string
	// listOutput is what `local-agent service list` prints, replaced after each
	// listing so a restart can report a new pid.
	listOutputs []string
	// buildErr / restartErr fail those steps.
	buildErr   error
	restartErr error
	// server answers the two SSE routes and health.
	server *httptest.Server
	// clock is advanced by sleep, so waits cost no real time.
	clock time.Time
}

func newFakeDeps(t *testing.T, server *httptest.Server) *fakeDeps {
	t.Helper()
	f := &fakeDeps{server: server}
	f.home = t.TempDir()
	f.stdout = &strings.Builder{}
	f.stderr = &strings.Builder{}
	f.lookPath = func(string) (string, error) { return "/usr/bin/x", nil }
	f.clock = time.Now()
	f.sleep = func(d time.Duration) { f.clock = f.clock.Add(d) }
	f.now = func() time.Time { return f.clock }
	f.client = server.Client()
	// Every endpoint resolves to this test's server: no test may reach a live
	// dsh-go, and a fake client alone was not enough when the request carried an
	// absolute loopback URL.
	f.urlFor = func(port int, path string) string { return server.URL + path }
	f.run = func(dir string, stdout, stderr io.Writer, name string, args ...string) error {
		line := strings.TrimSpace(name + " " + strings.Join(args, " "))
		f.mu.Lock()
		f.commands = append(f.commands, line)
		f.mu.Unlock()
		switch {
		case name == "local-agent" && len(args) >= 2 && args[0] == "service" && args[1] == "list":
			f.mu.Lock()
			output := ""
			if len(f.listOutputs) > 0 {
				output = f.listOutputs[0]
				if len(f.listOutputs) > 1 {
					f.listOutputs = f.listOutputs[1:]
				}
			}
			f.mu.Unlock()
			_, _ = io.WriteString(stdout, output)
			return nil
		case name == "go":
			if f.buildErr != nil {
				return f.buildErr
			}
			// The build's product: the caller stats it.
			target := ""
			for i, arg := range args {
				if arg == "--dir" && i+1 < len(args) {
					target = args[i+1]
				}
			}
			if target != "" {
				if err := os.MkdirAll(target, 0o755); err != nil {
					return err
				}
				return os.WriteFile(filepath.Join(target, "dsh-go"), []byte("#!/bin/sh\n"), 0o755)
			}
			return nil
		case name == "local-agent" && len(args) >= 2 && args[0] == "service" && args[1] == "restart":
			return f.restartErr
		case strings.HasSuffix(name, "dsh-go"):
			_, _ = io.WriteString(stdout, "dsh-go v0.0.0-test\n")
			return nil
		case name == "git":
			_, _ = io.WriteString(stdout, "v0.0.0-test\n")
			return nil
		}
		return nil
	}
	return f
}

// ansiEscape matches the color codes the step markers carry, so assertions read
// the words rather than the styling.
var ansiEscape = regexp.MustCompile("\033\\[[0-9;]*m")

// plain strips the color codes from one captured stream.
func plain(text string) string { return ansiEscape.ReplaceAllString(text, "") }

func (f *fakeDeps) stdoutText() string { return plain(f.stdout.(*strings.Builder).String()) }
func (f *fakeDeps) stderrText() string { return f.stderr.(*strings.Builder).String() }
func (f *fakeDeps) ran(substr string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, command := range f.commands {
		if strings.Contains(command, substr) {
			return true
		}
	}
	return false
}
func (f *fakeDeps) commandList() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.commands...)
}

// serviceList renders one service block the way local-agent does.
func serviceList(name, status, pid, command string) string {
	return fmt.Sprintf(`
  USER SERVICES

  Name:        %s
  ID:          svc-1
  Kind:        user
  Status:      %s
  PID:         %s
  Work Dir:    /tmp
  Command:     %s
  Desired:     yes
  Log Path:    .ai-critic/services/svc-1.log
  Port:        %s
`, name, status, pid, command, "8300")
}

// lifecycleServer answers both SSE endpoints with a canned sequence.
func lifecycleServer(t *testing.T, shutdownBody, startupBody string) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc(shutdownPath, func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, shutdownBody)
	})
	mux.HandleFunc(startupEventsPath, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, startupBody)
	})
	mux.HandleFunc(healthPath, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, "ok\n")
	})
	return httptest.NewServer(mux)
}

// TestParseServiceList covers the text the supervisor prints, which is the only
// shape available: two blocks, a command with spaces, and an annotated port.
func TestParseServiceList(t *testing.T) {
	body := `
  USER SERVICES

  Name:        agent-run web
  ID:          svc-1
  Status:      stopped
  PID:         unavailable
  Work Dir:    /Users/xhd2015
  Command:     agent-run web --port 8194
  Port:        8194  cloudflare_owned

  Name:        dsh-go
  ID:          svc-2
  Status:      running
  PID:         4411
  Command:     /Users/xhd2015/.local/bin/dsh-go serve --port 8300 --home /Users/xhd2015/.dsh-go
  Port:        8300
`
	services, err := listServices(strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	if len(services) != 2 {
		t.Fatalf("parsed %d services, want 2: %+v", len(services), services)
	}
	if services[0].Name != "agent-run web" || services[0].Port != "8194  cloudflare_owned" {
		t.Fatalf("first = %+v", services[0])
	}
	if services[1].PID != "4411" || !strings.Contains(services[1].Command, "--port 8300") {
		t.Fatalf("second = %+v", services[1])
	}
	if port, ok := parsePort(services[1].Port); !ok || port != 8300 {
		t.Fatalf("port = %d, %v", port, ok)
	}
}

// TestGracefulRestartShowsBothHalves is the contract this command exists for: the
// drain is printed, the service is restarted, and the boot that follows is printed.
func TestGracefulRestartShowsBothHalves(t *testing.T) {
	server := lifecycleServer(t,
		`event: shutdown
data: {"kind":"draining","running":2,"graceMs":180000}

event: shutdown
data: {"kind":"paused","id":"session-a","state":"paused"}

event: shutdown
data: {"kind":"finished","total":2,"paused":2,"aborted":0}

`,
		`event: startup
data: {"kind":"restore.record","total":2,"paused":2}

event: startup
data: {"kind":"restore.session","id":"session-a","action":"continue","state":"ok"}

event: startup
data: {"kind":"finished","restored":2,"failed":0}

`)
	defer server.Close()

	d := newFakeDeps(t, server)
	d.listOutputs = []string{
		serviceList("dsh-go", "running", "4411", "/usr/local/bin/dsh-go serve --port 8300 --home /old"),
		serviceList("dsh-go", "stopped", "unavailable", "/usr/local/bin/dsh-go serve --port 8300 --home /old"),
		serviceList("dsh-go", "running", "9123", "/usr/local/bin/dsh-go serve --port 8300 --home /old"),
	}
	if err := run([]string{"--service", "dsh-go", "--port", "8300", "--bin-dir", filepath.Join(d.home, "bin")}, &d.deps); err != nil {
		t.Fatalf("restart: %v\nstderr: %s", err, d.stderrText())
	}
	out := d.stdoutText()
	for _, want := range []string{
		"draining running=2",
		"paused id=session-a state=paused",
		"finished paused=2 aborted=0 total=2",
		"restore.record paused=2 total=2",
		"restore.session id=session-a action=continue state=ok",
		"restored=2 failed=0",
		"==> done",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("output is missing %q:\n%s", want, out)
		}
	}
	if !d.ran("local-agent service update dsh-go") {
		t.Fatalf("the command was not rewritten: %v", d.commandList())
	}
	if !d.ran("local-agent service restart dsh-go") {
		t.Fatalf("the service was not restarted: %v", d.commandList())
	}
	if !d.ran("local-agent service stop dsh-go") {
		t.Fatalf("the supervisor was not held stopped before the build: %v", d.commandList())
	}
	commands := d.commandList()
	stopIdx, installIdx := -1, -1
	for i, command := range commands {
		if command == "local-agent service stop dsh-go" {
			stopIdx = i
		}
		if strings.Contains(command, "script/install") {
			installIdx = i
		}
	}
	if stopIdx < 0 || installIdx < 0 || stopIdx > installIdx {
		t.Fatalf("supervisor stop (%d) must precede the build (%d): %v", stopIdx, installIdx, commands)
	}
	if !strings.Contains(out, "pid 9123, was 4411") {
		t.Fatalf("summary does not name both pids:\n%s", out)
	}
	// The drain is printed before the build, and the build before the restart.
	drainAt := strings.Index(out, "draining the running sessions")
	buildAt := strings.Index(out, "==> building from ")
	restartAt := strings.Index(out, "restarting the service dsh-go")
	if !(drainAt >= 0 && buildAt > drainAt && restartAt > buildAt) {
		t.Fatalf("steps are out of order:\n%s", out)
	}
}

// TestLegacyServerFallsBack: a dsh-go without the route still restarts, with one
// warning that says what was lost.
func TestLegacyServerFallsBack(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc(shutdownPath, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotImplemented)
	})
	mux.HandleFunc(healthPath, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, "ok\n")
	})
	server := httptest.NewServer(mux)
	defer server.Close()

	d := newFakeDeps(t, server)
	d.listOutputs = []string{
		serviceList("dsh-go", "running", "4411", "/usr/local/bin/dsh-go serve --port 8300 --home /old"),
		serviceList("dsh-go", "running", "9123", "/usr/local/bin/dsh-go serve --port 8300 --home /old"),
	}
	if err := run([]string{"--port", "8300", "--bin-dir", filepath.Join(d.home, "bin")}, &d.deps); err != nil {
		t.Fatalf("restart: %v", err)
	}
	if !strings.Contains(d.stderrText(), "restarting without a drain") {
		t.Fatalf("no fallback warning: %s", d.stderrText())
	}
	if !d.ran("local-agent service restart dsh-go") {
		t.Fatalf("the fallback did not restart: %v", d.commandList())
	}
	if d.ran("local-agent service stop dsh-go") {
		t.Fatalf("a legacy server was stopped before the build: %v", d.commandList())
	}
}

// TestUnchangedPidFails is the failure this command exists to catch: success
// reported while the old process still serves.
func TestUnchangedPidFails(t *testing.T) {
	server := lifecycleServer(t, "", "")
	defer server.Close()
	d := newFakeDeps(t, server)
	same := serviceList("dsh-go", "running", "4411", "/usr/local/bin/dsh-go serve --port 8300 --home /old")
	d.listOutputs = []string{same, same}
	err := run([]string{"--port", "8300", "--bin-dir", filepath.Join(d.home, "bin")}, &d.deps)
	if err == nil || !strings.Contains(err.Error(), "still runs pid 4411") {
		t.Fatalf("err = %v, want the unchanged-pid failure", err)
	}
}

// TestMissingServiceNamesTheOnesItHas keeps a typo from becoming a mysterious
// restart of something else.
func TestMissingServiceNamesTheOnesItHas(t *testing.T) {
	d := newFakeDeps(t, lifecycleServer(t, "", ""))
	d.listOutputs = []string{serviceList("other", "running", "1", "other serve")}
	err := run([]string{"--service", "dsh-go"}, &d.deps)
	if err == nil || !strings.Contains(err.Error(), "no service named") || !strings.Contains(err.Error(), "other") {
		t.Fatalf("err = %v", err)
	}
}

// TestCommandAlreadyCorrectSkipsUpdate: rewriting an identical definition would be
// a no-op the user never asked for.
func TestCommandAlreadyCorrectSkipsUpdate(t *testing.T) {
	server := lifecycleServer(t, "", "")
	defer server.Close()
	d := newFakeDeps(t, server)
	binDir := filepath.Join(d.home, "bin")
	home := filepath.Join(d.home, ".dsh-go")
	want := fmt.Sprintf("%s serve --port 8300 --home %s", filepath.Join(binDir, "dsh-go"), home)
	d.listOutputs = []string{
		serviceList("dsh-go", "running", "4411", want),
		serviceList("dsh-go", "running", "9123", want),
	}
	if err := run([]string{"--port", "8300", "--bin-dir", binDir, "--home", home}, &d.deps); err != nil {
		t.Fatalf("restart: %v", err)
	}
	if d.ran("service update") {
		t.Fatalf("an identical command was rewritten: %v", d.commandList())
	}
}

// TestBuildFailureStopsBeforeRestart keeps a broken build from taking the running
// service down with it.
func TestBuildFailureStopsBeforeRestart(t *testing.T) {
	server := lifecycleServer(t, "", "")
	defer server.Close()
	d := newFakeDeps(t, server)
	d.listOutputs = []string{
		serviceList("dsh-go", "running", "4411", "/usr/local/bin/dsh-go serve"),
		serviceList("dsh-go", "stopped", "unavailable", "/usr/local/bin/dsh-go serve"),
	}
	d.buildErr = errors.New("compile failed")
	err := run([]string{"--port", "8300", "--bin-dir", filepath.Join(d.home, "bin")}, &d.deps)
	if err == nil || !strings.Contains(err.Error(), "build failed") {
		t.Fatalf("err = %v", err)
	}
	if d.ran("service restart") {
		t.Fatalf("a failed build still restarted: %v", d.commandList())
	}
}

// TestDryRunChangesNothing is the one path safe to run on a machine with a live
// service.
func TestDryRunChangesNothing(t *testing.T) {
	d := newFakeDeps(t, lifecycleServer(t, "", ""))
	d.listOutputs = []string{serviceList("dsh-go", "running", "4411", "/usr/local/bin/dsh-go serve --port 8300")}
	if err := run([]string{"--dry-run", "--port", "8300"}, &d.deps); err != nil {
		t.Fatalf("dry run: %v", err)
	}
	out := d.stdoutText()
	if !strings.Contains(out, "would: local-agent service restart dsh-go") {
		t.Fatalf("dry run did not describe the restart:\n%s", out)
	}
	for _, command := range d.commandList() {
		if strings.Contains(command, "restart") || strings.Contains(command, "script/install") {
			t.Fatalf("dry run ran %q", command)
		}
	}
}
