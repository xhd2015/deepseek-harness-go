//go:build windows

package agent

// The foreground/background lifecycle, driven through the PRODUCTION entry points.
//
// These exist because the decision helpers alone could not catch the bug they were
// written for: `pwshRun` discarded its context, ignored `run_in_background`, and waited
// synchronously anyway, while `planPwshCall` cheerfully returned "background" for a call
// that then ran in the foreground. A test of the helper would have passed. So each case
// below calls `ExecuteOutcome` — the same function the model reaches — and observes what
// the executor actually did.
//
// MOCK: the spawned process is replaced through the package's command hook, so no real
// pwsh runs. That is correct for these cases: they assert on REGISTRATION, TIMEOUT and
// PROMOTION wiring, which are this package's decisions, not Win32's behavior.

import (
	"context"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent/winsandbox"
)

// fakePwshCommand replaces the spawned command for one test.
//
// The replacement is a shell that ignores its arguments and prints a marker, so a
// "did the command run" question has an answer that does not depend on pwsh being
// installed.
type fakePwshCommand struct {
	// ran records that the spawn was reached.
	ran bool
	// options is what the executor asked for.
	options winsandbox.SpawnOptions
	// delay is how long the fake command runs before exiting.
	delay time.Duration
	// output is what it prints.
	output string
	// exitCode is what it exits with.
	exitCode int
}

// stubPwsh replaces the confined spawn for one test.
//
// The replacement records what the executor asked for and returns a child that prints a
// marker after a delay, so a "did it actually run" question has an answer without pwsh
// being installed.
func stubPwsh(t *testing.T, fake *fakePwshCommand) {
	t.Helper()
	previous := pwshSpawn
	pwshSpawn = func(options winsandbox.SpawnOptions) (*winsandbox.Child, error) {
		fake.ran = true
		fake.options = options
		// A REAL local process, not a confined one: the wiring under test is this package's
		// background/timeout/promotion decisions, and a Child whose Wait blocks is what
		// makes a deadline observable. The confinement itself is covered by the native
		// suite, which must not be confused with this.
		command := exec.Command("cmd.exe", "/c",
			"ping -n "+strconv.Itoa(int(fake.delay.Seconds())+2)+" 127.0.0.1 >nul & exit 0")
		command.Stdout = options.Stdout
		command.Stderr = options.Stderr
		if err := command.Start(); err != nil {
			return nil, err
		}
		return &winsandbox.Child{Process: command.Process}, nil
	}
	t.Cleanup(func() { pwshSpawn = previous })
}

// TestPwshBackgroundReturnsAJobIdWithoutWaiting pins the background contract: the call
// returns immediately with a job id, and the model does not receive the command's output.
func TestPwshBackgroundReturnsAJobIdWithoutWaiting(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	executor.SetPolicy("workspace-write", "workspace-write")
	executor.SetApproval("never")
	stubPwsh(t, &fakePwshCommand{delay: 5, output: "BACKGROUND-OUTPUT"})

	start := time.Now()
	outcome := executor.ExecuteOutcome(t.Context(), ToolInvocation{
		SessionID: "bg-run", Cwd: root, Name: "pwsh",
		Arguments: encodeArgs(t, map[string]any{
			"description": "start a slow command", "command": "Start-Sleep 5", "run_in_background": true,
		}),
	})
	elapsed := time.Since(start)
	if outcome.IsError {
		t.Fatalf("a background start failed: %s", outcome.Text)
	}
	if !strings.Contains(outcome.Text, "background job") {
		t.Fatalf("the background start did not report a job id: %s", outcome.Text)
	}
	// The whole point of background is that the caller does not wait.
	if elapsed > 3*time.Second {
		t.Fatalf("a background start waited %s for the command", elapsed)
	}
}

// TestPwshForegroundTimesOutAndPromotes pins the deadline path on the real entry point: a
// command that outlives its timeout is promoted to a job, and the model is told which one.
func TestPwshForegroundTimesOutAndPromotes(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	executor.SetPolicy("workspace-write", "workspace-write")
	executor.SetApproval("never")
	fake := &fakePwshCommand{delay: 10, output: "TOO-SLOW"}
	stubPwsh(t, fake)

	start := time.Now()
	outcome := executor.ExecuteOutcome(t.Context(), ToolInvocation{
		SessionID: "fg-timeout", Cwd: root, Name: "pwsh",
		Arguments: encodeArgs(t, map[string]any{
			"description": "a command that outlasts its budget", "command": "Start-Sleep 10",
			"timeoutMs": 500,
		}),
	})
	elapsed := time.Since(start)
	if outcome.IsError {
		t.Fatalf("a promoted call was reported as an error: %s", outcome.Text)
	}
	if !strings.Contains(outcome.Text, "promoted") {
		t.Fatalf("the timeout did not report a promotion: %s", outcome.Text)
	}
	// The caller must not have waited for the whole command.
	if elapsed > 8*time.Second {
		t.Fatalf("the call waited %s despite a 500ms budget", elapsed)
	}
}

// TestPwshAbortedContextCreatesNoProcess pins the fail-closed precheck: an aborted
// background call registers nothing and spawns nothing.
func TestPwshAbortedContextCreatesNoProcess(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	executor.SetPolicy("workspace-write", "workspace-write")
	fake := &fakePwshCommand{output: "SHOULD-NOT-RUN"}
	stubPwsh(t, fake)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	outcome := executor.ExecuteOutcome(ctx, ToolInvocation{
		SessionID: "aborted", Cwd: root, Name: "pwsh",
		Arguments: encodeArgs(t, map[string]any{
			"description": "must not start", "command": "Get-Date", "run_in_background": true,
		}),
	})
	if !outcome.IsError {
		t.Fatalf("an aborted call succeeded: %s", outcome.Text)
	}
	if fake.ran {
		t.Fatalf("an aborted call still spawned a process")
	}
}

// TestPwshBoundedOutputKeepsTheTail pins continuous bounding: a stream longer than the
// limit keeps its tail and reports truncation with a spill path.
func TestPwshBoundedOutputKeepsTheTail(t *testing.T) {
	dir := t.TempDir()
	sink := newStreamSink(dir, "stdout.txt", 16)
	defer sink.Close()

	// Write more than the limit in pieces, the way a draining pipe would.
	for _, chunk := range []string{"aaaaaaaaaa", "bbbbbbbbbb", "cccccccccc", "TAIL"} {
		if _, err := sink.Write([]byte(chunk)); err != nil {
			t.Fatalf("write: %v", err)
		}
	}
	text := sink.text()
	if len(text) != 16 {
		t.Fatalf("the retained tail is %d bytes, want the 16-byte limit", len(text))
	}
	// The newest bytes survive: that is what "truncated to its tail" promises.
	if !strings.HasSuffix(text, "TAIL") {
		t.Fatalf("the tail does not end with the newest bytes: %q", text)
	}
	if !sink.isTruncated() {
		t.Fatalf("truncation was not reported")
	}
	// The spill file holds everything, which is what makes the notice actionable.
	spill := sink.path()
	if spill == "" {
		t.Fatalf("no spill path was recorded")
	}
	full, err := os.ReadFile(spill)
	if err != nil {
		t.Fatalf("read spill: %v", err)
	}
	if len(full) != 34 {
		t.Fatalf("the spill holds %d bytes, want all 34", len(full))
	}
}

// TestPwshReleasePrivateTempDirsRemovesThem pins the sharing that keeps a session's
// scratch directory from outliving it.
func TestPwshReleasePrivateTempDirsRemovesThem(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	dir, err := executor.privateTempDir(ToolInvocation{SessionID: "temp-release"}, root)
	if err != nil {
		t.Fatalf("privateTempDir: %v", err)
	}
	if _, err := os.Stat(dir); err != nil {
		t.Fatalf("the private temp directory was not created: %v", err)
	}
	executor.releasePwshState()
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatalf("the private temp directory survived release (stat err %v)", err)
	}
}
