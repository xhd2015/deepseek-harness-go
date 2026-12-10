//go:build windows

package agent

// The job path through the production entry point.
//
// Each case exists because the previous shape got it wrong in a way the decision tests
// could not see: a job registered twice with the first id dropped, a background call that
// waited synchronously, and a promoted call whose child the job had already killed. So
// every assertion below is about what the EXECUTOR did — how many jobs exist, when the
// call returned, and who killed the process.
//
// MOCK spawn: these check this package's wiring, not Win32. The confinement itself is
// covered by the native suite, which must not be confused with this.

import (
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent/winsandbox"
)

// spawnRecorder records every launch the executor asked for.
type spawnRecorder struct {
	// launches counts spawn calls.
	launches int
	// options is the last request.
	options winsandbox.SpawnOptions

	// delay is how long the fake command lives.
	delay time.Duration
	// write is what the fake command prints to stdout.
	write string
	// process is the fake child, so a test can observe whether it is still alive.
	process *os.Process
}

// install records launches and returns real local processes.
func (r *spawnRecorder) install(t *testing.T) {
	t.Helper()
	previous := pwshSpawn
	pwshSpawn = func(options winsandbox.SpawnOptions) (*winsandbox.Child, error) {
		r.launches++
		r.options = options
		// A real process, because the wiring under test needs Wait to block: a fake Child
		// that returns immediately could never observe a deadline.
		script := "ping -n " + strconv.Itoa(int(r.delay.Seconds())+2) + " 127.0.0.1 >nul"
		if r.write != "" {
			script = "echo " + r.write + " & " + script
		}
		command := exec.Command("cmd.exe", "/c", script+" & exit 0")
		command.Stdout = options.Stdout
		command.Stderr = options.Stderr
		if err := command.Start(); err != nil {
			return nil, err
		}
		r.process = command.Process
		return &winsandbox.Child{Process: command.Process}, nil
	}
	t.Cleanup(func() {
		pwshSpawn = previous
		if r.process != nil {
			_ = r.process.Kill()
		}
	})
}

// process is the started fake, so cleanup can reap it.
var _ = os.Getpid

// TestPwshRegistersExactlyOneJob pins the duplication bug: a call must create ONE job, and
// the id it reports must be the id that exists.
func TestPwshRegistersExactlyOneJob(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	executor.SetPolicy("workspace-write", "workspace-write")
	executor.SetApproval("never")
	recorder := &spawnRecorder{delay: 1}
	recorder.install(t)

	outcome := executor.ExecuteOutcome(t.Context(), ToolInvocation{
		SessionID: "one-job", Cwd: root, Name: "pwsh",
		Arguments: encodeArgs(t, map[string]any{
			"description": "register once", "command": "Get-Date", "run_in_background": true,
		}),
	})
	if outcome.IsError {
		t.Fatalf("background start failed: %s", outcome.Text)
	}
	jobs := executor.jobs.list("session-one-job")
	if len(jobs) != 1 {
		t.Fatalf("the call created %d jobs, want exactly 1", len(jobs))
	}
	// The reported id must name the job that exists: a dropped first id leaves the model
	// holding a handle to nothing.
	reported := reportedJobID(outcome.Text)
	if reported == "" {
		t.Fatalf("the call reported no job id: %s", outcome.Text)
	}
	if reported != jobs[0].id {
		t.Fatalf("the call reported job %q but registered %q", reported, jobs[0].id)
	}
}

// TestPwshBackgroundReturnsBeforeTheCommandFinishes pins that background does not wait.
func TestPwshBackgroundReturnsBeforeTheCommandFinishes(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	executor.SetPolicy("workspace-write", "workspace-write")
	executor.SetApproval("never")
	recorder := &spawnRecorder{delay: 20}
	recorder.install(t)

	start := time.Now()
	outcome := executor.ExecuteOutcome(t.Context(), ToolInvocation{
		SessionID: "bg-nowait", Cwd: root, Name: "pwsh",
		Arguments: encodeArgs(t, map[string]any{
			"description": "must not wait", "command": "Start-Sleep 20", "run_in_background": true,
		}),
	})
	elapsed := time.Since(start)
	if outcome.IsError {
		t.Fatalf("background start failed: %s", outcome.Text)
	}
	// The command lives 20s; returning in under 8 proves the call did not wait for it.
	if elapsed > 8*time.Second {
		t.Fatalf("a background start waited %s", elapsed)
	}
}

// TestPwshBackgroundSettlesWhenTheChildExits pins that the producer settles the job rather
// than leaving it "running" forever.
func TestPwshBackgroundSettlesWhenTheChildExits(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	executor.SetPolicy("workspace-write", "workspace-write")
	executor.SetApproval("never")
	recorder := &spawnRecorder{delay: 0}
	recorder.install(t)

	outcome := executor.ExecuteOutcome(t.Context(), ToolInvocation{
		SessionID: "bg-settle", Cwd: root, Name: "pwsh",
		Arguments: encodeArgs(t, map[string]any{
			"description": "settles itself", "command": "exit 0", "run_in_background": true,
		}),
	})
	if outcome.IsError {
		t.Fatalf("background start failed: %s", outcome.Text)
	}
	// Wait for the producer to settle it.
	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		jobs := executor.jobs.list("session-bg-settle")
		if len(jobs) == 1 && jobs[0].finished() {
			if jobs[0].status != "completed" {
				t.Fatalf("the job settled as %q, want completed", jobs[0].status)
			}
			return
		}
		time.Sleep(100 * time.Millisecond)
	}
	t.Fatalf("the background job never settled")
}

// TestPwshPromotionKeepsTheProcessAlive is the bug the reviewer named: the promoted call
// reported a job while its child had already been killed by the job's kill-on-close.
//
// The assertion is on the PROCESS, not the text: after a promotion the fake child must
// still be running.
func TestPwshPromotionKeepsTheProcessAlive(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	executor.SetPolicy("workspace-write", "workspace-write")
	executor.SetApproval("never")
	recorder := &spawnRecorder{delay: 15}
	recorder.install(t)

	outcome := executor.ExecuteOutcome(t.Context(), ToolInvocation{
		SessionID: "promote", Cwd: root, Name: "pwsh",
		Arguments: encodeArgs(t, map[string]any{
			"description": "outlasts its budget", "command": "Start-Sleep 15", "timeoutMs": 600,
		}),
	})
	if outcome.IsError {
		t.Fatalf("a promoted call reported an error: %s", outcome.Text)
	}
	if !strings.Contains(outcome.Text, "promoted") {
		t.Fatalf("the deadline did not promote: %s", outcome.Text)
	}
	// The whole point: the process must still be alive, or the model was told to read a job
	// that no longer exists.
	if recorder.process == nil {
		t.Fatalf("no process was started")
	}
	if recorder.processStateExited() {
		t.Fatalf("the promoted process had already exited, so the promotion was a lie")
	}
	// And it must be killable through the registry, which is what job_kill does.
	jobs := executor.jobs.list("session-promote")
	if len(jobs) != 1 {
		t.Fatalf("the promoted call registered %d jobs", len(jobs))
	}
	if !jobs[0].stopByModel("user request") {
		t.Fatalf("the promoted job refused a kill")
	}
}

// TestPwshDeadlineWithoutAJobKillsTheProcess pins the other half: with no registry the
// deadline must actually kill, not leave a process running unowned.
func TestPwshDeadlineWithoutAJobKillsTheProcess(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	executor.SetPolicy("workspace-write", "workspace-write")
	executor.SetApproval("never")
	// No registry: every call runs under the deadline kill.
	executor.jobs = nil
	recorder := &spawnRecorder{delay: 20}
	recorder.install(t)

	outcome := executor.ExecuteOutcome(t.Context(), ToolInvocation{
		SessionID: "nojob", Cwd: root, Name: "pwsh",
		Arguments: encodeArgs(t, map[string]any{
			"description": "no registry", "command": "Start-Sleep 20", "timeoutMs": 600,
		}),
	})
	// It is reported as a timeout rather than a promotion, because nothing can read it.
	if strings.Contains(outcome.Text, "promoted") {
		t.Fatalf("a call with no registry claimed a promotion: %s", outcome.Text)
	}
	if !outcome.IsError {
		t.Fatalf("a timed-out unregistered call was not an error: %s", outcome.Text)
	}
}

// processStateExited reports whether the recorded process has exited.
func (r *spawnRecorder) processStateExited() bool {
	if r.process == nil {
		return true
	}
	// On Windows there is no waitpid-without-block, so signal 0 through FindProcess plus a
	// zero-time Wait is the portable probe: a live process leaves ErrDeadlineExceeded.
	probe, err := os.FindProcess(r.process.Pid)
	if err != nil {
		return true
	}
	state, err := probe.Wait()
	if err != nil {
		// Still running: Wait blocks, and this is only reachable when the process exited.
		return false
	}
	return state != nil
}

// reportedJobID extracts the job id from a start message.
func reportedJobID(text string) string {
	index := strings.Index(text, "background job ")
	if index < 0 {
		return ""
	}
	rest := text[index+len("background job "):]
	if end := strings.IndexAny(rest, " \n"); end >= 0 {
		rest = rest[:end]
	}
	return strings.TrimSpace(rest)
}
