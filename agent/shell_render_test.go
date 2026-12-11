package agent

import (
	"strings"
	"testing"
)

// cleanRun is the baseline every case modifies: a clean exit with one stream.
func cleanRun(stdout string) shellResult {
	return shellResult{ExitCode: 0, ExitCodeKnown: true, TimeoutMs: 120000, Stdout: stdout, Stderr: ""}
}

// TestRenderCleanExitAddsNoMarker pins the quiet case: a zero exit produces the
// body alone, so the model reads output rather than a status block.
func TestRenderCleanExitAddsNoMarker(t *testing.T) {
	got := renderShellResult(cleanRun("hello\n"))
	if got != "hello\n" {
		t.Fatalf("render = %q, want the body alone", got)
	}
}

// TestRenderNoOutput pins the placeholder an empty run shows.
func TestRenderNoOutput(t *testing.T) {
	if got := renderShellResult(cleanRun("")); got != "(no output)" {
		t.Fatalf("render = %q, want \"(no output)\"", got)
	}
}

// TestRenderStderrSection pins the marked stderr section and its single
// separating newline, including the case where stdout does not end in one.
func TestRenderStderrSection(t *testing.T) {
	result := cleanRun("out")
	result.Stderr = "err"
	got := renderShellResult(result)
	want := "out\n[stderr]\nerr"
	if got != want {
		t.Fatalf("render = %q, want %q", got, want)
	}
	// stdout already ending in a newline must not get a second one.
	result.Stdout = "out\n"
	got = renderShellResult(result)
	want = "out\n[stderr]\nerr"
	if got != want {
		t.Fatalf("render with a trailing newline = %q, want %q", got, want)
	}
}

// TestRenderTruncationNoticeNamesTheSpillPath pins the notice, including the
// unavailable spelling when no spill file was written.
func TestRenderTruncationNoticeNamesTheSpillPath(t *testing.T) {
	result := cleanRun("tail")
	result.StdoutTruncated = true
	result.StdoutSpill = "/tmp/spill/1-stdout.txt"
	got := renderShellResult(result)
	if !strings.Contains(got, "[output truncated; full output: /tmp/spill/1-stdout.txt]") {
		t.Fatalf("render = %q, want the notice naming the spill file", got)
	}
	result.StdoutSpill = ""
	got = renderShellResult(result)
	if !strings.Contains(got, "[output truncated; full output: (unavailable)]") {
		t.Fatalf("render = %q, want the unavailable spelling", got)
	}
}

// TestRenderExitMarkerIsLast pins the marker order for a non-zero exit: the
// exit marker comes last so a consumer can anchor on it.
func TestRenderExitMarkerIsLast(t *testing.T) {
	result := cleanRun("")
	result.ExitCode = 3
	result.ExitCodeKnown = true
	got := renderShellResult(result)
	want := "(no output)\n[exit code: 3]"
	if got != want {
		t.Fatalf("render = %q, want %q", got, want)
	}
}

// TestRenderTimedOutBeforeExit pins that a timed-out command still reports the
// interruption even when it traps the kill and exits 0, and that the timeout
// marker precedes the exit marker.
func TestRenderTimedOutBeforeExit(t *testing.T) {
	result := cleanRun("partial")
	result.TimedOut = true
	result.TimeoutMs = 120000
	got := renderShellResult(result)
	if !strings.Contains(got, "[timed out after 120000ms]") {
		t.Fatalf("render = %q, want the timeout marker", got)
	}
	// Trapped kill: exit 0 after a timeout still reports the timeout, and a zero
	// exit adds no exit marker of its own.
	if strings.Contains(got, "[exit code:") {
		t.Fatalf("a zero exit produced an exit marker: %q", got)
	}
	result.ExitCode = 1
	got = renderShellResult(result)
	timedOut := strings.Index(got, "[timed out after 120000ms]")
	exitMarker := strings.Index(got, "[exit code: 1]")
	if timedOut < 0 || exitMarker < 0 || timedOut > exitMarker {
		t.Fatalf("the timeout marker must precede the exit marker: %q", got)
	}
}

// TestRenderStoppedReason pins the outside-kill marker, which tells the model
// not to retry.
func TestRenderStoppedReason(t *testing.T) {
	result := cleanRun("")
	result.Stopped = "the user stopped the job"
	got := renderShellResult(result)
	if !strings.Contains(got, "[stopped: the user stopped the job]") {
		t.Fatalf("render = %q, want the stopped marker", got)
	}
}

// TestRenderDenialWithHint pins the denial marker followed by the same-turn
// escalation hint, and that the hint appears only when the composition
// advertises escalation.
func TestRenderDenialWithHint(t *testing.T) {
	result := cleanRun("")
	result.ExitCode = 1
	result.Sandbox = &shellSandboxInfo{Mode: "workspace-write", Denied: true}
	result.EscalateHint = true
	got := renderShellResult(result)
	denial := sandboxDenialMarker("workspace-write")
	hint := escalationHintMarker("command")
	if !strings.Contains(got, denial) || !strings.Contains(got, hint) {
		t.Fatalf("render = %q, want the denial and the hint", got)
	}
	if strings.Index(got, denial) > strings.Index(got, hint) {
		t.Fatalf("the hint must follow the denial: %q", got)
	}
	// Without escalation advertised, the denial stands alone.
	result.EscalateHint = false
	got = renderShellResult(result)
	if strings.Contains(got, hint) {
		t.Fatalf("the hint appeared with no escalation surface: %q", got)
	}
}

// TestRenderRunnerFailureOutranksDenial pins the fail-closed wording: a broken
// runner means the command did not run, which is not the same fact as a denial
// and must not be reported as one.
func TestRenderRunnerFailureOutranksDenial(t *testing.T) {
	result := cleanRun("")
	result.ExitCode = 127
	result.Sandbox = &shellSandboxInfo{Mode: "workspace-write", Denied: true, RunnerFailed: true}
	got := renderShellResult(result)
	if strings.Contains(got, sandboxDenialMarker("workspace-write")) {
		t.Fatalf("a runner failure was reported as a denial: %q", got)
	}
	if !strings.Contains(got, "[sandbox: the sandbox runner itself failed under workspace-write mode") {
		t.Fatalf("render = %q, want the runner-failure marker", got)
	}
	if !strings.Contains(got, "the command did not run") {
		t.Fatalf("the runner-failure marker does not say the command did not run: %q", got)
	}
}

// TestRenderIgnoredEscalation pins the marker for an ask that could not widen
// the call, which is informational rather than a refusal.
func TestRenderIgnoredEscalation(t *testing.T) {
	result := cleanRun("ok\n")
	result.Sandbox = &shellSandboxInfo{Mode: "danger-full-access"}
	result.IgnoredRequest = "workspace-write"
	got := renderShellResult(result)
	want := "[sandbox: escalation to \"workspace-write\" ignored — this call ran at \"danger-full-access\" mode]"
	if !strings.Contains(got, want) {
		t.Fatalf("render = %q, want %q", got, want)
	}
}

// TestRenderPromoted pins the still-running marker and that the output so far
// is separated from it by exactly one newline.
func TestRenderPromoted(t *testing.T) {
	got := renderShellPromoted("working\n", "pwsh-abc123", 120000)
	want := "working\n[still running after 120000ms; moved to background job pwsh-abc123]"
	if got != want {
		t.Fatalf("render = %q, want %q", got, want)
	}
	// No output so far: the marker stands alone with no leading blank line.
	got = renderShellPromoted("", "pwsh-abc123", 500)
	want = "[still running after 500ms; moved to background job pwsh-abc123]"
	if got != want {
		t.Fatalf("render = %q, want %q", got, want)
	}
}

// A run that never started must say WHY.
//
// The Windows path reported "[stopped: cancelled]" and nothing else: the error that explained the
// cancellation was carried in the execution and dropped at render time. A model reading it retried
// the identical command, because "cancelled" is not something it can act on. Both facts are on the
// line now, and this pins the rendering half of that.
func TestRenderStoppedRunCarriesItsReason(t *testing.T) {
	result := shellResult{
		ExitCodeKnown: false,
		Stopped:       "cancelled",
		TimeoutMs:     120000,
		// What the executor now passes through.
		CaptureError: "context: context canceled",
	}
	text := renderShellResult(result)
	for _, want := range []string{"[stopped: cancelled]", "context: context canceled"} {
		if !strings.Contains(text, want) {
			t.Fatalf("rendered %q, want it to contain %q", text, want)
		}
	}
}

// A run with no reason still renders exactly as before: the marker alone, and no empty bracket.
func TestRenderStoppedRunWithoutReasonKeepsTheMarkerAlone(t *testing.T) {
	text := renderShellResult(shellResult{ExitCodeKnown: false, Stopped: "cancelled", TimeoutMs: 120000})
	if !strings.Contains(text, "[stopped: cancelled]") {
		t.Fatalf("rendered %q, want the stopped marker", text)
	}
	if strings.Contains(text, "degraded: ]") || strings.Contains(text, "degraded: ;") {
		t.Fatalf("rendered %q, want no empty capture-error bracket", text)
	}
}

func TestJoinNonEmptyKeepsOrderAndDropsBlanks(t *testing.T) {
	if got := joinNonEmpty("a", "", "  ", "b"); got != "a; b" {
		t.Fatalf("joinNonEmpty = %q, want %q", got, "a; b")
	}
	if got := joinNonEmpty("", ""); got != "" {
		t.Fatalf("joinNonEmpty of blanks = %q, want empty", got)
	}
}
