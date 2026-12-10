package agent

// Model-facing result rendering for a shell command, mirroring
// dsh-tool-pwsh/render.ts (which mirrors dsh-tool-bash's for the shared parts).
//
// The order is a contract, because a reader (and a model) learns to scan it:
// stdout tail, then one marked [stderr] section, then the sandbox markers, then
// the timeout/stop/signal/exit markers, with the exit marker last so a consumer
// can anchor on it. Only non-zero exits produce an exit marker: a clean exit
// adds nothing.

import (
	"fmt"
	"strings"
)

// shellResult is what the renderer needs from one settled run.
type shellResult struct {
	ExitCode int
	// ExitCodeKnown is false when the process was killed by a signal, in which
	// case Signal carries its name and no exit marker is produced.
	ExitCodeKnown bool
	Signal        string
	TimedOut      bool
	TimeoutMs     int
	// Stopped is the reason a kill from outside the call ended the command.
	Stopped string
	Stdout  string
	Stderr  string
	// StdoutTruncated and StderrTruncated add the truncation notice, naming the
	// spill file when one was written.
	StdoutTruncated bool
	StderrTruncated bool
	StdoutSpill     string
	StderrSpill     string
	// CaptureError names a degraded capture: the tail is real output, the spill is
	// incomplete. It is reported rather than fatal, because a run whose output could not
	// be fully saved still ran.
	CaptureError string
	// Sandbox facts, when the run was confined.
	Sandbox        *shellSandboxInfo
	EscalateHint   bool
	IgnoredRequest string
}

// shellSandboxInfo is the settled confinement verdict.
type shellSandboxInfo struct {
	Mode   string
	Denied bool
	// RunnerFailed means the confinement runner itself failed, so the command
	// never ran. It outranks Denied: a denial is the sandbox working, this is it
	// being broken.
	RunnerFailed bool
}

// streamText appends the truncation notice to one stream.
func streamText(text string, truncated bool, spill string) string {
	if !truncated {
		return text
	}
	if strings.TrimSpace(spill) == "" {
		spill = "(unavailable)"
	}
	return text + "\n[output truncated; full output: " + spill + "]"
}

// renderShellResult shapes one settled run into the text the model sees.
func renderShellResult(result shellResult) string {
	out := streamText(result.Stdout, result.StdoutTruncated, result.StdoutSpill)
	errText := streamText(result.Stderr, result.StderrTruncated, result.StderrSpill)

	body := out
	if errText != "" {
		// A single newline between the sections; stdout usually ends with one.
		if body != "" && !strings.HasSuffix(body, "\n") {
			body += "\n"
		}
		body += "[stderr]\n" + errText
	}
	if body == "" {
		body = "(no output)"
	}
	// A degraded capture is stated, never silent: a model reading a truncated tail without
	// being told the spill failed would assume it had seen everything saved.
	if strings.TrimSpace(result.CaptureError) != "" {
		body += "\n[output capture degraded: " + result.CaptureError + "]"
	}

	markers := make([]string, 0, 4)
	if result.Sandbox != nil {
		if result.Sandbox.RunnerFailed {
			markers = append(markers, fmt.Sprintf(
				"[sandbox: the sandbox runner itself failed under %s mode — the command did not run; "+
					"this is a sandbox problem, not a command failure]", result.Sandbox.Mode))
		} else if result.Sandbox.Denied {
			markers = append(markers, sandboxDenialMarker(result.Sandbox.Mode))
			if result.EscalateHint {
				markers = append(markers, escalationHintMarker("command"))
			}
		}
	}
	// A declared property is not a request: the ask is ignored when the call
	// already runs at that mode or wider, and saying so is the only way a model
	// that fills every property learns the field changed nothing.
	if result.IgnoredRequest != "" && result.Sandbox != nil {
		markers = append(markers, escalationIgnoredMarker(result.IgnoredRequest, result.Sandbox.Mode))
	}
	// A command may trap the termination and exit 0 after a timeout; the timeout
	// marker still reports the interruption.
	if result.TimedOut {
		markers = append(markers, fmt.Sprintf("[timed out after %dms]", result.TimeoutMs))
	}
	// A kill from outside the call is not a command failure: the reason tells
	// the model not to retry.
	if result.Stopped != "" {
		markers = append(markers, "[stopped: "+result.Stopped+"]")
	}
	if result.Signal != "" {
		markers = append(markers, "[killed by signal: "+result.Signal+"]")
	} else if result.ExitCodeKnown && result.ExitCode != 0 {
		markers = append(markers, fmt.Sprintf("[exit code: %d]", result.ExitCode))
	}
	if len(markers) == 0 {
		return body
	}
	if !strings.HasSuffix(body, "\n") {
		body += "\n"
	}
	return body + strings.Join(markers, "\n")
}

// renderShellPromoted shapes a foreground call that stopped waiting: the output
// so far (one consuming read taken at that point, so job_output continues right
// after it), then the still-running marker.
func renderShellPromoted(output string, jobID string, timeoutMs int) string {
	body := ""
	if output != "" {
		body = output
		if !strings.HasSuffix(body, "\n") {
			body += "\n"
		}
	}
	return body + fmt.Sprintf("[still running after %dms; moved to background job %s]", timeoutMs, jobID)
}

// joinNonEmpty joins the parts that carry text, in order, with "; ".
//
// It exists so a rendered result can carry two independent reasons — what the executor reported and
// why its context ended — without an empty bracket when only one of them is set.
func joinNonEmpty(parts ...string) string {
	kept := make([]string, 0, len(parts))
	for _, part := range parts {
		if strings.TrimSpace(part) != "" {
			kept = append(kept, part)
		}
	}
	return strings.Join(kept, "; ")
}
