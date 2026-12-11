//go:build windows

package agent

// The Windows entry points: where a tool call becomes one controller, and where its outcome
// becomes the text the model reads.
//
// Every path — foreground, background, promoted, and the ignored-escalation variant — goes
// through `pwshController`. The previous shape had the ignored path build its own run with
// `context.Background()`, which meant a call the model had explicitly de-escalated could
// outlive every deadline the session set.

import (
	"context"
	"fmt"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent/winsandbox"
)

// pwshSpawn is the spawn the confined path uses.
//
// It is a package variable so a test can observe the launch the executor asked for without
// starting a process: the wiring under test is this package's decisions, not Win32's behavior.
var pwshSpawn = winsandbox.Spawn

// pwshRun executes a command through the confined path, honouring the lifecycle.
func (e *ToolExecutor) pwshRun(ctx context.Context, inv ToolInvocation, command, description, workdir string, timeoutMs int, args map[string]any, effectiveMode string) ToolOutcome {
	_ = description
	plan, err := e.planPwshExecution(ctx, inv, command, boolArg(args, "run_in_background"))
	if err != nil {
		return ToolOutcome{Text: err.Error(), IsError: true}
	}
	controller := newPwshController(e, inv, plan.Job, effectiveMode, command)
	controller.workdir = workdir
	if plan.Kind == "background" {
		return e.pwshBackground(controller, workdir)
	}
	return e.pwshForeground(ctx, controller, inv, timeoutMs)
}

// pwshBackground starts a detached command and returns its job id at once.
//
// It does not wait: the producer goroutine keeps draining, feeds the job's ring buffer, and
// settles the job when the child exits.
func (e *ToolExecutor) pwshBackground(controller *pwshController, workdir string) ToolOutcome {
	if controller.job == nil {
		return ToolOutcome{Text: "background jobs unavailable", IsError: true}
	}
	if err := controller.runBackground(workdir); err != nil {
		controller.job.settle("failed", err.Error(), false)
		return ToolOutcome{Text: err.Error(), IsError: true}
	}
	return ToolOutcome{Text: fmt.Sprintf("started background job %s", controller.job.id)}
}

// pwshForeground runs a command and waits for it, or promotes it at the deadline.
func (e *ToolExecutor) pwshForeground(ctx context.Context, controller *pwshController, inv ToolInvocation, timeoutMs int) ToolOutcome {
	deadline := time.Duration(timeoutMs) * time.Millisecond
	runCtx, cancel := context.WithTimeout(ctx, deadline)
	defer cancel()

	execution, err := controller.runForeground(runCtx, timeoutMs)
	// A foreground call that SETTLED while the caller was waiting leaves no record: the model never
	// saw the id, so keeping it would accumulate one entry per command and let a later job_output
	// read output nobody was told about. A promotion keeps its record, because that id IS delivered.
	if execution.outcome != outcomePromoted && controller.job != nil {
		_ = e.jobs.remove(controller.job.id, jobOwnerForSession(inv.SessionID))
	}
	// A promoted run leaves the child under its job, so the settle goroutine records the
	// outcome later. Every other outcome is already settled.
	if execution.outcome != outcomePromoted && controller.job != nil && !controller.job.finished() {
		status := "completed"
		detail := fmt.Sprintf("exit code: %d", execution.exitCode)
		if err != nil || execution.runnerFailed {
			status = "failed"
			if err != nil {
				detail = err.Error()
			}
		} else if execution.outcome == outcomeKilled {
			status = "killed"
		}
		controller.job.settle(status, detail, true)
	}

	switch execution.outcome {
	case outcomePromoted:
		if controller.job == nil {
			// Unreachable by construction — promotion requires a registered job — but the
			// message must not claim a job id that does not exist.
			return ToolOutcome{Text: renderShellResult(shellResult{
				Stdout: execution.stdout, Stderr: execution.stderr,
				TimedOut: true, TimeoutMs: timeoutMs,
				Sandbox: &shellSandboxInfo{Mode: execution.verdict.Mode},
			}), IsError: false}
		}
		return ToolOutcome{Text: renderShellPromoted(execution.stdout, controller.job.id, timeoutMs), IsError: false}
	case outcomeNoProcess:
		// Nothing ran. The text says so, and the marker distinguishes a cancellation from a
		// command failure so a model does not retry something that never started.
		result := shellResult{
			ExitCodeKnown: false,
			TimedOut:      execution.timedOut,
			TimeoutMs:     timeoutMs,
			Stopped:       stopReason(execution.timedOut),
			// WHY nothing ran is the whole of what a reader can act on. Without it the tool reports
			// "[stopped: cancelled]" and nothing else, which reads as "the harness gave up" and left
			// the model retrying an identical command that could not have worked.
			//
			// The context error is included because it separates the two cases that look identical
			// here: a deadline the command earned, and a caller that gave up on it. They have
			// different fixes, and "cancelled" alone names neither.
			CaptureError: joinNonEmpty(captureErrorMessage(execution.captureErr), ctxErrorReason(ctx)),
			Sandbox:      &shellSandboxInfo{Mode: execution.verdict.Mode, RunnerFailed: execution.runnerFailed},
		}
		return ToolOutcome{Text: renderShellResult(result), IsError: true}
	}

	result := shellResult{
		ExitCode:        execution.exitCode,
		ExitCodeKnown:   execution.processPublished,
		Stdout:          execution.stdout,
		Stderr:          execution.stderr,
		StdoutTruncated: execution.stdoutTruncated,
		StderrTruncated: execution.stderrTruncated,
		StdoutSpill:     execution.stdoutSpill,
		StderrSpill:     execution.stderrSpill,
		TimeoutMs:       timeoutMs,
		CaptureError:    captureErrorMessage(execution.captureErr),
	}
	if execution.outcome == outcomeKilled {
		result.Stopped = stopReason(execution.timedOut)
	}
	if execution.runnerFailed {
		result.Sandbox = &shellSandboxInfo{Mode: execution.verdict.Mode, RunnerFailed: true}
		return ToolOutcome{Text: renderShellResult(result), IsError: true}
	}
	result.Sandbox = &shellSandboxInfo{Mode: execution.verdict.Mode, Denied: execution.verdict.Denied}
	result.EscalateHint = e.policyFor(inv).Approval == "ask" && execution.verdict.Denied
	return ToolOutcome{Text: renderShellResult(result), IsError: false}
}

// stopReason names why a run was killed.
// ctxErrorReason names why the context ended, when it did.
func ctxErrorReason(ctx context.Context) string {
	if err := ctx.Err(); err != nil {
		return "context: " + err.Error()
	}
	return ""
}

func stopReason(timedOut bool) string {
	if timedOut {
		return "timed out"
	}
	return "cancelled"
}

// pwshIgnoredEscalation reports an ask that could not widen this call.
//
// It runs through the SAME controller and the SAME deadline as an ordinary call: an ask the
// model was told to ignore must not also buy the command an unbounded lifetime.
func (e *ToolExecutor) pwshIgnoredEscalation(ctx context.Context, inv ToolInvocation, command, workdir string, timeoutMs int, args map[string]any, effectiveMode string) ToolOutcome {
	plan, err := e.planPwshExecution(ctx, inv, command, false)
	if err != nil {
		return ToolOutcome{Text: err.Error(), IsError: true}
	}
	controller := newPwshController(e, inv, plan.Job, effectiveMode, command)
	controller.workdir = workdir
	outcome := e.pwshForeground(ctx, controller, inv, timeoutMs)
	// The ignored mode is appended, so the model learns both what happened and that its ask
	// changed nothing.
	if requested := pwshEscalationRequest(args); requested != "" {
		outcome.Text += fmt.Sprintf("\n[the requested %s mode was not applied: this call already runs at %s or wider]",
			requested, effectiveMode)
	}
	return outcome
}

// captureErrorMessage renders a degraded-capture notice, or nothing when capture is fine.
func captureErrorMessage(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// releasePwshState frees the private temp directories this executor created and revokes their
// grants. The workspace grant is standing by design and is deliberately not revoked.
func (e *ToolExecutor) releasePwshState() {
	e.releasePrivateTempDirs()
}

// confinementAvailable reports whether this build can offer the shell tool.
func confinementAvailable() bool {
	return winsandbox.Probe().OK()
}
