package agent

// The pwsh tool's lifecycle decision, isolated from process spawning so every
// branch the reviewer asked to pin is testable on any host.
//
// This mirrors dsh-tool-pwsh's execute() closely enough to be checked against
// it, and it exists as a separate function because three of the branches are
// about ordering rather than about running a command:
//
//   - A background call rejects the caller's own abort BEFORE it resolves the
//     spec, so no process is ever created for a call that is already over.
//   - A foreground call whose deadline expires while preparation is still
//     running CANCELS preparation. It must not promote (nothing is running to
//     keep) and must not let the spawn land late.
//   - A refused job registration falls back to the deadline kill instead of
//     failing the call.
//
// There is deliberately no "was this command denied before?" check. The
// escalation hint in a previous result is guidance text; the only runtime
// conditions on an escalation are the argument pairing and the approval gate.

import (
	"fmt"
	"strings"
)

// pwshPlan is what the caller decided to do with one call.
type pwshPlan struct {
	// Kind is "background", "foreground-job" or "foreground-deadline".
	Kind string
	// Warning records a refused job registration that was survived.
	Warning string
}

// pwshLifecycleInput is everything the decision reads.
type pwshLifecycleInput struct {
	// Background is the run_in_background argument.
	Background bool
	// JobsComposed reports whether a job registry exists in this composition.
	JobsComposed bool
	// BackgroundEnabled and PromoteOnTimeout are the tool's config gates.
	BackgroundEnabled bool
	PromoteOnTimeout  bool
	// CallerAborted reports whether the call's own signal was already aborted.
	CallerAborted bool
	// RegisterJob registers a job; nil means registration was refused.
	RegisterJob func() error
}

// planPwshCall decides which execution path one call takes.
//
// The order follows the reference: refuse an already-aborted background call
// first, then the background path, then the job-backed foreground path when
// promotion is on, then the plain deadline path.
func planPwshCall(input pwshLifecycleInput) (pwshPlan, error) {
	promote := input.BackgroundEnabled && input.PromoteOnTimeout
	if input.Background {
		if !input.JobsComposed {
			return pwshPlan{}, fmt.Errorf("background jobs unavailable: load @deepseek-ai/dsh-jobs and @deepseek-ai/dsh-tool-jobs")
		}
		// The caller owns cancellation until the registry commits detached
		// ownership, so an aborted call must not create a process at all.
		if input.CallerAborted {
			return pwshPlan{}, errToolAborted
		}
		if err := input.RegisterJob(); err != nil {
			return pwshPlan{}, err
		}
		return pwshPlan{Kind: "background"}, nil
	}
	if input.JobsComposed && promote {
		err := input.RegisterJob()
		if err == nil {
			return pwshPlan{Kind: "foreground-job"}, nil
		}
		// Admission refused (the owner's live-job limit, or no controller). The
		// command still runs, under the deadline kill, exactly as a composition
		// without a registry does.
		return pwshPlan{
			Kind:    "foreground-deadline",
			Warning: fmt.Sprintf("pwsh: job registration refused, running in the foreground with the timeout kill instead: %v", err),
		}, nil
	}
	return pwshPlan{Kind: "foreground-deadline"}, nil
}

// errToolAborted is the structured cancellation the reference throws, so a
// caller records the call as aborted rather than as a command failure.
var errToolAborted = fmt.Errorf("tool call aborted")

// pwshWaitOutcome is what a foreground wait on a registered job decided.
type pwshWaitOutcome struct {
	// Kind is "settled", "promoted" or "preparation-timeout".
	Kind string
	// StopReason records why the wait cancelled the job, when it did.
	StopReason string
}

// decidePwshWait classifies a foreground wait that stopped for a reason other
// than settlement.
//
// The process-published distinction is the whole point: a deadline that expires
// before the process exists has nothing to keep, so it cancels preparation and
// reports an empty timed-out result; a deadline that expires after the process
// exists promotes it so the model can keep reading with job_output.
func decidePwshWait(waitExpired bool, processPublished bool) pwshWaitOutcome {
	if !waitExpired {
		return pwshWaitOutcome{Kind: "settled"}
	}
	if !processPublished {
		// Nothing is running to keep. Cancelling here is also what prevents a
		// late spawn from starting a command whose caller already gave up.
		return pwshWaitOutcome{Kind: "preparation-timeout", StopReason: "timed out during preparation"}
	}
	return pwshWaitOutcome{Kind: "promoted"}
}

// pwshWiderModes is the reference's WIDER_MODES table: which modes a call may
// escalate TO from a given mode.
//
// It is a closed table rather than a numeric ordering on purpose. An unknown or
// unrecorded effective mode appears nowhere as a key, so NOTHING is wider than
// it and every ask against it is ignored — where a rank comparison would treat
// any recognized mode as wider than an unrecognized one and send the model into
// an approval flow the reference never starts.
var pwshWiderModes = map[string][]string{
	"read-only":       {"workspace-write", "danger-full-access"},
	"workspace-write": {"danger-full-access"},
}

// pwshIsStrictlyWider reproduces that table's answer.
func pwshIsStrictlyWider(requested, effective string) bool {
	for _, target := range pwshWiderModes[effective] {
		if target == requested {
			return true
		}
	}
	return false
}

// pwshKnownMode reports whether a name is one of the three modes.
func pwshKnownMode(mode string) bool {
	switch mode {
	case "read-only", "workspace-write", "danger-full-access":
		return true
	default:
		return false
	}
}

// validateEscalationArgsForPwsh reproduces the reference's argument rules for
// one call, returning "ignored" when the ask cannot widen the call.
//
// The same-mode case is a special case in the reference, not an omission: an
// ask that names the call's own effective mode returns immediately, before the
// pairing check, so a model that fills every schema property (and happens to be
// running at that mode) is not punished for a missing justification.
func validateEscalationArgsForPwsh(requested, justification string, hasRequest, hasJustification bool, effectiveMode string) (string, error) {
	// Order matters, and it is the reference's: an ask that cannot widen this call is
	// IGNORED before the pairing is examined. A model that emits every property of a tool
	// schema asks for escalation on every call, and refusing those for a missing reason
	// would make the call impossible rather than informative. So a narrower or equal ask
	// is reported as ignored, never as a malformed pairing.
	// Same mode first: the pwsh tool returns early when the ask names the call's own mode,
	// before the shared validator runs. Without this, a no-op ask would be reported as
	// "ignored" and the model would be told it had asked for something it had not.
	if hasRequest && requested == effectiveMode {
		return "", nil
	}
	if hasRequest && effectiveMode != "" && !pwshIsStrictlyWider(requested, effectiveMode) {
		return "ignored", nil
	}
	if hasRequest && !hasJustification {
		return "", fmt.Errorf("invalid escalation: sandbox_permissions requires a justification")
	}
	if hasJustification && !hasRequest {
		return "", fmt.Errorf("invalid escalation: justification is only valid together with sandbox_permissions")
	}
	if hasJustification && strings.TrimSpace(justification) == "" {
		return "", fmt.Errorf("invalid justification: expected a non-empty sentence")
	}
	return "", nil
}

// PwshEscalationVerdict exposes the escalation decision for the shared corpus.
//
// It is a thin export of the production function, not a second implementation: the
// corpus must exercise the code the tool runs, or matching it proves nothing about the
// tool.
func PwshEscalationVerdict(requested, justification string, hasRequest, hasJustification bool, effectiveMode string) (string, error) {
	return validateEscalationArgsForPwsh(requested, justification, hasRequest, hasJustification, effectiveMode)
}
