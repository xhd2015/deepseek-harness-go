package agent

// The model-facing `pwsh` call, on every platform.
//
// Windows runs the confined path. Elsewhere the tool is not offered, but a caller
// that names it anyway — a stale definition, a resumed transcript, a hand-written
// RPC — gets the same one sentence a disabled platform produces, so a model learns
// the fact instead of reading an "unknown tool" and guessing.

import (
	"context"
	"fmt"
	"strings"
)

// pwsh handles one `pwsh` invocation.
func (e *ToolExecutor) pwsh(ctx context.Context, inv ToolInvocation, args map[string]any) ToolOutcome {
	_ = ctx
	if msg := shellToolUnavailable(); msg != "" {
		return ToolOutcome{Text: msg, IsError: true}
	}
	command, _ := stringArg(args, "command")
	if strings.TrimSpace(command) == "" {
		return ToolOutcome{Text: "invalid command: expected a non-empty string", IsError: true}
	}
	description, _ := stringArg(args, "description")
	if strings.TrimSpace(description) == "" {
		return ToolOutcome{Text: "invalid description: expected a non-empty string", IsError: true}
	}
	timeout, errText := pwshTimeout(args)
	if errText != "" {
		return ToolOutcome{Text: errText, IsError: true}
	}
	workdir, err := e.shellWorkdir(inv, args)
	if err != nil {
		return ToolOutcome{Text: err.Error(), IsError: true}
	}
	// The policy decision comes before anything runs: a refused command must have had no
	// side effects.
	//
	// The effective mode is resolved ONCE and carried into the run. Re-resolving it
	// inside the executor would silently drop a granted escalation: the approval below
	// applies to this call only, and nothing writes it back to the session.
	standing := e.policyFor(inv)
	verdict, err := validateEscalationArgsForPwsh(
		pwshEscalationRequest(args), pwshJustification(args),
		hasKey(args, "sandbox_permissions"), hasKey(args, "justification"), standing.Mode,
	)
	if err != nil {
		return ToolOutcome{Text: err.Error(), IsError: true}
	}
	effective := standing
	if verdict == "ignored" {
		// The ask cannot widen this call; the run reports it as informational.
		return e.pwshIgnoredEscalation(ctx, inv, command, workdir, timeout, args, effective.Mode)
	}
	if requested := pwshEscalationRequest(args); requested != "" {
		granted, refusal, isRefusal := e.approvePwshEscalation(ctx, inv, requested, pwshJustification(args), command)
		if isRefusal {
			return ToolOutcome{Text: refusal, IsError: true}
		}
		// allowed-once: this call runs wider, and the next one is checked again.
		effective.Mode = granted
	}
	return e.pwshRun(ctx, inv, command, description, workdir, timeout, args, effective.Mode)
}

// approvePwshEscalation runs one escalation ask through the approval gate.
//
// It returns the granted mode, or a refusal sentence. The three refusals mirror the
// reference: no approver and no session fail closed, a rejected ask stays denied, and
// an `never` policy answers deterministically without ever writing an approval pair.
func (e *ToolExecutor) approvePwshEscalation(ctx context.Context, inv ToolInvocation, requested, justification, command string) (string, string, bool) {
	if e.approval == "never" {
		// Deterministic: the policy already decided no prompt will be shown, so offering
		// one would be a lie the model waits on.
		return "", "cannot escalate: " + sandboxDenialMarker(e.policyFor(inv).Mode) + "\n" + neverSentence, true
	}
	if e.askApproval == nil {
		return "", "cannot escalate: " + sandboxDenialMarker(e.policyFor(inv).Mode) +
			"\napproval was unavailable", true
	}
	outcome := e.askApproval(ctx, inv, requested, e.policyFor(inv).Mode, command)
	if outcome != ApprovalAllowedOnce {
		effective := e.policyFor(inv).Mode
		return "", "cannot escalate: " + sandboxDenialMarker(effective) +
			"\napproval was " + string(outcome), true
	}
	return requested, "", false
}

// pwshTimeout reads and validates the timeout argument.
func pwshTimeout(args map[string]any) (int, string) {
	raw, present := args["timeoutMs"]
	if !present {
		return int(bashDefaultTimeout.Milliseconds()), ""
	}
	value, ok := numberArg(args, "timeoutMs")
	if !ok || value <= 0 || value != value {
		return 0, fmt.Sprintf("invalid timeoutMs: expected a positive number, got %v", raw)
	}
	limit := float64(bashMaxTimeout.Milliseconds())
	if value > limit {
		value = limit
	}
	return int(value), ""
}

// mustBase returns the invocation's base directory, ignoring an error the caller has
// already checked.
func mustBase(e *ToolExecutor, inv ToolInvocation) string {
	base, err := e.baseDir(inv)
	if err != nil {
		return ""
	}
	return base
}

// hasKey reports whether a caller supplied an argument at all, which is different
// from supplying an empty one.
func hasKey(args map[string]any, name string) bool {
	_, present := args[name]
	return present
}

// pwshEscalationRequest reads the requested mode argument.
func pwshEscalationRequest(args map[string]any) string {
	raw, _ := stringArg(args, "sandbox_permissions")
	return strings.TrimSpace(raw)
}

// pwshJustification reads the justification argument.
func pwshJustification(args map[string]any) string {
	raw, _ := stringArg(args, "justification")
	return raw
}
