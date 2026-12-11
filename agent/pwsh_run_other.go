//go:build !windows

package agent

// The non-Windows answers for the pwsh run paths.
//
// The tool is not offered on these platforms, so these functions exist only to give
// a caller that names `pwsh` anyway the same refusal the tool layer states.

import "context"

// pwshRun reports that this platform offers no pwsh tool.
func (e *ToolExecutor) pwshRun(ctx context.Context, inv ToolInvocation, command, description, workdir string, timeoutMs int, args map[string]any, effectiveMode string) ToolOutcome {
	_ = ctx
	_ = inv
	_ = command
	_ = description
	_ = workdir
	_ = timeoutMs
	_ = args
	if msg := shellToolUnavailable(); msg != "" {
		return ToolOutcome{Text: msg, IsError: true}
	}
	return ToolOutcome{Text: "unknown tool: pwsh", IsError: true}
}

// pwshIgnoredEscalation reports that this platform offers no pwsh tool.
func (e *ToolExecutor) pwshIgnoredEscalation(ctx context.Context, inv ToolInvocation, command, workdir string, timeoutMs int, args map[string]any, effectiveMode string) ToolOutcome {
	return e.pwshRun(ctx, inv, command, "", workdir, timeoutMs, args, effectiveMode)
}

// releasePwshState is a no-op where no confined run happens.
func (e *ToolExecutor) releasePwshState() {}
