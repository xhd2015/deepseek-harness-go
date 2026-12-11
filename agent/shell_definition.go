package agent

import "github.com/xhd2015/deepseek-harness-go/llm"

// The model-facing shell tool definition, built from this build's availability.
//
// One function produces either tool so the two cannot drift: the parameter surface
// is identical (the reference mirrors it call-for-call), and only the dialect
// wording and the confined-mode contract differ. Building them separately is how a
// field ends up on one and not the other.

// shellToolDefinition returns the definition for this build, or false when there is
// none to offer.
func (e *ToolExecutor) shellToolDefinition() (llm.ToolDef, bool) {
	availability := shellAvailabilityFor()
	switch availability.Kind {
	case shellKindBash:
		return e.bashDefinition(availability), true
	case shellKindPwsh:
		return e.pwshDefinition(availability), true
	default:
		return llm.ToolDef{}, false
	}
}

// shellParameters is the shared parameter surface.
//
// escalation is advertised only when this build can confine: a tool that cannot
// enforce a mode must not invite a retry against it.
func shellParameters(kind shellKind, escalation bool) map[string]any {
	commandDescription := "The bash command to execute."
	examples := "Examples: \"ls\" → \"List files in current directory\"; " +
		"\"git status\" → \"Show working tree status\"; \"npm install\" → \"Install package dependencies\"."
	if kind == shellKindPwsh {
		commandDescription = "The PowerShell command to execute."
		examples = "Examples: \"ls\" → \"List files in current directory\"; " +
			"\"git status\" → \"Show working tree status\"; \"Get-Process\" → \"List running processes\"."
	}
	properties := map[string]any{
		"description": map[string]any{
			"type":        "string",
			"description": "Clear, concise description of what this command does in active voice, 5-10 words (shown in the UI). " + examples,
		},
		"command": map[string]any{
			"type":        "string",
			"description": commandDescription,
		},
		"timeoutMs": map[string]any{
			"type": "number",
			"description": "Timeout in milliseconds. The executor applies its configured default and cap; " +
				"on expiry the command moves to the background as a job instead of being killed.",
		},
		"workdir": map[string]any{
			"type":        "string",
			"description": "Working directory for this command. Defaults to the session workspace; a relative path is resolved against it.",
		},
		"run_in_background": map[string]any{
			"type":        "boolean",
			"description": "Run in the background and return a job id immediately (collect with job_output, stop with job_kill). No timeout applies.",
		},
	}
	if escalation {
		properties["sandbox_permissions"] = map[string]any{
			"type": "string",
			"description": "The narrowest wider sandbox mode for a one-shot retry of the exact command " +
				"the sandbox just denied; the retry asks the user for approval.",
			"enum": []string{"workspace-write", "danger-full-access"},
		}
		properties["justification"] = map[string]any{
			"type": "string",
			"description": "Required with sandbox_permissions: one sentence for the user explaining why this " +
				"exact command needs the wider access. Use the language of the user’s current request.",
		}
	}
	return map[string]any{
		"type":       "object",
		"properties": properties,
		"required":   []string{"description", "command"},
	}
}

// sandboxSentence is the shared denial sentence, present only when this build can
// enforce a mode. Both dialects carry it: a model must not be told to "try another
// way" around a kernel refusal on one shell and not the other.
func sandboxSentence(confines bool) string {
	if !confines {
		return ""
	}
	return " Commands may run under a file sandbox; a blocked file operation is reported as " +
		"`[sandbox: file access denied under <mode> mode]`, a policy denial: do not retry another way."
}

// bashDefinition is the POSIX tool.
func (e *ToolExecutor) bashDefinition(availability shellAvailability) llm.ToolDef {
	return llm.ToolDef{
		Name: "bash",
		Description: "Execute a bash command (`bash -c`) and return its stdout/stderr. " +
			"Each call runs in a fresh shell; pass `workdir` instead of using `cd`. " +
			"Provide `description` before `command` in the arguments. " +
			"Credential-shaped variables and ambient `DSH_*` variables are scrubbed; managed `DSH_*` variables expose current harness environment facts. " +
			"Before any delete or move, verify that the resolved absolute target path is the intended one; never run it against a computed path you have not checked. " +
			"An unset variable expands to an empty string, so guard variables in such paths with `${VAR:?}`.",
		Parameters: shellParameters(shellKindBash, availability.Confinement),
	}
}

// pwshDefinition is the Windows tool.
//
// The dialect sentences are not decoration: a model told "bash" writes bash syntax
// and then reads the failure as a broken environment. The confined-mode contract is
// stated only when this build can confine, because it describes what the sandbox
// actually does.
func (e *ToolExecutor) pwshDefinition(availability shellAvailability) llm.ToolDef {
	description := "Execute a PowerShell command (`pwsh -Command`) and return its stdout/stderr. " +
		"Each call runs in a fresh pwsh process; pass `workdir` instead of using `cd`. " +
		"Paths use native Windows form (`C:\\...`); read environment variables with `$env:NAME`. " +
		"Managed `$env:DSH_*` variables expose current harness environment facts. " +
		"Long output is truncated to its tail; the full output is saved to a file whose path is reported when available. " +
		"On Windows a force-killed command settles as `[exit code: 1]` without a signal marker — " +
		"treat it as an interruption, not a command failure. " +
		"Provide `description` before `command` in the arguments. " +
		"Before any delete or move, verify that the resolved absolute target path is the intended one; " +
		"never run it against a computed path you have not checked. " +
		"Do not assign to automatic variables such as `$HOME`; variable names are case-insensitive, " +
		"so `$home` is the same read-only variable."
	if availability.Confinement {
		description += sandboxSentence(true) +
			" Under the Windows sandbox, read-only pwsh runs in PowerShell ConstrainedLanguage mode, while " +
			"workspace-write stays in FullLanguage unless host policy says otherwise. In read-only, prefer " +
			"cmdlets and core types (`[string]`, `[datetime]`, `[regex]`, `[guid]`); .NET static calls " +
			"(`[System.IO.*]::`, `[math]::`), `Add-Type`, COM objects, and reflection fail with " +
			"\"only core types\" errors. `-f` formatting, property access, and core cmdlets work. " +
			"In both confined modes, programs cannot open named pipes, so a command that captures " +
			"another program's output through piped stdio (Node.js `child_process.spawn`/`exec` with the " +
			"default `stdio: 'pipe'`) fails with EPERM, while `stdio: 'inherit'` and `stdio: 'ignore'` " +
			"spawns work and PowerShell's own pipelines are unaffected. That EPERM is the documented " +
			"boundary: do not retry the command another way — escalate the exact command once or " +
			"restructure it to avoid capturing output."
	}
	return llm.ToolDef{
		Name:        "pwsh",
		Description: description,
		Parameters:  shellParameters(shellKindPwsh, availability.Confinement),
	}
}
