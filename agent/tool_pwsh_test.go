package agent

import (
	"encoding/json"
	"strings"
	"testing"
)

// requirePwsh skips a test on a build that does not offer pwsh.
//
// These cases exercise the pwsh tool's own validation, which only exists where the
// tool does. On a POSIX build `pwsh` is genuinely unknown, and asserting otherwise
// would be asserting a product that does not exist there.
func requirePwsh(t *testing.T) {
	t.Helper()
	if availability := shellAvailabilityFor(); availability.Kind != shellKindPwsh {
		t.Skipf("this build offers %q, not pwsh", availability.Kind)
	}
}

// TestPwshIsNeverReportedAsAnUnknownToolOnAWindowsBuild pins the dispatch: where the
// tool exists, naming it reaches its own handler — including the argument errors —
// rather than the generic unknown-tool branch.
func TestPwshIsNeverReportedAsAnUnknownToolOnAWindowsBuild(t *testing.T) {
	requirePwsh(t)
	executor, root := newToolTestExecutor(t)
	outcome := executor.ExecuteOutcome(t.Context(), ToolInvocation{
		SessionID: "pwsh-dispatch", Cwd: root, Name: "pwsh",
		Arguments: `{"description":"x","command":"Write-Output ok"}`,
	})
	if strings.Contains(outcome.Text, "unknown tool") {
		t.Fatalf("pwsh reached the unknown-tool branch on a build that offers it: %q", outcome.Text)
	}
}

// TestPwshValidatesItsArguments pins the argument errors, so a model learns one
// lesson regardless of which shell it is talking to.
func TestPwshValidatesItsArguments(t *testing.T) {
	requirePwsh(t)
	executor, root := newToolTestExecutor(t)
	cases := []struct {
		name      string
		arguments map[string]any
		wantText  string
	}{
		{"an empty command is refused", map[string]any{"description": "d", "command": "  "},
			"invalid command: expected a non-empty string"},
		{"an empty description is refused", map[string]any{"description": " ", "command": "Get-Date"},
			"invalid description: expected a non-empty string"},
		{"a zero timeout is refused", map[string]any{"description": "d", "command": "Get-Date", "timeoutMs": 0},
			"invalid timeoutMs: expected a positive number"},
		{"a negative timeout is refused", map[string]any{"description": "d", "command": "Get-Date", "timeoutMs": -5},
			"invalid timeoutMs: expected a positive number"},
		{"an empty workdir is refused", map[string]any{"description": "d", "command": "Get-Date", "workdir": " "},
			"invalid workdir: expected a non-empty string"},
		{"a missing workdir is refused", map[string]any{"description": "d", "command": "Get-Date", "workdir": "nope"},
			"invalid workdir"},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			outcome := executor.ExecuteOutcome(t.Context(), ToolInvocation{
				SessionID: "pwsh-args", Cwd: root, Name: "pwsh", Arguments: encodeArgs(t, test.arguments),
			})
			if !outcome.IsError {
				t.Fatalf("a malformed call was accepted: %q", outcome.Text)
			}
			if !strings.Contains(outcome.Text, test.wantText) {
				t.Fatalf("text = %q, want it to contain %q", outcome.Text, test.wantText)
			}
		})
	}
}

// TestPwshEscalationPairingIsValidated pins the shared escalation rules through the
// tool entry point, not only through the helper.
func TestPwshEscalationPairingIsValidated(t *testing.T) {
	requirePwsh(t)
	executor, root := newToolTestExecutor(t)
	cases := []struct {
		name      string
		arguments map[string]any
		wantText  string
	}{
		{
			"an ask with no reason is refused",
			map[string]any{"description": "d", "command": "Get-Date", "sandbox_permissions": "danger-full-access"},
			"requires a justification",
		},
		{
			"a reason alone is refused",
			map[string]any{"description": "d", "command": "Get-Date", "justification": "because"},
			"invalid escalation",
		},
		{
			"a blank reason is refused",
			map[string]any{"description": "d", "command": "Get-Date",
				"sandbox_permissions": "danger-full-access", "justification": "   "},
			"invalid justification",
		},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			outcome := executor.ExecuteOutcome(t.Context(), ToolInvocation{
				SessionID: "pwsh-esc", Cwd: root, Name: "pwsh", Arguments: encodeArgs(t, test.arguments),
			})
			if !outcome.IsError {
				t.Fatalf("a malformed escalation was accepted: %q", outcome.Text)
			}
			if !strings.Contains(outcome.Text, test.wantText) {
				t.Fatalf("text = %q, want it to contain %q", outcome.Text, test.wantText)
			}
		})
	}
}

// TestPwshSameModeAskIsNotAnErrorThroughTheTool pins the same-mode special case at the
// entry point: an ask naming the call's own mode passes the validation stage.
func TestPwshSameModeAskIsNotAnErrorThroughTheTool(t *testing.T) {
	requirePwsh(t)
	executor, root := newToolTestExecutor(t)
	// workspace-write is this executor's default policy, so asking for it is a no-op.
	outcome := executor.ExecuteOutcome(t.Context(), ToolInvocation{
		SessionID: "pwsh-same", Cwd: root, Name: "pwsh",
		Arguments: encodeArgs(t, map[string]any{
			"description": "d", "command": "Write-Output ok", "sandbox_permissions": "workspace-write",
		}),
	})
	if strings.Contains(outcome.Text, "requires a justification") ||
		strings.Contains(outcome.Text, "invalid escalation") {
		t.Fatalf("a same-mode ask was treated as malformed: %q", outcome.Text)
	}
}

// encodeArgs renders an argument map as JSON.
func encodeArgs(t *testing.T, args map[string]any) string {
	t.Helper()
	encoded, err := json.Marshal(args)
	if err != nil {
		t.Fatalf("encode args: %v", err)
	}
	return string(encoded)
}
