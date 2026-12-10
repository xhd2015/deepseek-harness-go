//go:build windows

package agent

// NATIVE end-to-end fixture: one `pwsh` tool call through the REAL dispatch path,
// from the model-facing name to a confined process and back to rendered text.
//
// This is the fixture that proves a product path exists. The unit tests around it
// check decisions; this one checks that a model calling `pwsh` gets a command run
// under the restricted token, with the sandbox facts attached, and that the
// workspace boundary actually held.
//
// It skips — never fakes — on a host that cannot confine: a host without the Win32
// surface is a property of the machine, and pretending otherwise would make the
// suite claim coverage it does not have.

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestNativePwshToolCallRunsConfined is the end-to-end fixture.
func TestNativePwshToolCallRunsConfined(t *testing.T) {
	if !confinementAvailable() {
		t.Skip("this host cannot confine, so the pwsh tool is not offered")
	}
	executor, root := newToolTestExecutor(t)
	// The default policy is workspace-write with approvals asked, which is the
	// shipped default and therefore the interesting case.
	executor.SetPolicy("workspace-write", "workspace-write")
	executor.SetApproval("ask")

	// A file outside the workspace must stay untouched.
	outsideDir := t.TempDir()
	outside := filepath.Join(outsideDir, "outside.txt")
	if err := os.WriteFile(outside, []byte("original"), 0o644); err != nil {
		t.Fatal(err)
	}
	inside := filepath.Join(root, "inside.txt")

	script := "try { Set-Content -Path '" + inside + "' -Value ok -ErrorAction Stop; 'INSIDE: OK' } catch { 'INSIDE: DENIED' }; " +
		"try { Set-Content -Path '" + outside + "' -Value changed -ErrorAction Stop; 'OUTSIDE: OK' } catch { 'OUTSIDE: DENIED' }"
	output, isError := callTool(t, executor, ToolInvocation{SessionID: "e2e-pwsh", Cwd: root},
		"pwsh", map[string]any{"description": "Probe the workspace boundary", "command": script})

	if isError {
		t.Fatalf("the confined call failed: %s", output)
	}
	// The inside write must succeed: a workspace-write session that cannot write its
	// own workspace is broken, not confined.
	if !strings.Contains(output, "INSIDE: OK") {
		t.Fatalf("the workspace write did not succeed: %s", output)
	}
	// The outside write must be refused.
	if !strings.Contains(output, "OUTSIDE: DENIED") {
		t.Fatalf("a write outside the workspace was not refused: %s", output)
	}
	// The outside file's bytes must be unchanged, which is the assertion a denial
	// message alone cannot make.
	after, err := os.ReadFile(outside)
	if err != nil {
		t.Fatal(err)
	}
	if string(after) != "original" {
		t.Fatalf("an outside file was modified: %q", after)
	}
	if _, err := os.Stat(inside); err != nil {
		t.Fatalf("the in-workspace write left no file: %v", err)
	}
	executor.releasePwshState()
}

// TestNativePwshDenialReportsTheSandboxFacts pins that an uncaught refusal lands as a
// denial marker with the mode, not as a silent empty result.
func TestNativePwshDenialReportsTheSandboxFacts(t *testing.T) {
	if !confinementAvailable() {
		t.Skip("this host cannot confine, so the pwsh tool is not offered")
	}
	executor, root := newToolTestExecutor(t)
	executor.SetPolicy("workspace-write", "workspace-write")
	executor.SetApproval("ask")
	outside := filepath.Join(t.TempDir(), "escape.txt")
	output, isError := callTool(t, executor, ToolInvocation{SessionID: "e2e-denial", Cwd: root},
		"pwsh", map[string]any{
			"description": "Write outside the workspace",
			"command":     "Set-Content -Path '" + outside + "' -Value x",
		})
	if isError {
		t.Fatalf("a denied command was reported as a tool error: %s", output)
	}
	if !strings.Contains(output, sandboxDenialMarker("workspace-write")) {
		t.Fatalf("the denial marker is missing: %s", output)
	}
	if !strings.Contains(output, "escalation available") {
		t.Fatalf("the escalation hint is missing under an asking policy: %s", output)
	}
	// The exit marker comes last, so a consumer can anchor on it.
	if !strings.Contains(output, "[exit code: 1]") {
		t.Fatalf("the exit marker is missing: %s", output)
	}
	if _, err := os.Stat(outside); !os.IsNotExist(err) {
		t.Fatalf("a denied write still created the file (stat err %v)", err)
	}
	executor.releasePwshState()
}

// TestNativePwshReadOnlyRefusesEveryWrite pins the other mode on the real path.
func TestNativePwshReadOnlyRefusesEveryWrite(t *testing.T) {
	if !confinementAvailable() {
		t.Skip("this host cannot confine, so the pwsh tool is not offered")
	}
	executor, root := newToolTestExecutor(t)
	executor.SetPolicy("read-only", "read-only")
	executor.SetApproval("ask")
	inside := filepath.Join(root, "read-only.txt")
	output, _ := callTool(t, executor, ToolInvocation{SessionID: "e2e-readonly", Cwd: root},
		"pwsh", map[string]any{
			"description": "Attempt a write under read-only",
			"command":     "Set-Content -Path '" + inside + "' -Value x",
		})
	if _, err := os.Stat(inside); !os.IsNotExist(err) {
		t.Fatalf("read-only allowed a write into the workspace (stat err %v, output %s)", err, output)
	}
	if !strings.Contains(output, sandboxDenialMarker("read-only")) {
		t.Fatalf("read-only did not report a denial: %s", output)
	}
	executor.releasePwshState()
}

// TestNativePwshRunnerFailureIsNotADenial pins the fail-closed distinction on the
// real path: a broken sandbox says the command did not run and is an error result.
func TestNativePwshRunnerFailureIsNotADenial(t *testing.T) {
	if !confinementAvailable() {
		t.Skip("this host cannot confine, so the pwsh tool is not offered")
	}
	executor, root := newToolTestExecutor(t)
	executor.SetPolicy("workspace-write", "workspace-write")
	// A workdir that does not exist makes the launch fail before any command runs.
	output, isError := callTool(t, executor, ToolInvocation{SessionID: "e2e-runnerfail", Cwd: root},
		"pwsh", map[string]any{
			"description": "Launch in a directory that is gone",
			"command":     "Get-Date",
			"workdir":     filepath.Join(root, "does-not-exist"),
		})
	if isError {
		// The workdir validation refuses before the sandbox is involved; that is the
		// correct answer for this input and it must not be reported as a denial.
		if strings.Contains(output, sandboxDenialMarker("workspace-write")) {
			t.Fatalf("a pre-launch refusal was reported as a policy denial: %s", output)
		}
		return
	}
	t.Fatalf("a missing workdir was accepted: %s", output)
}
