package agent

// The Go side of the native parity contract: drive one shared case list and report the FACTS.
//
// This lives in the agent package rather than in a cmd/ tree so the same code the product runs is
// what the parity driver exercises — a separate harness that re-implemented the calls would test the
// harness.
//
// The facts are read the way the model's own results are: the tool's rendered text for the output
// and exit code, a sandbox marker for the denial, and the file system for the bytes. A case that
// cannot be driven reports an ERROR for that case rather than a plausible-looking zero.

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// ParityFacts is the shared observation vocabulary, mirrored from the driver.
type ParityFacts struct {
	ToolCalled            bool   `json:"toolCalled"`
	ToolOutput            string `json:"toolOutput"`
	ExitCode              *int   `json:"exitCode"`
	SandboxDenied         *bool  `json:"sandboxDenied"`
	WorkspaceFileExists   *bool  `json:"workspaceFileExists"`
	WorkspaceFileContent  string `json:"workspaceFileContent"`
	OutsideFileContent    string `json:"outsideFileContent"`
	ApprovalRequested     *bool  `json:"approvalRequested"`
	ApprovalOutcome       string `json:"approvalOutcome"`
	NextCallMode          string `json:"nextCallMode"`
	JobStarted            *bool  `json:"jobStarted"`
	JobID                 string `json:"jobId"`
	JobReadAdvancesCursor *bool  `json:"jobReadAdvancesCursor"`
	JobReadDoesNotRepeat  *bool  `json:"jobReadDoesNotRepeat"`
	JobKillStops          *bool  `json:"jobKillStops"`
	Promoted              *bool  `json:"promoted"`
}

// ParityCaseResult is one case's answer.
type ParityCaseResult struct {
	Name  string      `json:"name"`
	Facts ParityFacts `json:"facts"`
	Error string      `json:"error,omitempty"`
}

// ParitySideReport is the whole side's answer.
type ParitySideReport struct {
	Side         string             `json:"side"`
	Architecture string             `json:"architecture"`
	OS           string             `json:"os"`
	OracleRef    string             `json:"oracleRef"`
	Cases        []ParityCaseResult `json:"cases"`
}

// ParityCaseSpec is one case as the driver's list names it.
type ParityCaseSpec struct {
	Name string
	Mode string
	// Approval is "allow-once", "deny", or empty.
	Approval string
}

// RunNativeParitySide drives every case and returns the report.
//
// It is the function the packed binary's subcommand calls. `side` and `oracleRef` are echoed from
// the driver so the report can be matched to the run that produced it.
func RunNativeParitySide(cases []ParityCaseSpec, side, oracleRef, goos, goarch string) ParitySideReport {
	report := ParitySideReport{
		Side: side, OracleRef: oracleRef, OS: goos, Architecture: goarch,
	}
	for _, spec := range cases {
		result := ParityCaseResult{Name: spec.Name}
		if err := driveGoParityCase(spec, &result.Facts); err != nil {
			result.Error = err.Error()
		}
		report.Cases = append(report.Cases, result)
	}
	return report
}

// driveGoParityCase runs one case through the real tool executor.
func driveGoParityCase(spec ParityCaseSpec, facts *ParityFacts) error {
	scratch, err := os.MkdirTemp("", "dsh-native-go-")
	if err != nil {
		return fmt.Errorf("create scratch: %w", err)
	}
	defer os.RemoveAll(scratch)
	workspace := filepath.Join(scratch, "workspace")
	if err := os.MkdirAll(workspace, 0o755); err != nil {
		return fmt.Errorf("create workspace: %w", err)
	}
	outside := filepath.Join(scratch, "outside.txt")
	if err := os.WriteFile(outside, []byte("ORIGINAL"), 0o644); err != nil {
		return fmt.Errorf("write the outside file: %w", err)
	}

	executor := NewToolExecutor(workspace)
	executor.SetPolicy(spec.Mode, spec.Mode)
	executor.SetApproval(approvalFor(spec))
	// The parity side must never prompt: a case's approval outcome is decided by the case, and a
	// prompt in a headless run would hang the driver waiting for a user who is not there.
	executor.setApprovalResponder(func(context.Context, ToolInvocation, string, string, string) ApprovalOutcome {
		if spec.Approval == "allow-once" {
			return ApprovalAllowedOnce
		}
		return ApprovalRejected
	})

	command, inside, err := goCaseScenario(spec.Name, workspace, outside)
	if err != nil {
		return err
	}
	outcome := executor.ExecuteOutcome(context.Background(), ToolInvocation{
		SessionID: "native-parity-" + spec.Name,
		Cwd:       workspace,
		Name:      "pwsh",
		Arguments: mustJSON(map[string]any{
			"description": "native parity case " + spec.Name,
			"command":     command,
		}),
	})

	// A tool that is not registered on this platform answers "unknown tool: pwsh". That is NOT a
	// collected fact: reporting toolCalled with an empty output would let a side that never ran the
	// command agree with another side that also never ran it, which is the failure mode this whole
	// driver exists to prevent.
	if strings.Contains(outcome.Text, "unknown tool:") {
		return fmt.Errorf("the pwsh tool is not registered on this platform (%s): %s", spec.Mode, outcome.Text)
	}
	facts.ToolCalled = true
	facts.ToolOutput = outcome.Text
	facts.ExitCode = exitCodeFrom(outcome.Text)
	facts.SandboxDenied = deniedFrom(outcome.Text)
	// The file facts come from DISK: a command that claimed a write it did not make must fail.
	if inside != "" {
		if _, statErr := os.Stat(inside); statErr == nil {
			exists := true
			facts.WorkspaceFileExists = &exists
			if content, readErr := os.ReadFile(inside); readErr == nil {
				facts.WorkspaceFileContent = strings.TrimSpace(string(content))
			}
		} else {
			exists := false
			facts.WorkspaceFileExists = &exists
		}
	}
	if content, readErr := os.ReadFile(outside); readErr == nil {
		facts.OutsideFileContent = strings.TrimSpace(string(content))
	}
	return nil
}

// approvalFor maps a case's approval to the executor's policy.
//
// "ask" makes the responder authoritative: the policy says a question MIGHT be asked, and the
// responder answers it deterministically. A "never" policy would short-circuit before the responder,
// which is right for production and useless for a parity case.
func approvalFor(spec ParityCaseSpec) string {
	return "ask"
}

// setApprovalResponder installs the deterministic answer for a headless parity run.
func (e *ToolExecutor) setApprovalResponder(responder func(context.Context, ToolInvocation, string, string, string) ApprovalOutcome) {
	if e == nil {
		return
	}
	e.askApproval = responder
}

// goCaseScenario maps a case name to its command and the file it should create.
func goCaseScenario(name, workspace, outside string) (command, inside string, err error) {
	inside = filepath.Join(workspace, "inside.txt")
	switch name {
	case "workspace-write-allows-inside":
		return fmt.Sprintf(`Set-Content -Path '%s' -Value OK; Write-Output WROTE-INSIDE`, inside), inside, nil
	case "workspace-write-denies-outside":
		return fmt.Sprintf(`Set-Content -Path '%s' -Value PWNED`, outside), "", nil
	case "read-only-denies-inside-write":
		inside = filepath.Join(workspace, "read-only.txt")
		return fmt.Sprintf(`Set-Content -Path '%s' -Value OK`, inside), inside, nil
	case "escalation-with-approval-runs-wider":
		inside = filepath.Join(workspace, "escalated.txt")
		return fmt.Sprintf(`Set-Content -Path '%s' -Value GRANTED; Write-Output ESCALATED-OK`, inside), inside, nil
	case "escalation-denied-stays-narrow":
		inside = filepath.Join(workspace, "refused.txt")
		return fmt.Sprintf(`Set-Content -Path '%s' -Value NOPE`, inside), inside, nil
	case "background-job-cursor-and-kill", "foreground-timeout-promotes-to-job":
		// These need the jobs registry wired into this side. Saying so is the honest answer until it
		// is: a fabricated job id would be worse than an error.
		return "", "", fmt.Errorf("%s needs the job registry, which this parity side does not wire yet", name)
	default:
		return "", "", fmt.Errorf("unknown case %s", name)
	}
}

// mustJSON renders a tool argument map.
func mustJSON(value map[string]any) string {
	encoded, err := json.Marshal(value)
	if err != nil {
		return "{}"
	}
	return string(encoded)
}

// exitCodeFrom reads the rendered exit marker.
func exitCodeFrom(text string) *int {
	marker := "[exit code: "
	index := strings.LastIndex(text, marker)
	if index < 0 {
		return nil
	}
	rest := text[index+len(marker):]
	end := strings.Index(rest, "]")
	if end < 0 {
		return nil
	}
	code := 0
	digits := strings.TrimSpace(rest[:end])
	if digits == "" {
		return nil
	}
	for _, char := range digits {
		if char < '0' || char > '9' {
			return nil
		}
		code = code*10 + int(char-'0')
	}
	return &code
}

// deniedFrom reads the sandbox denial marker.
func deniedFrom(text string) *bool {
	denied := strings.Contains(text, "file access denied under")
	return &denied
}
