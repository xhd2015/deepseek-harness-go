package winsandbox

import "strings"

// Verdict is the settled classification of one confined run.
//
// Denied and RunnerFailed are different facts and must never be collapsed. A
// denial is the sandbox working: the kernel refused a file effect and the
// command's own exit reflects that. A runner failure is the sandbox being broken:
// the command never ran at all, so the model must not read it as a policy
// refusal and must not retry a different way.
type Verdict struct {
	Mode string
	// Denied reports a file effect the kernel refused.
	Denied bool
	// RunnerFailed reports that confinement could not be established or the
	// wrapped process could not be started, so the command did not run.
	RunnerFailed bool
	// Enforcement is "partial" for this backend, always: hard links alias file
	// objects, reads are unconfined, and another AppContainer tool's ACL can make
	// a tree unreadable.
	Enforcement string
}

// denialsignatures is the Windows denial dialect, matched case-insensitively.
//
// It covers the three layers that can produce the message: pwsh/.NET
// ("Access to the path '…' is denied."), cmd ("Access is denied."), and Node's
// errno spellings ("permission denied", "operation not permitted").
var denialSignatures = []string{
	"access is denied",
	"access to the path",
	"permission denied",
	"operation not permitted",
}

// runnerFailureSignature is what the runner prints when it could not confine.
const runnerFailureSignature = "windows-acl-run: "

// Classify decides one settled run's verdict from its exit code and stderr.
//
// A denial requires a non-zero exit AND a matching stderr line: a command that
// catches its own refusal and exits 0 leaves no denial fact, which is the
// behavior the reference `acl.e2e.ts` pins. Runner failure is exit-gated the same
// way, so a confined command that merely PRINTS the signature is not mistaken for
// one whose runner failed.
func Classify(mode string, exitCode int, stderr string) Verdict {
	verdict := Verdict{Mode: mode, Enforcement: "partial"}
	if exitCode == 0 {
		return verdict
	}
	lowered := strings.ToLower(stderr)
	for _, line := range strings.Split(lowered, "\n") {
		if strings.Contains(line, runnerFailureSignature) {
			verdict.RunnerFailed = true
			return verdict
		}
	}
	for _, signature := range denialSignatures {
		if strings.Contains(lowered, signature) {
			verdict.Denied = true
			return verdict
		}
	}
	return verdict
}

// EnforcementPartial is the only value this backend reports.
const EnforcementPartial = "partial"
