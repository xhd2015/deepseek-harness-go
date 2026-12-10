package winsandbox

import (
	"strings"
	"testing"
)

// TestWorkspaceWriteSidIsDeterministic pins the property the cross-session
// grant cache depends on: one workspace, one SID, forever.
func TestWorkspaceWriteSidIsDeterministic(t *testing.T) {
	first := WorkspaceWriteSid(`C:\work\repo`)
	second := WorkspaceWriteSid(`C:\work\repo`)
	if first != second {
		t.Fatalf("the same workspace derived %q then %q", first, second)
	}
	if other := WorkspaceWriteSid(`C:\work\other`); other == first {
		t.Fatalf("two workspaces derived the same SID %q", first)
	}
	if !strings.HasPrefix(first, "S-1-4-") {
		t.Fatalf("SID %q is not in the capability shape", first)
	}
	// Two subauthorities: no temp domain suffix.
	if strings.Count(first, "-") != 4 {
		t.Fatalf("SID %q does not have exactly two subauthorities", first)
	}
}

// TestTempWriteSidIsDistinctFromWorkspace pins the domain separation. If a temp
// SID could equal a workspace SID, one session's temp directory would be
// writable by another session's token.
func TestTempWriteSidIsDistinctFromWorkspace(t *testing.T) {
	// The same path used as a workspace and as a temp root must still derive
	// different SIDs.
	path := `C:\work\dir`
	workspace := WorkspaceWriteSid(path)
	temp := TempWriteSid(path)
	if workspace == temp {
		t.Fatalf("the same path derived one SID for both capabilities: %q", workspace)
	}
	// A temp SID carries the third subauthority.
	if !strings.HasSuffix(temp, "-1") {
		t.Fatalf("temp SID %q has no domain suffix", temp)
	}
	if strings.Count(temp, "-") != 5 {
		t.Fatalf("temp SID %q does not have three subauthorities", temp)
	}
}

// TestSidSubauthoritiesStayInRange keeps every derived SID inside the range
// Windows accepts for a capability SID.
func TestSidSubauthoritiesStayInRange(t *testing.T) {
	paths := []string{
		`C:\work\repo`,
		`C:\`,
		``,
		`C:\a very long path\with spaces\and-中文-unicode`,
		`\\server\share\repo`,
	}
	const max = 1<<30 - 1
	for _, path := range paths {
		for _, sid := range []string{WorkspaceWriteSid(path), TempWriteSid(path)} {
			parts := strings.Split(strings.TrimPrefix(sid, "S-1-4-"), "-")
			if len(parts) < 2 {
				t.Fatalf("SID %q has fewer than two subauthorities", sid)
			}
			for _, part := range parts[:2] {
				var value int64
				for _, char := range part {
					value = value*10 + int64(char-'0')
					if value > max {
						t.Fatalf("SID %q has a subauthority out of range", sid)
					}
				}
				if value == 0 {
					t.Fatalf("SID %q has a zero subauthority", sid)
				}
			}
		}
	}
}

// TestTempRootInsideWorkspace pins the pre-grant refusal that keeps the two
// capabilities distinct.
func TestTempRootInsideWorkspace(t *testing.T) {
	cases := []struct {
		name      string
		workspace string
		temp      string
		want      bool
	}{
		{"a temp root inside the workspace is refused", `C:\work\repo`, `C:\work\repo\tmp`, true},
		{"a sibling temp root is fine", `C:\work\repo`, `C:\work\tmp`, false},
		{"the same directory is refused", `C:\work\repo`, `C:\work\repo`, true},
		{"case does not matter on Windows", `C:\Work\Repo`, `c:\work\repo\tmp`, true},
		{"a separator prefix is not containment", `C:\work\repo`, `C:\work\repo-other`, false},
		{"a forward-slash spelling is normalized", `C:\work\repo`, `C:/work/repo/tmp`, true},
		{"an unrelated drive is fine", `C:\work\repo`, `D:\tmp`, false},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			if got := TempRootInsideWorkspace(test.workspace, test.temp); got != test.want {
				t.Fatalf("TempRootInsideWorkspace(%q, %q) = %v, want %v",
					test.workspace, test.temp, got, test.want)
			}
		})
	}
}

// TestClassifyDenial pins the denial dialect and the zero-exit exception.
func TestClassifyDenial(t *testing.T) {
	cases := []struct {
		name     string
		exitCode int
		stderr   string
		want     Verdict
	}{
		{
			name:     "a denied .NET write is a denial",
			exitCode: 1,
			stderr:   "Set-Content : Access to the path 'C:\\escape.txt' is denied.",
			want:     Verdict{Mode: "workspace-write", Denied: true, Enforcement: "partial"},
		},
		{
			name:     "a denied cmd write is a denial",
			exitCode: 1,
			stderr:   "Access is denied.",
			want:     Verdict{Mode: "workspace-write", Denied: true, Enforcement: "partial"},
		},
		{
			name:     "a caught denial with a zero exit is not a denial fact",
			exitCode: 0,
			stderr:   "Access to the path 'C:\\escape.txt' is denied.",
			want:     Verdict{Mode: "workspace-write", Enforcement: "partial"},
		},
		{
			name:     "an unrelated failure is not a denial",
			exitCode: 1,
			stderr:   "The term 'nope' is not recognized.",
			want:     Verdict{Mode: "workspace-write", Enforcement: "partial"},
		},
		{
			name:     "a clean exit is neither",
			exitCode: 0,
			stderr:   "",
			want:     Verdict{Mode: "workspace-write", Enforcement: "partial"},
		},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			got := Classify("workspace-write", test.exitCode, test.stderr)
			if got != test.want {
				t.Fatalf("Classify = %+v, want %+v", got, test.want)
			}
		})
	}
}

// TestClassifyRunnerFailureOutranksDenial pins the fail-closed verdict: a
// broken runner means the command did not run, and it must not be reported as a
// policy denial the model should work around.
func TestClassifyRunnerFailureOutranksDenial(t *testing.T) {
	verdict := Classify("workspace-write", 127,
		"windows-acl-run: CreateRestrictedToken failed: Access is denied.")
	if !verdict.RunnerFailed {
		t.Fatalf("verdict = %+v, want RunnerFailed", verdict)
	}
	// The denial text is present in the same line, but the runner verdict wins.
	if verdict.Denied {
		t.Fatalf("a runner failure was also reported as a denial: %+v", verdict)
	}
}

// TestClassifyRunnerFailureNeedsTheExitCode pins the exit gate: a confined
// command that merely prints the signature is not a broken runner.
func TestClassifyRunnerFailureNeedsTheExitCode(t *testing.T) {
	verdict := Classify("workspace-write", 0, "windows-acl-run: this is just output")
	if verdict.RunnerFailed {
		t.Fatalf("a zero exit was classified as a runner failure: %+v", verdict)
	}
	// And a non-zero exit with the signature IS one.
	if got := Classify("workspace-write", 1, "windows-acl-run: broken"); !got.RunnerFailed {
		t.Fatalf("a matching signature with a non-zero exit was not classified: %+v", got)
	}
}
