package agent

import (
	"strings"
	"testing"
)

// TestPwshArgv pins the exact argv the executor spawns.
//
// The command must be the last element, unmodified, and the encoding preamble
// must be on line 1 of that same element: splitting it into separate argv
// entries would let PowerShell treat trailing text as a separate statement
// outside the caller's error-line accounting.
func TestPwshArgv(t *testing.T) {
	argv := pwshArgv(`C:\Program Files\PowerShell\7\pwsh.exe`, "Get-ChildItem C:\\work")
	want := []string{
		`C:\Program Files\PowerShell\7\pwsh.exe`,
		"-NoLogo",
		"-NoProfile",
		"-NonInteractive",
		"-Command",
		pwshEncodingPreamble + "Get-ChildItem C:\\work",
	}
	if len(argv) != len(want) {
		t.Fatalf("got %d argv entries %v, want %d", len(argv), argv, len(want))
	}
	for index := range want {
		if argv[index] != want[index] {
			t.Errorf("argv[%d] = %q, want %q", index, argv[index], want[index])
		}
	}
	// The command text appears exactly once and unescaped, so a path with a
	// space reaches PowerShell as written.
	if strings.Count(argv[len(argv)-1], "Get-ChildItem C:\\work") != 1 {
		t.Fatalf("the command text was rewritten: %q", argv[len(argv)-1])
	}
}

// TestPwshPreambleStaysOnTheFirstLine keeps PowerShell's error line numbers
// aligned with the caller's command: a newline before the command text would
// shift every reported line by one.
func TestPwshPreambleStaysOnTheFirstLine(t *testing.T) {
	argv := pwshArgv("pwsh", "throw 'boom'")
	script := argv[len(argv)-1]
	if !strings.HasPrefix(script, pwshEncodingPreamble) {
		t.Fatalf("the preamble is not at the start of the script: %q", script)
	}
	command := strings.TrimPrefix(script, pwshEncodingPreamble)
	if strings.Contains(command, "\n") {
		t.Fatalf("the preamble introduced a newline before the command: %q", script)
	}
	if command != "throw 'boom'" {
		t.Fatalf("the command was changed to %q", command)
	}
	// Every preamble statement is separated by "; " so the whole prefix is one
	// PowerShell line.
	if !strings.HasSuffix(pwshEncodingPreamble, "; ") {
		t.Fatalf("the preamble does not end with a separator: %q", pwshEncodingPreamble)
	}
}

// TestShellChildEnvironmentScrubsAndOverlays pins the environment layering.
func TestShellChildEnvironmentScrubsAndOverlays(t *testing.T) {
	parent := []string{
		"PATH=/usr/bin",
		"HOME=/home/user",
		"DEEPSEEK_API_KEY=secret-value",
		"GITHUB_TOKEN=ghs-value",
		"SOME_PASSWORD=x",
		"MY_SECRET=y",
		"DSH_HOME=/ambient/dsh",
		"DSH_SESSION_ID=ambient-session",
		"KEEP_ME=yes",
	}
	env := shellChildEnvironment(parent, "/managed/dsh", "session-1", pwshTerminalEnv)
	joined := strings.Join(env, "\n")

	// Survivors: ordinary ambient names.
	for _, want := range []string{"PATH=/usr/bin", "HOME=/home/user", "KEEP_ME=yes"} {
		if !strings.Contains(joined, want) {
			t.Errorf("an ordinary ambient name was dropped: %q", want)
		}
	}
	// Scrubbed: credential-shaped names and every ambient DSH_* value.
	for _, gone := range []string{"secret-value", "ghs-value", "SOME_PASSWORD", "MY_SECRET",
		"DSH_HOME=/ambient/dsh", "DSH_SESSION_ID=ambient-session"} {
		if strings.Contains(joined, gone) {
			t.Errorf("a scrubbed value survived: %q", gone)
		}
	}
	// Overlaid: exactly one DSH_HOME and one DSH_SESSION_ID, with the managed
	// values.
	if strings.Count(joined, "DSH_HOME=") != 1 || !strings.Contains(joined, "DSH_HOME=/managed/dsh") {
		t.Errorf("managed DSH_HOME not applied exactly once:\n%s", joined)
	}
	if !strings.Contains(joined, "DSH_SESSION_ID=session-1") {
		t.Errorf("managed DSH_SESSION_ID missing:\n%s", joined)
	}
	if !strings.Contains(joined, "DSH_SHELL=1") {
		t.Errorf("DSH_SHELL=1 missing:\n%s", joined)
	}
	// Terminal overrides, and no POSIX-only TERM.
	for _, want := range []string{"NO_COLOR=1", "PAGER=cat", "GIT_PAGER=cat"} {
		if !strings.Contains(joined, want) {
			t.Errorf("terminal override missing: %q", want)
		}
	}
	if strings.Contains(joined, "TERM=") {
		t.Errorf("TERM was set; it is a POSIX concept that pwsh does not use")
	}
}

// TestShellChildEnvironmentOmitsEmptyFacts keeps a blank home or session out of
// the child rather than exporting an empty variable a command might read.
func TestShellChildEnvironmentOmitsEmptyFacts(t *testing.T) {
	env := shellChildEnvironment([]string{"PATH=/usr/bin"}, "", "", nil)
	joined := strings.Join(env, "\n")
	if strings.Contains(joined, "DSH_HOME=") {
		t.Errorf("an empty home was exported:\n%s", joined)
	}
	if strings.Contains(joined, "DSH_SESSION_ID=") {
		t.Errorf("an empty session id was exported:\n%s", joined)
	}
}
