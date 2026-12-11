//go:build windows

package winsandbox

import (
	"testing"

	"golang.org/x/sys/windows"
)

// TestLogonSidReadsEveryGroup is the regression for a panic that took the whole probe down.
//
// Tokengroups.Groups is a [1]SIDAndAttributes used as the head of a VARIABLE-LENGTH struct, so
// `groups.Groups[i]` panics with "index out of range [1] with length 1" on any token with more than
// one group. Every real Windows logon has several, which is why the first native run of the probe
// crashed instead of reporting anything.
//
// The test asserts the two things that matter: no panic, and a logon SID found. A token with no logon
// SID is a legitimate error (the caller cannot restrict safely), so the report is named rather than
// silent — but a panic on the way there is not acceptable.
func TestLogonSidReadsEveryGroup(t *testing.T) {
	process, err := windows.GetCurrentProcess()
	if err != nil {
		t.Fatalf("GetCurrentProcess: %v", err)
	}
	var token windows.Token
	if err := windows.OpenProcessToken(process, windows.TOKEN_QUERY, &token); err != nil {
		t.Fatalf("OpenProcessToken: %v", err)
	}
	defer token.Close()

	// The panic happened before any error could be returned, so a plain call is the assertion: a
	// regressed implementation takes the test binary down rather than failing a check.
	sid, err := logonSid(token)
	if err != nil {
		t.Fatalf("logonSid: %v", err)
	}
	if sid == nil {
		t.Fatal("logonSid returned no SID and no error")
	}
	if got := sid.String(); got == "" {
		t.Fatal("the logon SID rendered as an empty string")
	} else {
		t.Logf("logon SID: %s", got)
	}
}

// TestProbeReportsInsteadOfCrashing pins the recovery: whatever a host does, Probe must return a
// result the caller can read.
func TestProbeReportsInsteadOfCrashing(t *testing.T) {
	result := Probe()
	if result.OK() {
		return
	}
	// A failure must name every step that failed, so an operator has an API to look at.
	if len(result.Failures) == 0 {
		t.Fatal("Probe reported failure with no named reason")
	}
	for _, failure := range result.Failures {
		t.Logf("probe failure: %s", failure)
	}
}
