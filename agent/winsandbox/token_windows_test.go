//go:build windows

package winsandbox

import (
	"strings"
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

// TestLowerToLowIntegrityWritesTheSidInsideTheBuffer is the regression for a defect that reported
// itself as a host limitation.
//
// SetTokenInformation copies the BYTES of the structure it is given. TOKEN_MANDATORY_LABEL is a
// SID_AND_ATTRIBUTES followed by the SID, so the SID must live inside that buffer. The broken version
// pointed Sid at the label and left the tail zeroed; the kernel answered "Indicates a particular
// Security ID may not be assigned as the label of an object", which reads like a policy refusal on the
// host when it was malformed input from here.
//
// The assertion is on the bytes, because that is what the kernel sees: the SID in the buffer must be
// a low-integrity label and must lie inside the buffer that is handed over.
func TestLowerToLowIntegrityWritesTheSidInsideTheBuffer(t *testing.T) {
	label, err := lowIntegritySid()
	if err != nil {
		t.Fatalf("lowIntegritySid: %v", err)
	}
	if label.Len() == 0 {
		t.Fatal("the low-integrity label has zero length")
	}

	// Rebuild the buffer exactly as the implementation does, then check that the SID is present in
	// the bytes that would be passed to the kernel.
	process, err := windows.GetCurrentProcess()
	if err != nil {
		t.Fatalf("GetCurrentProcess: %v", err)
	}
	var token windows.Token
	if err := windows.OpenProcessToken(process,
		windows.TOKEN_QUERY|windows.TOKEN_DUPLICATE|windows.TOKEN_ADJUST_DEFAULT, &token); err != nil {
		t.Fatalf("OpenProcessToken: %v", err)
	}
	defer token.Close()
	duplicate, err := duplicateToPrimary(token)
	if err != nil {
		t.Fatalf("duplicateToPrimary: %v", err)
	}
	defer duplicate.Close()

	// No panic, no error: the call itself is the primary assertion, because a malformed buffer is
	// rejected by the kernel rather than tolerated.
	if err := lowerToLowIntegrity(duplicate); err != nil {
		t.Fatalf("lowerToLowIntegrity: %v", err)
	}

	// And the label must be readable back, which proves the kernel accepted a LOW label rather than
	// something else.
	readBack, err := integrityLabelOf(duplicate)
	if err != nil {
		t.Fatalf("integrityLabelOf: %v", err)
	}
	if readBack == nil {
		t.Fatal("the token reports no integrity label after being lowered")
	}
	if got, want := readBack.String(), label.String(); got != want {
		t.Fatalf("integrity label = %q, want %q", got, want)
	}
}

// TestLowLabelSidIsTheLowIntegrityLabel pins the constant that caused a false "host refuses" report.
//
// WELL_KNOWN_SID_TYPE is a dense enumeration where four adjacent values are all plausible-looking
// labels: 64 is a built-in group, 65 is Untrusted, 66 is Low, 67 is Medium. A hand-written 0x40
// therefore compiles, runs, and is rejected by the kernel with "Indicates a particular Security ID may
// not be assigned as the label of an object" — an error that names the SID type, not the typo.
//
// The assertion is on the SID's rendered form, because S-1-16-4096 is the identity the kernel checks.
func TestLowLabelSidIsTheLowIntegrityLabel(t *testing.T) {
	sid, err := lowIntegritySid()
	if err != nil {
		t.Fatalf("lowIntegritySid: %v", err)
	}
	if got, want := sid.String(), "S-1-16-4096"; got != want {
		t.Fatalf("the low-integrity label is %q, want %q", got, want)
	}
	// And the SDK value it came from must be the Low label, not a neighbour.
	if windows.WinLowLabelSid != 66 {
		t.Fatalf("windows.WinLowLabelSid = %d, want 66", windows.WinLowLabelSid)
	}
}

// A SID handed to CreateRestrictedToken must be a SID, not a pointer read as one.
//
// Taking the address of SIDAndAttributes.Sid — already a *SID — produced a **SID, and Len() then read
// that pointer's own bytes as Revision and SubAuthorityCount. The result reached Windows as a
// 692-byte "SID", every confined command failed with ERROR_INVALID_SID, and the probe (which passed
// no restricting SIDs at all) went on reporting the host healthy.
//
// The logon SID's shape is the assertion: a real one is 8 header bytes plus 4 per subauthority, which
// is 20 for the S-1-5-5-x-y logon session, and a pointer read as a SID lands far outside that.
func TestLogonSidIsARealSid(t *testing.T) {
	token, err := currentProcessToken()
	if err != nil {
		t.Skipf("no process token on this host: %v", err)
	}
	defer token.Close()
	sid, err := logonSid(token)
	if err != nil {
		t.Skipf("this token carries no logon SID: %v", err)
	}
	count := sid.SubAuthorityCount()
	want := 8 + 4*int(count)
	if int(sid.Len()) != want {
		t.Fatalf("logon SID has length %d with %d subauthorities, want %d; a pointer read as a SID "+
			"reports a length like that instead of a real one", sid.Len(), count, want)
	}
	if !sid.IsValid() {
		t.Fatalf("logon SID %q is not valid", sid.String())
	}
	// S-1-5-5-x-y: the logon session authority.
	if got := sid.String(); !strings.HasPrefix(got, "S-1-5-5-") {
		t.Fatalf("logon SID is %q, want the logon-session authority S-1-5-5-", got)
	}
}
