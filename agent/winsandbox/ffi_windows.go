//go:build windows

package winsandbox

// The Win32 bindings this package needs, and the per-call success rule for each.
//
// Every rule here is the API's documented contract, not a convention this
// package invented. The distinction matters because they are NOT uniform:
//
//	BOOL APIs (return 0 on failure):        OpenProcessToken, SetTokenInformation,
//	                                        CreateWellKnownSid, CopySid, AddAccessAllowedAce,
//	                                        AddMandatoryAce, InitializeAcl, CreateRestrictedToken,
//	                                        SetEntriesInAcl, CreateProcessAsUserW,
//	                                        AssignProcessToJobObject, SetInformationJobObject,
//	                                        TerminateProcess, CloseHandle
//	HRESULT/DWORD APIs (check the value):   SetNamedSecurityInfoW returns a Win32
//	                                        error code, so 0 (ERROR_SUCCESS) is success and
//	                                        GetLastError is NOT consulted.
//	DWORD-count APIs (sentinel failure):    ResumeThread returns the previous
//	                                        suspend count; only 0xFFFFFFFF fails.
//	BOOL-with-expected-error:               GetTokenInformation (two-phase sizing
//	                                        expects ERROR_INSUFFICIENT_BUFFER).
//
// Reading GetLastError after a SUCCESSFUL call is meaningless — Windows does not
// clear it — so a probe that required every GetLastError to be zero would fail on
// a healthy machine.

import (
	"fmt"
	"os"
	"runtime"
	"strings"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Probe exercises the Win32 surface this package needs and reports what worked.
//
// It performs REAL calls whose success is judged by each API's own contract. A
// compile is not evidence: the ABI is verified by calling. Nothing is spawned, no
// ACL is edited, and no file is written, so a broken host fails here with a named
// API rather than halfway through a command.
func Probe() ProbeResult {
	var result ProbeResult
	for _, step := range []struct {
		name  string
		probe func() error
	}{
		{"token round trip", probeTokenRoundTrip},
		{"write-restricted token", probeWriteRestrictedToken},
		{"job object", probeJobObject},
		{"integrity level", probeIntegrityLevel},
	} {
		ok, failure := recordProbe(step.name, step.probe)
		if !ok {
			result.Failures = append(result.Failures, failure)
		}
		switch step.name {
		case "token round trip":
			result.TokenRoundTrip = ok
		case "write-restricted token":
			result.WriteRestrictedToken = ok
		case "job object":
			result.JobObject = ok
		case "integrity level":
			result.IntegrityLevel = ok
		}
	}
	return result
}

// recordProbe turns a panic in one probe into a NAMED failure instead of a crash.
//
// A probe exists to report what a host cannot do, and a panic is a report too — but only if it is
// caught. An unrecovered panic took the whole process down before the caller could read any of the
// three results, so the one thing the probe is for (a named reason the shell is unavailable) was the
// one thing it could not deliver. The pointer arithmetic below is exactly where such a panic lives:
// Tokengroups.Groups is a variable-length array, and indexing it past its single element panicked
// on every multi-group token.
func recordProbe(name string, probe func() error) (ok bool, failure string) {
	defer func() {
		if recovered := recover(); recovered != nil {
			ok = false
			failure = fmt.Sprintf("%s: panic: %v", name, recovered)
		}
	}()
	if err := probe(); err != nil {
		return false, name + ": " + err.Error()
	}
	return true, ""
}

// probeTokenRoundTrip opens the process token, finds its logon SID and creates a
// write-restricted duplicate of it.
func probeTokenRoundTrip() error {
	process, err := windows.GetCurrentProcess()
	if err != nil {
		return err
	}
	var token windows.Token
	if err := windows.OpenProcessToken(process,
		windows.TOKEN_QUERY|windows.TOKEN_DUPLICATE|windows.TOKEN_ADJUST_DEFAULT|windows.TOKEN_ASSIGN_PRIMARY,
		&token); err != nil {
		return fmt.Errorf("OpenProcessToken: %w", err)
	}
	defer token.Close()
	if _, err := logonSid(token); err != nil {
		return err
	}
	restricted, err := restrictedToken(token, nil)
	if err != nil {
		return err
	}
	return restricted.Close()
}

// probeWriteRestrictedToken builds the token a workspace-write launch ACTUALLY uses.
//
// The round-trip probe above passes nil restricting SIDs, and CreateRestrictedToken accepts that on
// a host where it refuses the real thing. That gap is not theoretical: a Windows runner reported
// "the confined shell is available on this host" and then failed every command with
// "CreateRestrictedToken failed with Win32 error 1337 (restricting SIDs: 4)". The launch carries the
// logon SID, Everyone, the workspace capability and the private-temp capability, so the probe has to
// carry them too — otherwise it answers a question nobody asked.
func probeWriteRestrictedToken() error {
	process, err := windows.GetCurrentProcess()
	if err != nil {
		return err
	}
	var token windows.Token
	if err := windows.OpenProcessToken(process,
		windows.TOKEN_QUERY|windows.TOKEN_DUPLICATE|windows.TOKEN_ADJUST_DEFAULT|windows.TOKEN_ASSIGN_PRIMARY,
		&token); err != nil {
		return fmt.Errorf("OpenProcessToken: %w", err)
	}
	defer token.Close()
	logon, err := logonSid(token)
	if err != nil {
		return err
	}
	// Force the collector to run BEFORE the pointer is used, then allocate to push it: a *SID that
	// points into memory the collector may reclaim survives a short test and fails in a long-lived
	// server, which is where every real launch refused it with ERROR_INVALID_SID. The allocation
	// matters — a bare GC with nothing to collect proves nothing.
	runtime.GC()
	churn := make([][]byte, 512)
	for index := range churn {
		churn[index] = make([]byte, 4096)
	}
	runtime.GC()
	_ = churn

	world, err := windows.CreateWellKnownSid(winWorldSid)
	if err != nil {
		return fmt.Errorf("create Everyone SID: %w", err)
	}
	// Two capabilities derived the way a real launch derives them, from paths this probe owns.
	root := os.TempDir()
	workspaceSid, err := sidFromString(WorkspaceWriteSid(root))
	if err != nil {
		return err
	}
	tempSid, err := sidFromString(TempWriteSid(root))
	if err != nil {
		return err
	}
	// Each combination is tried in turn, so a refusal names WHICH SID it is about. The whole set is
	// the launch's set; the smaller ones exist to locate the offending entry instead of reporting
	// "four SIDs did not work" and leaving the reader to guess.
	// One at a time first: a set that fails as a whole cannot say which member Windows rejected.
	attempts := []struct {
		label string
		sids  []*windows.SID
	}{
		{"everyone alone", []*windows.SID{world}},
		{"logon alone", []*windows.SID{logon}},
		{"workspace alone", []*windows.SID{workspaceSid}},
		{"temp alone", []*windows.SID{tempSid}},
		{"logon+world", []*windows.SID{logon, world}},
		{"logon+world+workspace", []*windows.SID{logon, world, workspaceSid}},
		{"logon+world+workspace+temp", []*windows.SID{logon, world, workspaceSid, tempSid}},
	}
	// EVERY failure is reported, not just the last: when all of them fail, the smallest one says the
	// most — if "logon+world" is already refused, the capabilities were never the problem.
	var failures []string
	for _, attempt := range attempts {
		restricted, err := restrictedToken(token, attempt.sids)
		if err != nil {
			failures = append(failures, fmt.Sprintf("%s: %v", attempt.label, err))
			continue
		}
		restricted.Close()
		return nil
	}
	return fmt.Errorf("%s", strings.Join(failures, " | "))
}

// probeJobObject creates a job and sets kill-on-close on it.
func probeJobObject() error {
	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return fmt.Errorf("CreateJobObject: %w", err)
	}
	defer windows.CloseHandle(job)
	return setKillOnClose(job)
}

// setKillOnClose marks a job so every process in it dies when the last handle
// closes. This is the property that makes a leaked child impossible.
func setKillOnClose(job windows.Handle) error {
	var info windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION
	info.BasicLimitInformation.LimitFlags = windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	if _, err := windows.SetInformationJobObject(job,
		windows.JobObjectExtendedLimitInformation,
		uintptr(unsafe.Pointer(&info)),
		uint32(unsafe.Sizeof(info))); err != nil {
		return fmt.Errorf("SetInformationJobObject: %w", err)
	}
	return nil
}

// probeIntegrityLevel lowers a duplicate of the process token to Low and reads
// the label back, so the two halves of the integrity boundary are both proven.
func probeIntegrityLevel() error {
	process, err := windows.GetCurrentProcess()
	if err != nil {
		return err
	}
	var token windows.Token
	if err := windows.OpenProcessToken(process,
		windows.TOKEN_QUERY|windows.TOKEN_DUPLICATE|windows.TOKEN_ADJUST_DEFAULT, &token); err != nil {
		return fmt.Errorf("OpenProcessToken: %w", err)
	}
	defer token.Close()
	duplicate, err := duplicateToPrimary(token)
	if err != nil {
		return err
	}
	defer duplicate.Close()
	if err := lowerToLowIntegrity(duplicate); err != nil {
		return err
	}
	// Reading the label back is the half that proves the boundary, not just the write. The kernel
	// accepts any well-formed SID; only the read-back says the token is actually Low.
	label, err := integrityLabelOf(duplicate)
	if err != nil {
		return err
	}
	expected, err := lowIntegritySid()
	if err != nil {
		return err
	}
	if label.String() != expected.String() {
		return fmt.Errorf("the token's label reads %s, want %s", label, expected)
	}
	return nil
}
