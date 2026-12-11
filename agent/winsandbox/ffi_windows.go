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
	record := func(name string, err error) bool {
		if err != nil {
			result.Failures = append(result.Failures, name+": "+err.Error())
			return false
		}
		return true
	}
	result.TokenRoundTrip = record("token round trip", probeTokenRoundTrip())
	result.JobObject = record("job object", probeJobObject())
	result.IntegrityLevel = record("integrity level", probeIntegrityLevel())
	return result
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
	return lowerToLowIntegrity(duplicate)
}
