//go:build windows

package winsandbox

// Bindings for the Win32 calls x/sys does not expose, plus the helpers that keep
// memory ownership and error reporting straight.
//
// Two rules run through this file:
//
//   - `LazyProc.Call` already returns THIS call's last-error as its third result.
//     That value is captured at the call boundary, so it is what a failure reports.
//     Calling `GetLastError` again afterwards would read the thread's current error,
//     which any intervening call may have overwritten.
//   - Memory has exactly one owner, and the owner is decided by WHO ALLOCATED IT.
//     Windows-allocated blocks — a security descriptor, an ACL from
//     SetEntriesInAclW, a SID from ConvertStringSidToSid — are freed with
//     LocalFree. An ACL that lives in a Go slice is NOT: LocalFree on Go memory is
//     heap corruption, so the arity is carried in the type rather than remembered
//     at each call site.
//
// Symbol names come from the reference's own binding table
// (`sandbox-windows-acl/src/ffi.ts`): `CreateRestrictedToken` has no `W` suffix (it
// takes no string), while `SetNamedSecurityInfoW` and `SetEntriesInAclW` do. A
// compile proves the declaration's shape; only a call proves the ABI.

import (
	"fmt"
	"strings"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	advapi32 = windows.NewLazySystemDLL("advapi32.dll")

	procCreateRestrictedToken = advapi32.NewProc("CreateRestrictedToken")
	procSetNamedSecurityInfoW = advapi32.NewProc("SetNamedSecurityInfoW")
	procGetNamedSecurityInfoW = advapi32.NewProc("GetNamedSecurityInfoW")
	procSetEntriesInAclW      = advapi32.NewProc("SetEntriesInAclW")
	procInitializeAcl         = advapi32.NewProc("InitializeAcl")
	procAddMandatoryAce       = advapi32.NewProc("AddMandatoryAce")
	procEqualSid              = advapi32.NewProc("EqualSid")
)

// win32Error is a failed call: the API, the code Windows reported FOR THAT CALL, and
// the context this package was working in.
type win32Error struct {
	API   string
	Code  uint32
	Extra string
}

func (e *win32Error) Error() string {
	text := fmt.Sprintf("%s failed with Win32 error %d", e.API, e.Code)
	if e.Extra != "" {
		text += " (" + e.Extra + ")"
	}
	return text
}

// failedCall turns a Call's captured errno into an error.
func failedCall(api string, lastErr error, extra string) error {
	var code uint32
	if lastErr != nil {
		if errno, ok := lastErr.(windows.Errno); ok {
			code = uint32(errno)
		}
	}
	return &win32Error{API: api, Code: code, Extra: extra}
}

// checkStatus applies the "returns a Win32 error code" contract, which
// SetNamedSecurityInfoW, GetNamedSecurityInfoW and SetEntriesInAclW all use: the
// return value IS the verdict, so 0 is success and errno is irrelevant.
func checkStatus(status uintptr, api, extra string) error {
	if uint32(status) == 0 {
		return nil
	}
	return &win32Error{API: api, Code: uint32(status), Extra: extra}
}

// winAllocated is an ACL whose bytes Windows owns. The zero value owns nothing.
//
// The distinction is not cosmetic: an ACL built in a Go slice must never reach
// LocalFree, and an ACL from SetEntriesInAclW must never be released by the
// collector. Carrying it in the type is what keeps the two apart at every call site.
type winAllocated struct {
	acl *windows.ACL
}

// release frees a Windows-allocated ACL. It is a no-op on the zero value.
func (a winAllocated) release() {
	if a.acl != nil {
		_, _ = windows.LocalFree(windows.Handle(unsafe.Pointer(a.acl)))
	}
}

// goAllocated is an ACL whose bytes live in a Go slice the caller keeps alive.
//
// It must NOT be freed: SetNamedSecurityInfoW copies the ACL before returning, so
// the slice is simply dropped afterwards.
type goAllocated struct {
	acl    *windows.ACL
	buffer []byte
}

// setEntriesInAcl merges explicit entries into an existing ACL.
//
// oldACL is the MERGE BASE, not a replacement target: every entry it carries that the
// new entries do not name survives into the result. Passing nil builds an ACL from
// nothing and discards whatever the directory already had — correct only for a
// directory whose DACL really is null.
func setEntriesInAcl(entries []windows.EXPLICIT_ACCESS, oldACL *windows.ACL) (winAllocated, error) {
	if len(entries) == 0 {
		return winAllocated{}, fmt.Errorf("SetEntriesInAclW needs at least one entry")
	}
	var merged *windows.ACL
	status, _, _ := procSetEntriesInAclW.Call(
		uintptr(len(entries)),
		uintptr(pointerOf(&entries[0])),
		uintptr(pointerOf(oldACL)),
		uintptr(pointerOf(&merged)),
	)
	if err := checkStatus(status, "SetEntriesInAclW", ""); err != nil {
		return winAllocated{}, err
	}
	if merged == nil {
		return winAllocated{}, fmt.Errorf("SetEntriesInAclW returned a null ACL")
	}
	return winAllocated{acl: merged}, nil
}

// initializeAcl lays out an empty revision-2 ACL inside a Go-owned buffer.
func initializeAcl(buffer []byte, revision uint32) (goAllocated, error) {
	if len(buffer) == 0 {
		return goAllocated{}, fmt.Errorf("InitializeAcl needs a buffer")
	}
	acl := (*windows.ACL)(unsafe.Pointer(&buffer[0]))
	ok, _, lastErr := procInitializeAcl.Call(
		uintptr(unsafe.Pointer(acl)),
		uintptr(len(buffer)),
		uintptr(revision),
	)
	if ok == 0 {
		return goAllocated{}, failedCall("InitializeAcl", lastErr, "")
	}
	return goAllocated{acl: acl, buffer: buffer}, nil
}

// addMandatoryAce appends the Low integrity label ACE.
func addMandatoryAce(acl *windows.ACL, revision, aceFlags, labelFlags uint32, sid *windows.SID) error {
	ok, _, lastErr := procAddMandatoryAce.Call(
		uintptr(unsafe.Pointer(acl)),
		uintptr(revision),
		uintptr(aceFlags),
		uintptr(labelFlags),
		uintptr(unsafe.Pointer(sid)),
	)
	if ok == 0 {
		return failedCall("AddMandatoryAce", lastErr, "")
	}
	return nil
}

// setNamedSecurityInfo applies a DACL and an optional label to one object.
func setNamedSecurityInfo(path string, info uint32, dacl, label *windows.ACL) error {
	pathPtr, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return err
	}
	var labelPtr uintptr
	if label != nil {
		labelPtr = uintptr(unsafe.Pointer(label))
	}
	status, _, _ := procSetNamedSecurityInfoW.Call(
		uintptr(unsafe.Pointer(pathPtr)),
		uintptr(windows.SE_FILE_OBJECT),
		uintptr(info),
		0, 0,
		uintptr(unsafe.Pointer(dacl)),
		labelPtr,
	)
	return checkStatus(status, "SetNamedSecurityInfoW", path)
}

// securityState is one object's security state, as read.
type securityState struct {
	// dacl is the object's DACL. present reports whether the descriptor carries one
	// at all, which is different from carrying a NULL DACL: an absent DACL means the
	// object inherits, while a NULL DACL grants everyone everything. The merge base
	// is the pointer; the flag is what a caller may report.
	dacl        *windows.ACL
	daclPresent bool
	// sacl is the integrity label, when the object has one.
	sacl        *windows.ACL
	saclPresent bool
	// descriptor owns every pointer above. It is released exactly once.
	descriptor *windows.SECURITY_DESCRIPTOR
}

// release frees the descriptor, and with it the DACL and label inside it.
func (s securityState) release() {
	if s.descriptor != nil {
		_, _ = windows.LocalFree(windows.Handle(unsafe.Pointer(s.descriptor)))
	}
}

// readSecurityState reads one object's descriptor and extracts its DACL and label.
//
// GetNamedSecurityInfoW's output parameters are, in order: owner SID, group SID,
// DACL, label, descriptor. Reading only the descriptor is the mistake that makes a
// merge pass a nil ACL: the DACL pointer is the THIRD output, and the descriptor that
// owns it is the LAST.
func readSecurityState(path string, info uint32) (securityState, error) {
	pathPtr, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return securityState{}, err
	}
	var owner, group, dacl, sacl *byte
	var descriptor *windows.SECURITY_DESCRIPTOR
	status, _, _ := procGetNamedSecurityInfoW.Call(
		uintptr(unsafe.Pointer(pathPtr)),
		uintptr(windows.SE_FILE_OBJECT),
		uintptr(info),
		uintptr(unsafe.Pointer(&owner)),
		uintptr(unsafe.Pointer(&group)),
		uintptr(unsafe.Pointer(&dacl)),
		uintptr(unsafe.Pointer(&sacl)),
		uintptr(unsafe.Pointer(&descriptor)),
	)
	if err := checkStatus(status, "GetNamedSecurityInfoW", path); err != nil {
		return securityState{}, err
	}
	// A success that hands back no descriptor owns nothing.
	if descriptor == nil {
		return securityState{}, fmt.Errorf("GetNamedSecurityInfoW returned a null descriptor for %s", path)
	}
	state := securityState{descriptor: descriptor}
	state.dacl = (*windows.ACL)(unsafe.Pointer(dacl))
	state.daclPresent = dacl != nil
	state.sacl = (*windows.ACL)(unsafe.Pointer(sacl))
	state.saclPresent = sacl != nil
	return state, nil
}

// sidMatches compares two SIDs through EqualSid, which handles equivalent spellings.
func sidMatches(left, right *windows.SID) bool {
	if left == nil || right == nil {
		return false
	}
	equal, _, _ := procEqualSid.Call(
		uintptr(unsafe.Pointer(left)),
		uintptr(unsafe.Pointer(right)),
	)
	return equal != 0
}

// describeSids renders each restricting SID for an error message.
//
// A nil Sid and an empty one both reach Windows as an invalid value, and they look identical from the
// outside, so the length is printed beside the string.
func describeSids(sids []windows.SIDAndAttributes) string {
	parts := make([]string, 0, len(sids))
	for _, entry := range sids {
		text := "<nil>"
		length := 0
		if entry.Sid != nil {
			text = entry.Sid.String()
			length = int(entry.Sid.Len())
		}
		parts = append(parts, fmt.Sprintf("%s(len=%d,attr=%#x)", text, length, entry.Attributes))
	}
	return "[" + strings.Join(parts, " ") + "]"
}

// pointerOf renders a typed pointer as the uintptr a LazyProc.Call takes. A nil
// pointer stays 0, which the API reads as NULL.
func pointerOf[T any](value *T) uintptr {
	return uintptr(unsafe.Pointer(value))
}

// createRestrictedToken wraps the call with its BOOL contract.
func createRestrictedToken(
	existingToken windows.Token,
	flags uint32,
	restricting []windows.SIDAndAttributes,
) (windows.Token, error) {
	var restrictingPtr *windows.SIDAndAttributes
	if len(restricting) > 0 {
		restrictingPtr = &restricting[0]
	}
	var newToken windows.Token
	ok, _, lastErr := procCreateRestrictedToken.Call(
		uintptr(existingToken),
		uintptr(flags),
		0, 0, // no SIDs disabled
		0, 0, // no privileges deleted
		uintptr(len(restricting)), pointerOf(restrictingPtr),
		pointerOf(&newToken),
	)
	if ok == 0 {
		// The SIDs themselves, not just their count: ERROR_INVALID_SID names the class of the
		// problem and the members name which entry carries it. Without them the only way to find the
		// offending SID was to bisect on a Windows runner, one thirteen-minute round at a time.
		return 0, failedCall("CreateRestrictedToken", lastErr,
			fmt.Sprintf("restricting SIDs: %d %s", len(restricting), describeSids(restricting)))
	}
	return newToken, nil
}
