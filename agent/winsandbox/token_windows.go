//go:build windows

package winsandbox

// Token construction: the logon SID, the write-restricted duplicate, the token's
// own default DACL, and the Low integrity label.
//
// The restricting-SID lists are the mechanism, and their contents are a contract:
//
//	workspace-write: logon SID, Everyone, workspace capability, [temp capability]
//	read-only:       logon SID, Everyone
//
// Everyone stays in BOTH lists although it grants no write authority: without the
// keep-alive group early DLL initialization dies with 0xC0000142 and CNG crashes
// pwsh with 0xE0434352. The Low label is what denies the writes an Everyone-granted
// object would otherwise allow.
//
// Authenticated Users is absent from both lists. That is deliberate: the WMI
// namespace security check fails without it (0x80041003), so CIM cmdlets are
// unavailable in every confined mode, and the C:\-root tree-creation escape stays
// closed. INTERACTIVE and LOCAL are absent too, which denies writes into the
// Public tree.
//
// The default-DACL edit is the piece that is easy to miss and expensive to
// discover: a restricted token whose default DACL names no restricting SID cannot
// CREW an anonymous pipe, so every piped-stdio grandchild spawn fails with EPERM.
// The merged ACE names a restricting SID, so each new object's own DACL passes the
// restricting pass while object creation stays gated by the parent's DACL.

import (
	"fmt"
	"sync"
	"unsafe"

	"golang.org/x/sys/windows"
)

// logonSid finds and copies the token's logon session SID (S-1-5-5-x-y), which
// carries SE_GROUP_LOGON_ID.
//
// The restricted token needs it for WinSta0/desktop and other per-logon objects. A
// token with no logon SID cannot be restricted safely, so that is an error rather
// than a skipped group.
// sidBufferPins keeps the storage behind every handed-out *windows.SID reachable.
//
// An unsafe pointer into a Go slice is not a reference the collector follows, and a *windows.SID is
// exactly that. Pinning the buffer is what makes the SID's lifetime the process's rather than the
// stack frame's; the blocks are a few dozen bytes and there is one per confined launch.
var sidBufferPins struct {
	mu      sync.Mutex
	buffers [][]byte
}

func pinSidBuffer(buffer []byte) {
	sidBufferPins.mu.Lock()
	sidBufferPins.buffers = append(sidBufferPins.buffers, buffer)
	sidBufferPins.mu.Unlock()
}

func logonSid(token windows.Token) (*windows.SID, error) {
	groups, err := token.GetTokenGroups()
	if err != nil {
		return nil, fmt.Errorf("GetTokenGroups: %w", err)
	}
	// AllGroups, not Groups[i]. Tokengroups.Groups is a [1]SidAndAttributes used as the head of a
	// VARIABLE-LENGTH struct: indexing it past 0 panics with "index out of range [1] with length 1"
	// on any token that carries more than one group, which is every real Windows logon. It went
	// unnoticed because a single-group token happens to fit.
	for _, entry := range groups.AllGroups() {
		// SE_GROUP_LOGON_ID has bit 31 set, so the comparison is on the unsigned value.
		if uint32(entry.Attributes)&uint32(seGroupLogonId) != uint32(seGroupLogonId) {
			continue
		}
		source := (*windows.SID)(unsafe.Pointer(&entry.Sid))
		length := source.Len()
		if length == 0 {
			continue
		}
		// The bytes must outlive this call, and a *windows.SID made from a local slice does not.
		//
		// It did not in practice: a launch passed the pointer to CreateRestrictedToken, Windows read
		// the memory behind it, and refused with ERROR_INVALID_SID — the diagnostic printed that SID
		// as "{len=692,attr=0x0}", a 692-byte struct formatting instead of a 12-byte SID. Short-lived
		// callers (the probe) used it before anything reclaimed the block and never saw it; a server
		// failed every command.
		//
		// The fix is to make the buffer a value the CALLER holds: allocated here, returned alongside
		// the SID, and referenced by the SID pointer for as long as the caller needs it.
		buffer := make([]byte, length)
		copyTarget := (*windows.SID)(unsafe.Pointer(&buffer[0]))
		if err := windows.CopySid(uint32(length), copyTarget, source); err != nil {
			return nil, fmt.Errorf("CopySid: %w", err)
		}
		// Keeping the slice reachable through a package-level pin is what stops the collector from
		// reclaiming a block whose only reference is an unsafe pointer it does not track.
		pinSidBuffer(buffer)
		return copyTarget, nil
	}
	return nil, fmt.Errorf("no logon SID among %d token groups", groups.GroupCount)
}

// duplicateToPrimary duplicates a token into a primary token that can be assigned
// to a process, leaving the caller's own token untouched.
func duplicateToPrimary(token windows.Token) (windows.Token, error) {
	var duplicate windows.Token
	if err := windows.DuplicateTokenEx(token,
		tokenAssignPrimary|tokenDuplicate|tokenQuery|tokenAdjustDefault,
		nil,
		windows.SecurityImpersonation,
		windows.TokenPrimary,
		&duplicate); err != nil {
		return 0, fmt.Errorf("DuplicateTokenEx: %w", err)
	}
	return duplicate, nil
}

// restrictedToken builds the WRITE_RESTRICTED token whose restricting SIDs are the
// caller's capabilities.
func restrictedToken(token windows.Token, restricting []*windows.SID) (windows.Token, error) {
	entries := make([]windows.SIDAndAttributes, 0, len(restricting))
	for _, sid := range restricting {
		entries = append(entries, windows.SIDAndAttributes{Sid: sid, Attributes: 0})
	}
	return createRestrictedToken(token, disableMaxPrivilege|writeRestricted, entries)
}

// grantTokenDefaultDacl extends the token's own default DACL with a full-access ACE
// for one restricting SID.
//
// This is what lets the confined child create its own pipes and files: without it,
// a new object's default DACL names no restricting SID, the write-restricted pass
// refuses to create it, and a piped-stdio grandchild spawn surfaces as EPERM —
// which a caller would misread as the workspace boundary rather than a missing
// default grant.
func grantTokenDefaultDacl(token windows.Token, capability *windows.SID) error {
	// Two-phase read: the size query "fails" with ERROR_INSUFFICIENT_BUFFER by
	// design, so its error is not a failure.
	needed, err := tokenDaclSize(token)
	if err != nil {
		return err
	}
	buffer := make([]byte, needed)
	var returned uint32
	if err := windows.GetTokenInformation(token, tokenDefaultDacl,
		&buffer[0], uint32(len(buffer)), &returned); err != nil {
		return fmt.Errorf("GetTokenInformation(TokenDefaultDacl): %w", err)
	}
	// TOKEN_DEFAULT_DACL { PACL DefaultDacl; } is exactly one pointer. Reading it
	// as a typed pointer keeps the value addressable, so the merge call receives it
	// without a uintptr round trip.
	current := *(*unsafe.Pointer)(unsafe.Pointer(&buffer[0]))
	if current == nil {
		return fmt.Errorf("grantTokenDefaultDacl: the token carries no default DACL to extend")
	}
	entries := []windows.EXPLICIT_ACCESS{{
		AccessPermissions: fileAllAccess,
		AccessMode:        windows.GRANT_ACCESS,
		Inheritance:       0,
		Trustee: windows.TRUSTEE{
			TrusteeForm:  windows.TRUSTEE_IS_SID,
			TrusteeType:  windows.TRUSTEE_IS_WELL_KNOWN_GROUP,
			TrusteeValue: windows.TrusteeValueFromSID(capability),
		},
	}}
	merged, err := setEntriesInAcl(entries, (*windows.ACL)(current))
	if err != nil {
		return fmt.Errorf("merge default DACL: %w", err)
	}
	defer merged.release()
	// SetTokenInformation copies the ACL before returning, so the merged copy is
	// freed immediately after.
	info := make([]byte, unsafe.Sizeof(uintptr(0)))
	*(*uintptr)(unsafe.Pointer(&info[0])) = uintptr(unsafe.Pointer(merged.acl))
	if err := windows.SetTokenInformation(token, tokenDefaultDacl,
		&info[0], uint32(len(info))); err != nil {
		return fmt.Errorf("SetTokenInformation(TokenDefaultDacl): %w", err)
	}
	return nil
}

// tokenDaclSize reads how many bytes the token's default DACL information needs.
func tokenDaclSize(token windows.Token) (int, error) {
	var needed uint32
	err := windows.GetTokenInformation(token, tokenDefaultDacl, nil, 0, &needed)
	// The size query is expected to fail with ERROR_INSUFFICIENT_BUFFER; any other
	// error is a real one.
	if err != nil && needed == 0 {
		return 0, fmt.Errorf("GetTokenInformation(TokenDefaultDacl) size query: %w", err)
	}
	if needed == 0 {
		return 0, fmt.Errorf("GetTokenInformation(TokenDefaultDacl) reported no size")
	}
	return int(needed), nil
}

// lowIntegritySid builds the S-1-16-4096 SID a Low integrity label names.
func lowIntegritySid() (*windows.SID, error) {
	sid, err := windows.CreateWellKnownSid(winLowLabelSid)
	if err != nil {
		return nil, fmt.Errorf("CreateWellKnownSid(WinLowLabelSid): %w", err)
	}
	return sid, nil
}

// lowerToLowIntegrity sets the token's integrity label to Low with NO_WRITE_UP.
//
// The label is what makes the granted directories the ONLY writable ones: the
// kernel's mandatory check denies write-class access to every object not itself
// labelled Low, independently of the ACL.
func lowerToLowIntegrity(token windows.Token) error {
	label, err := lowIntegritySid()
	if err != nil {
		return err
	}
	// TOKEN_MANDATORY_LABEL is one SID_AND_ATTRIBUTES followed by the SID itself, and
	// SetTokenInformation copies the BYTES of that buffer. The SID must therefore live INSIDE the
	// buffer, immediately after the struct.
	//
	// Setting entry.Sid to a pointer and stopping there is a defect that only shows up at runtime:
	// the bytes handed to the kernel are a valid struct whose Sid points outside them, with zeroes
	// where the SID should be, and SetTokenInformation rejects it with "Indicates a particular
	// Security ID may not be assigned as the label of an object."
	headerSize := unsafe.Sizeof(windows.SIDAndAttributes{})
	size := headerSize + uintptr(label.Len())
	buffer := make([]byte, size)
	// The label is copied to the tail of the buffer, where the variable-length field begins.
	labelTarget := (*windows.SID)(unsafe.Pointer(&buffer[headerSize]))
	if err := windows.CopySid(uint32(label.Len()), labelTarget, label); err != nil {
		return fmt.Errorf("CopySid: %w", err)
	}
	entry := (*windows.SIDAndAttributes)(unsafe.Pointer(&buffer[0]))
	entry.Sid = labelTarget
	entry.Attributes = seGroupIntegrity
	if err := windows.SetTokenInformation(token, tokenIntegrityLvl,
		&buffer[0], uint32(len(buffer))); err != nil {
		return fmt.Errorf("SetTokenInformation(TokenIntegrityLevel): %w", err)
	}
	return nil
}

// integrityLabelOf reads the token's mandatory label back.
//
// It exists so the lowering can be PROVEN rather than assumed: SetTokenInformation succeeding only
// means the kernel accepted the structure, and a structure that names some other SID would be
// accepted too. Reading the label back is what distinguishes "the token is Low" from "a write to the
// label succeeded".
func integrityLabelOf(token windows.Token) (*windows.SID, error) {
	var needed uint32
	// The size query fails with insufficient buffer and reports what is needed.
	_ = windows.GetTokenInformation(token, tokenIntegrityLvl, nil, 0, &needed)
	if needed == 0 {
		return nil, fmt.Errorf("GetTokenInformation(TokenIntegrityLevel) reported no size")
	}
	buffer := make([]byte, needed)
	if err := windows.GetTokenInformation(token, tokenIntegrityLvl, &buffer[0], needed, &needed); err != nil {
		return nil, fmt.Errorf("GetTokenInformation(TokenIntegrityLevel): %w", err)
	}
	entry := (*windows.SIDAndAttributes)(unsafe.Pointer(&buffer[0]))
	if entry.Sid == nil {
		return nil, fmt.Errorf("the integrity label names no SID")
	}
	length := entry.Sid.Len()
	if length == 0 {
		return nil, fmt.Errorf("the integrity label SID has zero length")
	}
	result := make([]byte, length)
	target := (*windows.SID)(unsafe.Pointer(&result[0]))
	if err := windows.CopySid(uint32(length), target, entry.Sid); err != nil {
		return nil, fmt.Errorf("CopySid: %w", err)
	}
	return target, nil
}
