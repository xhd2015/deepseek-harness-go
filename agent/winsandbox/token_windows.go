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
	"unsafe"

	"golang.org/x/sys/windows"
)

// logonSid finds and copies the token's logon session SID (S-1-5-5-x-y), which
// carries SE_GROUP_LOGON_ID.
//
// The restricted token needs it for WinSta0/desktop and other per-logon objects. A
// token with no logon SID cannot be restricted safely, so that is an error rather
// than a skipped group.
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
		buffer := make([]byte, length)
		copyTarget := (*windows.SID)(unsafe.Pointer(&buffer[0]))
		if err := windows.CopySid(uint32(length), copyTarget, source); err != nil {
			return nil, fmt.Errorf("CopySid: %w", err)
		}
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
	// TOKEN_MANDATORY_LABEL is one SID_AND_ATTRIBUTES followed by the SID.
	size := unsafe.Sizeof(windows.SIDAndAttributes{}) + uintptr(label.Len())
	buffer := make([]byte, size)
	entry := (*windows.SIDAndAttributes)(unsafe.Pointer(&buffer[0]))
	entry.Sid = label
	entry.Attributes = seGroupIntegrity
	if err := windows.SetTokenInformation(token, tokenIntegrityLvl,
		&buffer[0], uint32(len(buffer))); err != nil {
		return fmt.Errorf("SetTokenInformation(TokenIntegrityLevel): %w", err)
	}
	return nil
}
