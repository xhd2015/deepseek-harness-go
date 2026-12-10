//go:build windows

package winsandbox

import "golang.org/x/sys/windows"

// ACL/token constants, copied value for value from the reference's
// `win32-abi.ts`. Several are easy to get wrong in a way no compiler catches:
//
//   - WRITE_RESTRICTED is 0x8. 0x4 is LUA_TOKEN, a different flag entirely, and
//     passing it would produce a token that is not write-restricted at all.
//   - LABEL_SECURITY_INFORMATION is 0x10. It selects the mandatory integrity
//     label, which lives in the SACL — it is not a generic SACL flag, and
//     confusing it with SACL_SECURITY_INFORMATION (0x80) would ask to write a
//     completely different list.
//   - GRANT_MASK includes DELETE and FILE_DELETE_CHILD. A grant naming only
//     FILE_GENERIC_WRITE gives a capability SID that can write inside the granted
//     root but cannot delete there, so ordinary cleanup inside the workspace
//     fails.
//   - The Low label ACE inherits to subcontainers AND objects. Without that, a
//     child created inside a granted directory carries no label and the mandatory
//     check stops denying writes outside.

const (
	// standardRightsWrite is excluded from the capability grant so a confined
	// child cannot rewrite DACLs or take ownership to escape the allowlist.
	standardRightsWrite = 0x00020000
	// fileGenericWrite is the generic write mask.
	fileGenericWrite = 0x00120116
	// deleteRight is DELETE on the object itself.
	deleteRight = 0x00010000
	// fileDeleteChild is delete authority conferred by a parent directory.
	fileDeleteChild = 0x0040
	// grantMask is what a capability SID is allowed: write, delete, delete child,
	// with the standard rights stripped.
	grantMask = (fileGenericWrite | deleteRight | fileDeleteChild) &^ standardRightsWrite
	// fileAllAccess is used by the token's own default DACL entry, not by a grant.
	fileAllAccess = 0x1F01FF

	// disableMaxPrivilege drops privileges that could lift the restriction.
	disableMaxPrivilege = 0x1
	// luaToken is the limited-user flag — NOT write restriction.
	luaToken = 0x4
	// writeRestricted turns the restricting-SID list into a write gate.
	writeRestricted = 0x8

	// tokenAssignPrimary, tokenDuplicate, tokenQuery, tokenAdjustDefault are the
	// token rights this package opens.
	tokenAssignPrimary = 0x0001
	tokenDuplicate     = 0x0002
	tokenQuery         = 0x0008
	tokenAdjustDefault = 0x0080

	// seGroupLogonId marks the logon session SID among the token's groups.
	seGroupLogonId = 0xC0000000
	// seGroupIntegrity marks the integrity SID in a TOKEN_MANDATORY_LABEL.
	//
	// The value must match SE_GROUP_INTEGRITY, and x/sys exports it; the check below keeps a
	// hand-written number from drifting away from the SDK's.
	seGroupIntegrity = windows.SE_GROUP_INTEGRITY

	// tokenGroups and tokenDefaultDacl are TOKEN_INFORMATION_CLASS values.
	tokenGroups       = 2
	tokenDefaultDacl  = 6
	tokenIntegrityLvl = 25

	// daclSecurityInformation selects the DACL.
	daclSecurityInformation = 0x00000004
	// labelSecurityInformation selects the mandatory integrity label. This is the
	// SACL's label sub-area, not the SACL's audit sub-area.
	labelSecurityInformation = 0x00000010

	// systemMandatoryLabelAceType is the ACE type a Low label uses.
	systemMandatoryLabelAceType = 0x11
	// systemMandatoryLabelNoWriteUp denies write-class access upward.
	systemMandatoryLabelNoWriteUp = 0x00000001

	// subContainersAndObjectsInherit is the ACE inheritance the label and the
	// capability grant both carry.
	subContainersAndObjectsInherit = 0x3
	// containerInheritAce is the directory-only inheritance the delete deny carries:
	// FILE_DELETE_CHILD is evaluated on directories, and a file-level copy would
	// refuse every FullControl file open by the user or the host.
	containerInheritAce = 0x2

	// aclRevision and aclHeaderSize describe a revision-2 ACL.
	aclRevision          = 2
	aclHeaderSize        = 8
	aceHeaderSize        = 4
	mandatoryAceOverhead = aceHeaderSize + 4

	// winLowLabelSid and winWorldSid are WELL_KNOWN_SID_TYPE values, and both are exported by x/sys.
	//
	// They are NOT interchangeable with their neighbours: 0x40 (64) is WinBuiltinCryptoOperatorsSid, a
	// built-in group, and 0x41 (65) is the Untrusted label. Using either as a mandatory label is
	// rejected by the kernel with "Indicates a particular Security ID may not be assigned as the
	// label of an object" — which reads like a host policy refusal and is really a wrong constant
	// here. The low label is 0x42 (66).
	winLowLabelSid = windows.WinLowLabelSid
	winWorldSid    = windows.WinWorldSid
)
