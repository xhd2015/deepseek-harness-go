//go:build windows

package winsandbox

// Reading the entries of a DACL, so the grant can decide "already exactly like
// this" without re-applying.
//
// Two layout facts drive this file:
//
//   - An ACE's SID is INLINE: it sits in the ACE's own bytes right after the mask,
//     and there is no pointer to follow. Reading one as a pointer yields garbage.
//   - Allowed and denied ACEs share the layout `header(4) mask(4) sid...`, so one
//     reader handles both; a mandatory-label ACE has the same shape too.
//
// A malformed header is reported as "not found" rather than as an error: the
// caller then takes the merge-apply path, which owns the real failure handling and
// still preserves every ACE it does not name.

import (
	"unsafe"

	"golang.org/x/sys/windows"
)

// Process access rights needed to put a started process in a job.
//
// PROCESS_SET_QUOTA is what AssignProcessToJobObject requires;
// PROCESS_TERMINATE lets the job's kill reach it; PROCESS_QUERY_INFORMATION is
// needed for the wait to observe the exit.
const (
	processSetQuota         = 0x0100
	processTerminate        = 0x0001
	processQueryInformation = 0x0400
)

// ACE types this package inspects.
const (
	accessAllowedAceType = 0x0
	accessDeniedAceType  = 0x1
)

// aceView is one ACE's fields, decoded from its bytes.
type aceView struct {
	raw   []byte
	index int
}

// aclBytes exposes an ACL's header, whose size the ACL structure declares.
func aclBytes(acl *windows.ACL) []byte {
	if acl == nil {
		return nil
	}
	size := *(*uint16)(unsafe.Pointer(uintptr(unsafe.Pointer(acl)) + 2))
	if int(size) < aclHeaderSize {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(acl)), int(size))
}

// aceAt returns the ACE at index, or nil when the ACL's own bytes do not describe
// it.
func aceAt(acl *windows.ACL, index int) *aceView {
	if acl == nil {
		return nil
	}
	bytes := aclBytes(acl)
	if bytes == nil {
		return nil
	}
	offset := aclHeaderSize
	for position := 0; position < index; position++ {
		if offset+aceHeaderSize > len(bytes) {
			return nil
		}
		aceSize := int(*(*uint16)(unsafe.Pointer(&bytes[offset+2])))
		if aceSize < aceHeaderSize {
			return nil
		}
		offset += aceSize
	}
	if offset+aceHeaderSize > len(bytes) {
		return nil
	}
	aceSize := int(*(*uint16)(unsafe.Pointer(&bytes[offset+2])))
	if aceSize < aceHeaderSize || offset+aceSize > len(bytes) {
		return nil
	}
	return &aceView{raw: bytes[offset : offset+aceSize], index: index}
}

// aceType is the ACE's type byte.
func (a *aceView) aceType() byte { return a.raw[0] }

// aceFlags is the ACE's inheritance flags.
func (a *aceView) aceFlags() byte { return a.raw[1] }

// mask is the access mask, present on every ACE shape this package reads.
func (a *aceView) mask() uint32 {
	if len(a.raw) < aceHeaderSize+4 {
		return 0
	}
	return *(*uint32)(unsafe.Pointer(&a.raw[aceHeaderSize]))
}

// sid returns the inline SID, as a typed view over the ACE's own bytes. It must
// not outlive the ACE, and it must not be freed.
func (a *aceView) sid() *windows.SID {
	if len(a.raw) < aceHeaderSize+4+8 {
		return nil
	}
	return (*windows.SID)(unsafe.Pointer(&a.raw[aceHeaderSize+4]))
}

// hasExactGrant reports whether the ACL already carries the exact allow entry this
// grant would add: same SID, same mask, same inheritance.
func hasExactGrant(acl *windows.ACL, capability *windows.SID) bool {
	return hasExactAce(acl, accessAllowedAceType, subContainersAndObjectsInherit, grantMask, capability)
}

// hasExactDeny reports whether the ACL already carries the exact delete-deny.
func hasExactDeny(acl *windows.ACL, world *windows.SID) bool {
	return hasExactAce(acl, accessDeniedAceType, containerInheritAce, fileDeleteChild, world)
}

// hasExactLabel reports whether the label ACL already carries the Low no-write-up
// label with the expected inheritance.
func hasExactLabel(sacl *windows.ACL, lowLabel *windows.SID) bool {
	if sacl == nil {
		return false
	}
	for index := range int(sacl.AceCount) {
		ace := aceAt(sacl, index)
		if ace == nil || ace.aceType() != systemMandatoryLabelAceType {
			continue
		}
		if ace.aceFlags() != subContainersAndObjectsInherit {
			continue
		}
		if ace.mask() != systemMandatoryLabelNoWriteUp {
			continue
		}
		if sidMatches(ace.sid(), lowLabel) {
			return true
		}
	}
	return false
}

// hasExactAce reports whether the ACL carries one entry matching every field.
func hasExactAce(acl *windows.ACL, aceType, flags byte, mask uint32, trustee *windows.SID) bool {
	if acl == nil {
		return false
	}
	for index := range int(acl.AceCount) {
		ace := aceAt(acl, index)
		if ace == nil {
			// A malformed header is "not found", so the caller merges and applies,
			// which preserves whatever is really there.
			return false
		}
		if ace.aceType() != aceType || ace.aceFlags() != flags || ace.mask() != mask {
			continue
		}
		if sidMatches(ace.sid(), trustee) {
			return true
		}
	}
	return false
}

// hasAnyCapabilityAce reports whether the DACL still names the capability SID.
//
// It is used after a revoke merge to decide whether the shared Low label is still
// needed: two grants may target one directory, and clearing the label while another
// capability remains would leave that one unable to write.
func hasAnyCapabilityAce(acl *windows.ACL, capability *windows.SID) bool {
	if acl == nil {
		return false
	}
	for index := range int(acl.AceCount) {
		ace := aceAt(acl, index)
		if ace == nil {
			// An unreadable layout is treated as present, which keeps the label.
			return true
		}
		if ace.aceType() != accessAllowedAceType && ace.aceType() != accessDeniedAceType {
			continue
		}
		if sidMatches(ace.sid(), capability) {
			return true
		}
	}
	return false
}
