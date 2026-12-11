//go:build windows

package winsandbox

// The grant: read the object's descriptor, MERGE the three edits into its DACL,
// apply once, free everything by its actual owner.
//
// Merging rather than replacing is the whole design. A directory in a real user's
// tree already carries explicit ACEs — an ACL that grants only Modify, a deny, a
// package allow — and writing a fresh two-ACE DACL over it would destroy them.
// `SetEntriesInAclW` takes the OLD ACL as its merge base, which is what preserves
// every entry this grant does not name.
//
// Three outcomes must stay distinct when reading:
//
//	present       the object has a DACL; it is the merge base
//	null DACL     the object has a DACL pointer that is NULL, which grants everyone
//	              full control; merging into it means starting from nothing
//	absent        the descriptor carries no DACL at all, so the object inherits;
//	              there is nothing to merge into and nothing to preserve
//
// The apply is IDEMPOTENT by inspection: when the exact ACE, deny and label all
// already stand, releasing the descriptor is the entire operation. Re-applying an
// identical inheritable descriptor re-propagates it down the whole tree, which on a
// large workspace takes minutes.

import (
	"fmt"
	"sync"

	"golang.org/x/sys/windows"
)

// pathLocks serializes grants per directory, so two concurrent sessions
// provisioning the same workspace cannot each read the descriptor, each merge into
// its own copy, and have the second overwrite the first's label.
var pathLocks sync.Map

// lockPath returns the mutex for one path, creating it on first use.
func lockPath(path string) *sync.Mutex {
	value, _ := pathLocks.LoadOrStore(path, &sync.Mutex{})
	return value.(*sync.Mutex)
}

// GrantResult reports what one grant call did, so a caller can distinguish a fresh
// grant from an idempotent skip.
type GrantResult struct {
	// Applied reports that the descriptor was rewritten.
	Applied bool
	// Skipped reports that the exact ACE, deny and label already stood.
	Skipped bool
}

// grantWrite applies the capability grant to one directory, preserving every ACE
// already there.
func grantWrite(dir string, capability *windows.SID, standing bool) (GrantResult, error) {
	lock := lockPath(dir)
	lock.Lock()
	defer lock.Unlock()

	state, err := readSecurityState(dir, daclSecurityInformation|labelSecurityInformation)
	if err != nil {
		return GrantResult{}, err
	}
	defer state.release()

	world, err := windows.CreateWellKnownSid(winWorldSid)
	if err != nil {
		return GrantResult{}, fmt.Errorf("create Everyone SID: %w", err)
	}
	lowLabel, err := lowIntegritySid()
	if err != nil {
		return GrantResult{}, fmt.Errorf("create Low integrity SID: %w", err)
	}
	// The skip needs a real DACL to inspect: with no DACL there is nothing to match,
	// so the grant must be applied.
	if state.daclPresent && state.saclPresent &&
		hasExactGrant(state.dacl, capability) &&
		hasExactDeny(state.dacl, world) &&
		hasExactLabel(state.sacl, lowLabel) {
		return GrantResult{Skipped: true}, nil
	}
	entries := []windows.EXPLICIT_ACCESS{
		// The delete-deny first, matching the reference's order: it is the entry that
		// closes the parent-rights escape.
		{
			AccessPermissions: fileDeleteChild,
			AccessMode:        windows.DENY_ACCESS,
			Inheritance:       containerInheritAce,
			Trustee: windows.TRUSTEE{
				TrusteeForm:  windows.TRUSTEE_IS_SID,
				TrusteeType:  windows.TRUSTEE_IS_WELL_KNOWN_GROUP,
				TrusteeValue: windows.TrusteeValueFromSID(world),
			},
		},
		// The capability grant: write, delete, delete-child, inherited.
		{
			AccessPermissions: grantMask,
			AccessMode:        windows.GRANT_ACCESS,
			Inheritance:       subContainersAndObjectsInherit,
			Trustee: windows.TRUSTEE{
				TrusteeForm:  windows.TRUSTEE_IS_SID,
				TrusteeType:  windows.TRUSTEE_IS_WELL_KNOWN_GROUP,
				TrusteeValue: windows.TrusteeValueFromSID(capability),
			},
		},
	}
	// The merge base is the CURRENT DACL, which is what preserves every unrelated ACE
	// already on the directory. A nil base is correct only when the object really has
	// no DACL to preserve.
	merged, err := setEntriesInAcl(entries, state.dacl)
	if err != nil {
		return GrantResult{}, fmt.Errorf("merge grant for %s: %w", dir, err)
	}
	// Windows allocated it, so Windows frees it.
	defer merged.release()

	label, err := labelAcl(lowLabel)
	if err != nil {
		return GrantResult{}, fmt.Errorf("build label for %s: %w", dir, err)
	}
	// The label lives in a Go slice: it must NOT reach LocalFree.
	// SetNamedSecurityInfoW copies it before returning.

	// One call applies the merged DACL and the label together, so a reader never sees
	// a half-granted directory.
	if err := setNamedSecurityInfo(dir,
		daclSecurityInformation|labelSecurityInformation, merged.acl, label.acl); err != nil {
		return GrantResult{}, fmt.Errorf("apply grant to %s: %w", dir, err)
	}
	_ = standing
	return GrantResult{Applied: true}, nil
}

// revokeWrite removes the capability ACE from one directory and reports whether the
// shared label was kept for another capability.
//
// The label is cleared ONLY when no capability ACE remains: two grants may target one
// directory, and dropping the label while a survivor still needs it would leave that
// grant unable to write.
func revokeWrite(dir string, capability *windows.SID) error {
	lock := lockPath(dir)
	lock.Lock()
	defer lock.Unlock()

	state, err := readSecurityState(dir, daclSecurityInformation|labelSecurityInformation)
	if err != nil {
		return err
	}
	defer state.release()
	if !state.daclPresent {
		// No DACL means no ACE of ours to remove.
		return nil
	}
	entries := []windows.EXPLICIT_ACCESS{{
		AccessMode: windows.REVOKE_ACCESS,
		Trustee: windows.TRUSTEE{
			TrusteeForm:  windows.TRUSTEE_IS_SID,
			TrusteeType:  windows.TRUSTEE_IS_WELL_KNOWN_GROUP,
			TrusteeValue: windows.TrusteeValueFromSID(capability),
		},
	}}
	merged, err := setEntriesInAcl(entries, state.dacl)
	if err != nil {
		return fmt.Errorf("merge revoke for %s: %w", dir, err)
	}
	defer merged.release()

	// Rewrite only the DACL when the label must stay, so a surviving grant keeps it.
	info := uint32(daclSecurityInformation)
	var label *windows.ACL
	if !hasAnyCapabilityAce(merged.acl, capability) {
		// No capability remains on this directory, so the label is cleared by writing an
		// empty one. The label ACL is Go-allocated and must not be freed.
		empty, emptyErr := emptyLabelAcl()
		if emptyErr != nil {
			return fmt.Errorf("build clearing label for %s: %w", dir, emptyErr)
		}
		label = empty.acl
		info |= labelSecurityInformation
	}
	return setNamedSecurityInfo(dir, info, merged.acl, label)
}

// labelAcl builds a one-ACE label ACL carrying the Low integrity label, inheriting to
// subcontainers and objects so children carry the same label.
//
// The result lives in Go memory. SetNamedSecurityInfoW copies it, so it is never
// freed.
func labelAcl(lowLabel *windows.SID) (goAllocated, error) {
	size := aclHeaderSize + mandatoryAceOverhead + lowLabel.Len()
	buffer := make([]byte, size)
	acl, err := initializeAcl(buffer, aclRevision)
	if err != nil {
		return goAllocated{}, err
	}
	if err := addMandatoryAce(acl.acl, aclRevision, subContainersAndObjectsInherit,
		systemMandatoryLabelNoWriteUp, lowLabel); err != nil {
		return goAllocated{}, err
	}
	return acl, nil
}

// emptyLabelAcl builds a label ACL with no ACEs, which clears the label.
func emptyLabelAcl() (goAllocated, error) {
	buffer := make([]byte, aclHeaderSize)
	return initializeAcl(buffer, aclRevision)
}

// RevokeWrite removes one capability ACE from a directory. It is the exported form the
// teardown path calls for a private temp grant.
func RevokeWrite(dir string, capability *windows.SID) error {
	return revokeWrite(dir, capability)
}
