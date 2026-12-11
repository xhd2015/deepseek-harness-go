//go:build !windows

package winsandbox

// The non-Windows answers for the grant surface.
//
// A host without the Win32 ACL backend has nothing to grant, so these report exactly that
// rather than silently succeeding: a teardown that "revoked" a grant it never applied would
// hide a caller's mistake.

import "fmt"

// RevokeWrite reports that this build has no ACL backend.
func RevokeWrite(dir string, capability *SID) error {
	return fmt.Errorf("this build has no ACL backend, so %s has no capability ACE to revoke", dir)
}

// SID is an opaque principal reference on a build with no ACL backend.
type SID struct{}
