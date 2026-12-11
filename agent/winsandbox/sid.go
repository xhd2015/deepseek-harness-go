// Package winsandbox implements the Windows restricted-token confinement that
// backs `workspace-write` and `read-only` for a shell command.
//
// The design is copied from dsh-sandbox-windows-acl rather than re-invented,
// because the observable outcome is a kernel decision and an approximation
// would be a different product:
//
//   - The caller's token is duplicated into a WRITE_RESTRICTED token whose
//     restricting SIDs carry separate workspace and private-temp capabilities,
//     then lowered to Low integrity. Windows performs the access check twice —
//     once against the normal SIDs and once against the restricting ones — and
//     grants write-class access only where both pass. The kernel's mandatory
//     integrity check independently denies write-class access to every object
//     that is not labelled Low.
//   - Each grant is ONE SetNamedSecurityInfoW call applying three edits: an
//     allow ACE for the capability SID, a deny of FILE_DELETE_CHILD to the world
//     SID (so a granted root cannot be escaped through its parent's delete
//     right), and a Low label with NO_WRITE_UP.
//   - A confined child is created suspended, assigned to a kill-on-close Job
//     Object, and only then resumed. Assign and resume are separate failure
//     modes with separate cleanup, because a process that was created but never
//     resumed must not be left alive.
//
// The guarantee is partial and reported as such: NTFS hard links alias a
// granted workspace file to a path outside it, reads stay unconfined, and a tree
// ACL'd by another AppContainer tool stays unreadable. This package never claims
// full enforcement.
package winsandbox

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
)

// Mode is one file-effect policy.
type Mode string

const (
	// ModeReadOnly grants no write capability SID at all.
	ModeReadOnly Mode = "read-only"
	// ModeWorkspaceWrite grants the workspace and one private temp directory.
	ModeWorkspaceWrite Mode = "workspace-write"
	// ModeDangerFull means no confinement: the provider is never consulted, and the
	// result carries denied:false.
	ModeDangerFull Mode = "danger-full-access"
)

// WorkspaceWriteSid derives the per-workspace write identity: a deterministic
// S-1-4-x-y SID built from the canonical workspace path.
//
// Determinism is the point. Every confined execution of the same workspace —
// across sessions, restarts and calls — carries the SAME write SID, so the
// workspace-root ACE materializes once per workspace per machine and later
// provisions hit the exact-ACE skip. The SID's power comes only from the ACEs
// naming it, which exist only on the workspace tree; the string is not a secret.
//
// The input MUST be the canonical workspace path. Canonicalization converges
// case and alias spellings, so two spellings of one directory derive one SID; an
// as-spelled path would mint a second identity for the same tree.
func WorkspaceWriteSid(workspaceRoot string) string {
	digest := sha256.Sum256([]byte(workspaceRoot))
	return capabilitySid(digest, 2)
}

// TempWriteSid derives one private temp directory's write SID.
//
// The random directory path is the capability identity. A fixed third
// subauthority domain-separates the result from every two-subauthority workspace
// SID, so a temp capability can never equal a workspace capability.
func TempWriteSid(tempDir string) string {
	// "temp\0" + path, matching the reference's domain separation exactly.
	joined := append([]byte("temp\x00"), []byte(tempDir)...)
	digest := sha256.Sum256(joined)
	return capabilitySid(digest, 3)
}

// capabilitySid renders the first two 30-bit subauthorities of a digest, in the
// S-1-4-x-y (or S-1-4-x-y-1) shape the token and ACE layers carry.
//
// The 30-bit modulus and the +1 offset are the reference's: they keep each
// subauthority in the range Windows accepts for a capability SID while avoiding
// zero.
func capabilitySid(digest [32]byte, subauthorities int) string {
	const max = 1<<30 - 1
	first := binary.LittleEndian.Uint32(digest[0:4])%max + 1
	second := binary.LittleEndian.Uint32(digest[4:8])%max + 1
	if subauthorities == 3 {
		return fmt.Sprintf("S-1-4-%d-%d-1", first, second)
	}
	return fmt.Sprintf("S-1-4-%d-%d", first, second)
}

// TempRootInsideWorkspace reports whether a private temp directory would sit
// inside the workspace it is meant to be distinct from.
//
// Such a layout must be refused before any grant: a private temp directory under
// the workspace inherits the workspace grant, so the two capabilities stop being
// distinct and one session's temp writes become another's.
func TempRootInsideWorkspace(workspaceRoot, tempRoot string) bool {
	workspace := canonicalSlashes(workspaceRoot)
	temp := canonicalSlashes(tempRoot)
	if workspace == "" || temp == "" {
		return false
	}
	if temp == workspace {
		return true
	}
	// Case-insensitive: Windows paths are.
	lowerWorkspace := toLower(workspace)
	lowerTemp := toLower(temp)
	if len(lowerTemp) <= len(lowerWorkspace) {
		return false
	}
	return lowerTemp[:len(lowerWorkspace)] == lowerWorkspace &&
		(lowerTemp[len(lowerWorkspace)] == '/' || lowerWorkspace[len(lowerWorkspace)-1] == '/')
}
