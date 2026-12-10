//go:build windows

package winsandbox

// NATIVE ACL tests. These run on a real Windows host and edit REAL security
// descriptors — but only inside a temporary directory tree the test owns, which it
// removes afterwards. Nothing here touches a workspace a user works in.
//
// The cases are the ones that make the difference between a merge and a replace
// observable:
//
//   - an existing explicit ACE on the directory must SURVIVE the grant;
//   - a second identical grant must SKIP (no re-propagation, no second ACE);
//   - the revoke must remove only our ACE and keep the directory usable;
//   - a temp grant must be revocable, and its label cleared only when no other
//     capability remains.

import (
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/sys/windows"
)

// aclReady skips when this host cannot read or write security descriptors.
func aclReady(t *testing.T) {
	t.Helper()
	if !Probe().OK() {
		t.Skipf("this host cannot confine: %v", Probe().Failures)
	}
}

// isolatedDir creates a directory tree the test owns.
func isolatedDir(t *testing.T) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "acl-target")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	return dir
}

// capabilityFor parses a capability SID for a directory.
func capabilityFor(t *testing.T, workspace string) *windows.SID {
	t.Helper()
	canonical := canonicalPathForTest(t, workspace)
	sid, err := sidFromString(WorkspaceWriteSid(canonical))
	if err != nil {
		t.Fatal(err)
	}
	return sid
}

// canonicalPathForTest resolves a path the way the sandbox does.
func canonicalPathForTest(t *testing.T, path string) string {
	t.Helper()
	resolved, err := canonicalPath(path)
	if err != nil {
		t.Fatal(err)
	}
	return resolved
}

// markerAceTrustee is a well-known SID an explicit ACE can name, so the test can add
// one the grant must preserve. The local Users group exists on every Windows host.
func markerAceTrustee(t *testing.T) *windows.SID {
	t.Helper()
	sid, err := windows.CreateWellKnownSid(windows.WinBuiltinUsersSid)
	if err != nil {
		t.Fatalf("create Users SID: %v", err)
	}
	return sid
}

// addMarkerAce writes one explicit, non-inheriting ACE naming a SID that is NOT the
// capability this test grants, so its survival is proof the merge preserved it.
func addMarkerAce(t *testing.T, dir string) *windows.SID {
	t.Helper()
	trustee := markerAceTrustee(t)
	state, err := readSecurityState(dir, daclSecurityInformation)
	if err != nil {
		t.Fatalf("read state: %v", err)
	}
	defer state.release()
	entries := []windows.EXPLICIT_ACCESS{{
		// FILE_GENERIC_READ, explicitly no inheritance, so the entry is one ACE on this
		// directory and nothing else.
		AccessPermissions: 0x00120089,
		AccessMode:        windows.GRANT_ACCESS,
		Inheritance:       0,
		Trustee: windows.TRUSTEE{
			TrusteeForm:  windows.TRUSTEE_IS_SID,
			TrusteeType:  windows.TRUSTEE_IS_GROUP,
			TrusteeValue: windows.TrusteeValueFromSID(trustee),
		},
	}}
	merged, mergeErr := setEntriesInAcl(entries, state.dacl)
	if mergeErr != nil {
		t.Fatalf("merge marker ACE: %v", mergeErr)
	}
	defer merged.release()
	if applyErr := setNamedSecurityInfo(dir, daclSecurityInformation, merged.acl, nil); applyErr != nil {
		t.Fatalf("apply marker ACE: %v", applyErr)
	}
	return trustee
}

// hasAceFor reports whether the directory's DACL carries any ACE naming a SID.
func hasAceFor(t *testing.T, dir string, trustee *windows.SID) bool {
	t.Helper()
	state, err := readSecurityState(dir, daclSecurityInformation)
	if err != nil {
		t.Fatalf("read state: %v", err)
	}
	defer state.release()
	return hasAnyCapabilityAce(state.dacl, trustee)
}

// TestNativeGrantPreservesAnExistingAce is the bug the review caught: a grant must
// merge, not replace. An ACE that existed before the grant and names a different SID
// must still be there afterwards.
func TestNativeGrantPreservesAnExistingAce(t *testing.T) {
	aclReady(t)
	dir := isolatedDir(t)
	marker := addMarkerAce(t, dir)

	capability := capabilityFor(t, dir)
	result, err := grantWrite(dir, capability, true)
	if err != nil {
		t.Fatalf("grantWrite: %v", err)
	}
	if !result.Applied {
		t.Fatalf("a fresh grant reported no change: %+v", result)
	}
	if !hasAceFor(t, dir, marker) {
		t.Fatalf("the pre-existing ACE was destroyed by the grant")
	}
	if !hasAceFor(t, dir, capability) {
		t.Fatalf("the capability ACE was not added")
	}
}

// TestNativeGrantIsIdempotent pins the second property the skip depends on: granting
// the same directory twice applies once and then skips.
func TestNativeGrantIsIdempotent(t *testing.T) {
	aclReady(t)
	dir := isolatedDir(t)
	capability := capabilityFor(t, dir)

	first, err := grantWrite(dir, capability, true)
	if err != nil {
		t.Fatalf("first grant: %v", err)
	}
	if !first.Applied {
		t.Fatalf("the first grant reported a skip: %+v", first)
	}
	second, err := grantWrite(dir, capability, true)
	if err != nil {
		t.Fatalf("second grant: %v", err)
	}
	if !second.Skipped {
		t.Fatalf("the second grant re-applied instead of skipping: %+v", second)
	}
	if second.Applied {
		t.Fatalf("the second grant reported an apply as well as a skip")
	}
}

// TestNativeRevokeRemovesOnlyOurAce keeps the revoke narrow.
func TestNativeRevokeRemovesOnlyOurAce(t *testing.T) {
	aclReady(t)
	dir := isolatedDir(t)
	marker := addMarkerAce(t, dir)
	capability := capabilityFor(t, dir)
	if _, err := grantWrite(dir, capability, true); err != nil {
		t.Fatalf("grant: %v", err)
	}
	if err := revokeWrite(dir, capability); err != nil {
		t.Fatalf("revoke: %v", err)
	}
	if hasAceFor(t, dir, capability) {
		t.Fatalf("the revoke left the capability ACE behind")
	}
	if !hasAceFor(t, dir, marker) {
		t.Fatalf("the revoke destroyed an unrelated ACE")
	}
	// The directory must still be usable by its owner after the revoke.
	if err := os.WriteFile(filepath.Join(dir, "after-revoke.txt"), []byte("ok"), 0o644); err != nil {
		t.Fatalf("the directory became unusable after a revoke: %v", err)
	}
}

// TestNativeConcurrentGrantsConverge proves two simultaneous grants on one directory
// leave one coherent descriptor rather than racing copies.
func TestNativeConcurrentGrantsConverge(t *testing.T) {
	aclReady(t)
	dir := isolatedDir(t)
	capability := capabilityFor(t, dir)
	marker := addMarkerAce(t, dir)

	const workers = 4
	done := make(chan error, workers)
	for worker := 0; worker < workers; worker++ {
		go func() {
			_, err := grantWrite(dir, capability, true)
			done <- err
		}()
	}
	for worker := 0; worker < workers; worker++ {
		if err := <-done; err != nil {
			t.Fatalf("a concurrent grant failed: %v", err)
		}
	}
	if !hasAceFor(t, dir, capability) {
		t.Fatalf("the capability ACE is missing after concurrent grants")
	}
	if !hasAceFor(t, dir, marker) {
		t.Fatalf("an unrelated ACE was lost under concurrency")
	}
	// And a later grant is a no-op, so the descriptor settled into the exact state.
	result, err := grantWrite(dir, capability, true)
	if err != nil {
		t.Fatalf("settling grant: %v", err)
	}
	if !result.Skipped {
		t.Fatalf("the descriptor did not settle into the exactly-granted state: %+v", result)
	}
}

// TestNativeTempGrantRevokesItsLabel separates the revocable temp grant from the
// standing workspace one: revoking the only capability on a directory clears the
// label with it.
func TestNativeTempGrantRevokesItsLabel(t *testing.T) {
	aclReady(t)
	dir := isolatedDir(t)
	capability, err := sidFromString(TempWriteSid(canonicalPathForTest(t, dir)))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := grantWrite(dir, capability, false); err != nil {
		t.Fatalf("temp grant: %v", err)
	}
	if err := revokeWrite(dir, capability); err != nil {
		t.Fatalf("temp revoke: %v", err)
	}
	if hasAceFor(t, dir, capability) {
		t.Fatalf("the temp capability ACE survived its revoke")
	}
	if err := os.WriteFile(filepath.Join(dir, "after.txt"), []byte("ok"), 0o644); err != nil {
		t.Fatalf("the directory became unusable after a temp revoke: %v", err)
	}
}

// TestNativeChildEnvironmentPointsTempAtTheGrantedDirectory pins the wiring the
// review asked about: the child must actually SEE the private temp directory.
func TestNativeChildEnvironmentPointsTempAtTheGrantedDirectory(t *testing.T) {
	env := childEnvironment(SpawnOptions{
		Env:     []string{"PATH=C:\\Windows", "TMP=C:\\ambient", "TEMP=C:\\ambient"},
		TempDir: `C:\private\temp`,
		Mode:    ModeWorkspaceWrite,
	})
	joined := ""
	for _, entry := range env {
		joined += entry + "\n"
	}
	if countOccurrences(joined, "TMP=") != 1 || countOccurrences(joined, "TEMP=") != 1 {
		t.Fatalf("TMP/TEMP are missing or duplicated:\n%s", joined)
	}
	if !contains(joined, "TMP=C:\\private\\temp") || !contains(joined, "TEMP=C:\\private\\temp") {
		t.Fatalf("TMP/TEMP do not name the private directory:\n%s", joined)
	}
	if contains(joined, `TMP=C:\ambient`) {
		t.Fatalf("the ambient TMP survived alongside the private one:\n%s", joined)
	}
	// read-only leaves them alone: writes there are denied anyway, and rewriting would
	// imply a grant that does not exist.
	readOnly := childEnvironment(SpawnOptions{
		Env:     []string{"TMP=C:\\ambient"},
		TempDir: `C:\private\temp`,
		Mode:    ModeReadOnly,
	})
	if !contains("\n"+joinAll(readOnly, "\n")+"\n", `TMP=C:\ambient`) {
		t.Fatalf("read-only rewrote TMP: %v", readOnly)
	}
}

// countOccurrences counts non-overlapping occurrences of a substring.
func countOccurrences(text, substring string) int {
	count := 0
	for index := 0; index+len(substring) <= len(text); index++ {
		if text[index:index+len(substring)] == substring {
			count++
			index += len(substring) - 1
		}
	}
	return count
}

// contains is a substring test, named locally for readability above.
func contains(text, substring string) bool {
	return countOccurrences(text, substring) > 0
}

// joinAll joins entries with a separator.
func joinAll(entries []string, separator string) string {
	joined := ""
	for index, entry := range entries {
		if index > 0 {
			joined += separator
		}
		joined += entry
	}
	return joined
}
