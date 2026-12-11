package parity

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// writeModule builds a throwaway module that requires dependency, so a test can
// resolve it exactly the way a real build would.
func writeModule(t *testing.T, dependency string) string {
	t.Helper()
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "go.mod"), "module consumer\n\ngo 1.25.10\n\nrequire "+dependency+"\n")
	writeFile(t, filepath.Join(root, "main.go"), "package main\n\nfunc main() {}\n")
	return root
}

// TestResolutionWithoutReplaceFailsTheGate is negative case 1: a build that
// reads the module cache is not the candidate, and the assertion must say so.
//
// This is the v0.1.89 fallback shape — the require line's identity with no
// filesystem replace — and it is what a run would silently measure if the
// candidate never reached the machine.
func TestResolutionWithoutReplaceFailsTheGate(t *testing.T) {
	root := writeModule(t, "golang.org/x/sys v0.44.0")
	candidate := t.TempDir()
	// Replace with a module version rather than a directory: Go then resolves
	// through the cache, and there is no Replace.Dir to match.
	iso, err := IsolateModuleFiles(root, t.TempDir())
	if err != nil {
		t.Fatalf("IsolateModuleFiles: %v", err)
	}
	resolution, err := ResolveModule(root, "golang.org/x/sys", "", iso.Flags, nil)
	if err != nil {
		t.Fatalf("ResolveModule: %v", err)
	}
	if resolution.Version == "" {
		t.Fatalf("the resolution carries no version at all")
	}
	err = AssertCandidate(resolution, candidate)
	if err == nil {
		t.Fatalf("a module-cache resolution passed the candidate gate")
	}
	if !strings.Contains(err.Error(), "no filesystem replace") {
		t.Fatalf("the refusal does not name the cause: %v", err)
	}
}

// TestReplaceWithAnotherDirectoryFailsTheGate is negative case 2: a replace that
// points somewhere else is a different tree, even when the version matches.
func TestReplaceWithAnotherDirectoryFailsTheGate(t *testing.T) {
	// The candidate is a real directory with a go.mod, so the replace resolves.
	candidate := t.TempDir()
	writeFile(t, filepath.Join(candidate, "go.mod"), "module "+Module+"\n\ngo 1.25.10\n")
	other := t.TempDir()
	writeFile(t, filepath.Join(other, "go.mod"), "module "+Module+"\n\ngo 1.25.10\n")

	root := t.TempDir()
	writeFile(t, filepath.Join(root, "go.mod"),
		"module consumer\n\ngo 1.25.10\n\nrequire "+Module+" v0.1.89\n\nreplace "+Module+" => "+other+"\n")
	writeFile(t, filepath.Join(root, "main.go"), "package main\n\nfunc main() {}\n")

	resolution, err := ResolveModule(root, Module, "", nil, nil)
	if err != nil {
		t.Fatalf("ResolveModule: %v", err)
	}
	if resolution.ReplaceDir == "" {
		t.Fatalf("the replace did not resolve to a directory")
	}
	if err := AssertCandidate(resolution, candidate); err == nil {
		t.Fatalf("a replace pointing at %s passed as %s", other, candidate)
	}
	if err := AssertCandidate(resolution, other); err != nil {
		t.Fatalf("AssertCandidate on the actual target: %v", err)
	}
}

// TestVersionStaysPinnedWhileTheTreeChanges is the reason the gate never reads
// Version: a filesystem replace legitimately leaves the require line's version
// in place, so Version is the same string for two different trees.
func TestVersionStaysPinnedWhileTheTreeChanges(t *testing.T) {
	candidate := t.TempDir()
	writeFile(t, filepath.Join(candidate, "go.mod"), "module "+Module+"\n\ngo 1.25.10\n")
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "go.mod"),
		"module consumer\n\ngo 1.25.10\n\nrequire "+Module+" v0.1.89\n\nreplace "+Module+" => "+candidate+"\n")
	writeFile(t, filepath.Join(root, "main.go"), "package main\n\nfunc main() {}\n")

	resolution, err := ResolveModule(root, Module, "", nil, nil)
	if err != nil {
		t.Fatalf("ResolveModule: %v", err)
	}
	if resolution.Version != "v0.1.89" {
		t.Fatalf("version = %q; the pinned version is expected to survive a replace", resolution.Version)
	}
	if err := AssertCandidate(resolution, candidate); err != nil {
		t.Fatalf("the candidate directory was not accepted: %v", err)
	}
}

// TestSameTreeReachedBySymlinkIsAccepted keeps the gate about bytes, not about
// how a path was spelled.
func TestSameTreeReachedBySymlinkIsAccepted(t *testing.T) {
	candidate := t.TempDir()
	writeFile(t, filepath.Join(candidate, "go.mod"), "module "+Module+"\n\ngo 1.25.10\n")
	alias := filepath.Join(t.TempDir(), "alias")
	if err := os.Symlink(candidate, alias); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "go.mod"),
		"module consumer\n\ngo 1.25.10\n\nrequire "+Module+" v0.1.89\n\nreplace "+Module+" => "+alias+"\n")
	writeFile(t, filepath.Join(root, "main.go"), "package main\n\nfunc main() {}\n")

	resolution, err := ResolveModule(root, Module, "", nil, nil)
	if err != nil {
		t.Fatalf("ResolveModule: %v", err)
	}
	if err := AssertCandidate(resolution, candidate); err != nil {
		t.Fatalf("the same tree through a symlink was rejected: %v", err)
	}
}

// TestIsolationLeavesTheSourceModfileAlone is the promise that a parity build
// never edits the checkout: the copy carries the replace, the original does not
// change.
func TestIsolationLeavesTheSourceModfileAlone(t *testing.T) {
	candidate := t.TempDir()
	writeFile(t, filepath.Join(candidate, "go.mod"), "module "+Module+"\n\ngo 1.25.10\n")
	root := t.TempDir()
	original := "module consumer\n\ngo 1.25.10\n\nrequire " + Module + " v0.1.89\n"
	writeFile(t, filepath.Join(root, "go.mod"), original)
	writeFile(t, filepath.Join(root, "go.sum"), "")

	iso, err := IsolateModuleFiles(root, t.TempDir())
	if err != nil {
		t.Fatalf("IsolateModuleFiles: %v", err)
	}
	if err := iso.ReplaceWith(candidate, ""); err != nil {
		t.Fatalf("ReplaceWith: %v", err)
	}
	after, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		t.Fatal(err)
	}
	if string(after) != original {
		t.Fatalf("the source go.mod changed:\n%s", after)
	}
	copied, err := os.ReadFile(iso.ModFile)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(copied), "replace "+Module+" => "+candidate) {
		t.Fatalf("the isolated module file carries no replace:\n%s", copied)
	}
	// And the isolated file is the one a build must actually read.
	resolution, err := ResolveModule(root, Module, "", iso.Flags, nil)
	if err != nil {
		t.Fatalf("ResolveModule with the isolation flags: %v", err)
	}
	if err := AssertCandidate(resolution, candidate); err != nil {
		t.Fatalf("the isolated replace did not reach the build: %v", err)
	}
}
