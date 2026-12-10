package parity

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// gitTree builds a throwaway repository and returns its path. Every test uses
// its own tree so a case cannot inherit another's files.
func gitTree(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	run := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", root}, args...)...)
		cmd.Env = append(os.Environ(),
			"GIT_AUTHOR_NAME=parity", "GIT_AUTHOR_EMAIL=parity@test",
			"GIT_COMMITTER_NAME=parity", "GIT_COMMITTER_EMAIL=parity@test",
		)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %s: %v: %s", strings.Join(args, " "), err, out)
		}
	}
	run("init", "-q")
	writeFile(t, filepath.Join(root, "go.mod"), "module example\n\ngo 1.25.10\n")
	writeFile(t, filepath.Join(root, "main.go"), "package main\n\nfunc main() {}\n")
	run("add", ".")
	run("commit", "-qm", "base")
	return root
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func head(t *testing.T, tree string) string {
	t.Helper()
	out, err := exec.Command("git", "-C", tree, "rev-parse", "HEAD").Output()
	if err != nil {
		t.Fatalf("rev-parse: %v", err)
	}
	return strings.TrimSpace(string(out))
}

// TestCleanTreeSnapshot pins the clean-tree identity: the commit alone, and a
// snapshot whose files are byte-identical to the source.
func TestCleanTreeSnapshot(t *testing.T) {
	tree := gitTree(t)
	dir := filepath.Join(t.TempDir(), "snap")
	snap, err := CreateSnapshot(SnapshotOptions{Tree: tree, Out: dir})
	if err != nil {
		t.Fatalf("CreateSnapshot: %v", err)
	}
	if snap.Dirty {
		t.Fatalf("a clean tree reported dirty")
	}
	if snap.SourceID != head(t, tree) {
		t.Fatalf("source id = %q, want the commit %q", snap.SourceID, head(t, tree))
	}
	if snap.Copied != 2 {
		t.Fatalf("copied %d files, want 2 (go.mod, main.go)", snap.Copied)
	}
	verified, err := VerifySnapshot(dir, snap.SourceID)
	if err != nil {
		t.Fatalf("VerifySnapshot: %v", err)
	}
	if verified.ManifestHash != snap.ManifestHash {
		t.Fatalf("verified manifest %s, want %s", verified.ManifestHash, snap.ManifestHash)
	}
}

// TestNewUntrackedFileIsCopiedAndHashed is the case a name-only or diff-only
// digest misses: a file the candidate adds has no commit and no diff, so its
// bytes can only be in scope if the fileset enumerates untracked paths.
func TestNewUntrackedFileIsCopiedAndHashed(t *testing.T) {
	tree := gitTree(t)
	newFile := filepath.Join(tree, "agent", "winsandbox", "token.go")
	writeFile(t, newFile, "package winsandbox\n\n// first\n")

	dir := filepath.Join(t.TempDir(), "snap")
	snap, err := CreateSnapshot(SnapshotOptions{Tree: tree, Out: dir})
	if err != nil {
		t.Fatalf("CreateSnapshot: %v", err)
	}
	copied, err := os.ReadFile(filepath.Join(dir, "agent", "winsandbox", "token.go"))
	if err != nil {
		t.Fatalf("the new file is not in the snapshot: %v", err)
	}
	if string(copied) != "package winsandbox\n\n// first\n" {
		t.Fatalf("copied content = %q", copied)
	}
	// The new file must be inside the manifest, not just inside the copy.
	found := false
	for _, entry := range mustManifest(t, dir).Entries {
		if entry.Path == "agent/winsandbox/token.go" {
			found = true
		}
	}
	if !found {
		t.Fatalf("the new file is in the copy but not in the manifest")
	}

	// Negative case 1: change one byte of that new file and the identity must
	// change, because the identity is built from content, not from names.
	if err := os.WriteFile(newFile, []byte("package winsandbox\n\n// First\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	second := filepath.Join(t.TempDir(), "snap")
	changed, err := CreateSnapshot(SnapshotOptions{Tree: tree, Out: second})
	if err != nil {
		t.Fatalf("CreateSnapshot after the edit: %v", err)
	}
	if changed.ManifestHash == snap.ManifestHash {
		t.Fatalf("changing a new file's byte did not change the manifest hash %s", snap.ManifestHash)
	}
	if changed.SourceID == snap.SourceID {
		t.Fatalf("changing a new file's byte did not change the source id %q", snap.SourceID)
	}
}

// TestSnapshotVerifyDetectsTampering proves the target-machine check is real:
// a snapshot whose bytes changed after it was taken fails verification.
func TestSnapshotVerifyDetectsTampering(t *testing.T) {
	tree := gitTree(t)
	dir := filepath.Join(t.TempDir(), "snap")
	snap, err := CreateSnapshot(SnapshotOptions{Tree: tree, Out: dir})
	if err != nil {
		t.Fatalf("CreateSnapshot: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "main.go"), []byte("package main\n\n// tampered\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := VerifySnapshot(dir, snap.SourceID); err == nil {
		t.Fatalf("a tampered snapshot verified clean")
	}
	if _, err := VerifySnapshot(dir, "some-other-id"); err == nil {
		t.Fatalf("a wrong expected source id verified clean")
	}
}

// TestIgnoredPathsAreNotCopied keeps the snapshot to what the tree actually
// builds from: ignored build output would otherwise make every run's identity
// depend on whether a local build had happened.
func TestIgnoredPathsAreNotCopied(t *testing.T) {
	tree := gitTree(t)
	writeFile(t, filepath.Join(tree, ".gitignore"), "/dist/\n")
	writeFile(t, filepath.Join(tree, "dist", "dsh-go"), "binary")
	dir := filepath.Join(t.TempDir(), "snap")
	if _, err := CreateSnapshot(SnapshotOptions{Tree: tree, Out: dir}); err != nil {
		t.Fatalf("CreateSnapshot: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "dist", "dsh-go")); !os.IsNotExist(err) {
		t.Fatalf("an ignored build artifact was copied (stat err %v)", err)
	}
}

// TestExcludePrefixesApply lets a caller leave out a path class it owns, such as
// a captured frontend the run does not build.
func TestExcludePrefixesApply(t *testing.T) {
	tree := gitTree(t)
	writeFile(t, filepath.Join(tree, "assets", "dist", "index.html"), "<html></html>")
	dir := filepath.Join(t.TempDir(), "snap")
	if _, err := CreateSnapshot(SnapshotOptions{
		Tree: tree, Out: dir, Exclude: []string{"assets/dist"},
	}); err != nil {
		t.Fatalf("CreateSnapshot: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "assets", "dist", "index.html")); !os.IsNotExist(err) {
		t.Fatalf("an excluded prefix was copied (stat err %v)", err)
	}
}

// TestSnapshotRefusesExistingDirectory keeps a run from verifying the leftovers
// of an earlier one.
func TestSnapshotRefusesExistingDirectory(t *testing.T) {
	tree := gitTree(t)
	dir := t.TempDir()
	if _, err := CreateSnapshot(SnapshotOptions{Tree: tree, Out: dir}); err == nil {
		t.Fatalf("a snapshot wrote into an existing directory")
	}
}

// TestDirtyTrackedFileCarriesTheDigest pins the other source-id spelling.
func TestDirtyTrackedFileCarriesTheDigest(t *testing.T) {
	tree := gitTree(t)
	writeFile(t, filepath.Join(tree, "main.go"), "package main\n\n// edited\n")
	dir := filepath.Join(t.TempDir(), "snap")
	snap, err := CreateSnapshot(SnapshotOptions{Tree: tree, Out: dir})
	if err != nil {
		t.Fatalf("CreateSnapshot: %v", err)
	}
	if !snap.Dirty {
		t.Fatalf("an edited tracked file reported clean")
	}
	if !strings.HasPrefix(snap.SourceID, head(t, tree)+"+dirty.") {
		t.Fatalf("source id = %q, want <commit>+dirty.<digest>", snap.SourceID)
	}
	if !strings.HasSuffix(snap.SourceID, snap.ManifestHash) {
		t.Fatalf("source id %q does not carry the manifest hash %q", snap.SourceID, snap.ManifestHash)
	}
}

// mustManifest reads a snapshot's recorded manifest.
func mustManifest(t *testing.T, dir string) Manifest {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, ManifestName))
	if err != nil {
		t.Fatalf("read manifest: %v", err)
	}
	manifest, err := ParseManifest(string(raw))
	if err != nil {
		t.Fatalf("parse manifest: %v", err)
	}
	return manifest
}

// TestSnapshotExcludesBuiltArtifacts pins the identity defect: a build output is not source, and
// including it made two runs of the same tree disagree.
func TestSnapshotExcludesBuiltArtifacts(t *testing.T) {
	tree := gitTree(t)
	// The three shapes that actually bit, plus a source file whose name merely starts like the
	// binary and must survive.
	writeFile(t, filepath.Join(tree, "dsh-go.exe"), "binary-ish")
	writeFile(t, filepath.Join(tree, "agent.test"), "binary-ish")
	writeFile(t, filepath.Join(tree, "dsh-go"), "binary-ish")
	writeFile(t, filepath.Join(tree, "dsh-go-something.go"), "package main\n")

	out := filepath.Join(t.TempDir(), "snap")
	snapshot, err := CreateSnapshot(SnapshotOptions{Tree: tree, Out: out})
	if err != nil {
		t.Fatalf("snapshot: %v", err)
	}
	for _, name := range []string{"dsh-go.exe", "agent.test", "dsh-go"} {
		if _, statErr := os.Stat(filepath.Join(out, name)); statErr == nil {
			t.Fatalf("%q was copied into the snapshot", name)
		}
	}
	// A source file whose name merely starts like the binary is still source.
	if _, statErr := os.Stat(filepath.Join(out, "dsh-go-something.go")); statErr != nil {
		t.Fatalf("a source file was excluded: %v", statErr)
	}
	if snapshot.Copied < 3 {
		t.Fatalf("only %d files were copied", snapshot.Copied)
	}
}
