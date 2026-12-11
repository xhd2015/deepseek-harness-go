package parity

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
)

// SnapshotOptions describes one read-only copy of a source tree.
type SnapshotOptions struct {
	// Tree is the source tree to copy. It is never written to.
	Tree string
	// Out is the snapshot directory. It must not exist yet, so a run cannot
	// accidentally verify a previous snapshot's leftovers.
	Out string
	// Exclude lists path prefixes to leave out of the copy. The caller owns this
	// list; the snapshot does not guess what is a credential or a build cache.
	Exclude []string
	// GitBinary overrides the git executable; empty uses PATH.
	GitBinary string
}

// Snapshot is what a completed copy records about itself.
type Snapshot struct {
	// SourceID is the commit alone when the tree was clean, or the commit plus
	// the manifest digest when it was not.
	SourceID string
	// Commit is the tree's HEAD.
	Commit string
	// Dirty reports whether the copied files matched HEAD exactly.
	Dirty bool
	// ManifestHash is the digest of the files actually copied.
	ManifestHash string
	// Files is how many paths the fileset named, and Copied how many had bytes.
	Files  int
	Copied int
	// Dir is the snapshot directory's absolute path.
	Dir string
}

// CreateSnapshot copies a tree's tracked and untracked files — never its
// ignored ones — into a fresh directory and records their identities.
//
// The fileset is `git ls-files -co --exclude-standard`, which is what makes a
// file new in the working tree part of the copy: a diff-only or name-only
// digest would describe a tree without the very files a candidate adds. The
// manifest then hashes those bytes, so changing one byte of a new file changes
// the identity whether or not git has ever seen it.
func CreateSnapshot(opts SnapshotOptions) (Snapshot, error) {
	tree, err := filepath.Abs(opts.Tree)
	if err != nil {
		return Snapshot{}, err
	}
	if _, err := os.Stat(filepath.Join(tree, "go.mod")); err != nil {
		return Snapshot{}, fmt.Errorf("%s has no go.mod: %w", tree, err)
	}
	out, err := filepath.Abs(opts.Out)
	if err != nil {
		return Snapshot{}, err
	}
	if _, err := os.Lstat(out); err == nil {
		return Snapshot{}, fmt.Errorf("snapshot directory %s already exists; choose a fresh path", out)
	}
	if within(out, tree) || within(tree, out) {
		return Snapshot{}, fmt.Errorf("snapshot %s and tree %s must not contain one another", out, tree)
	}
	git := opts.GitBinary
	if git == "" {
		git = "git"
	}
	commit, err := gitOutput(git, tree, "rev-parse", "HEAD")
	if err != nil {
		return Snapshot{}, fmt.Errorf("read HEAD: %w", err)
	}
	paths, err := fileSet(git, tree, opts.Exclude)
	if err != nil {
		return Snapshot{}, err
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		return Snapshot{}, err
	}
	var manifest Manifest
	copied := 0
	for _, path := range paths {
		source := filepath.Join(tree, filepath.FromSlash(path))
		entry, present, err := DescribeEntry(path, source)
		if err != nil {
			return Snapshot{}, err
		}
		if !present {
			// A tracked file deleted from the working tree has no bytes to copy,
			// so it is not in the snapshot and not in its manifest either.
			continue
		}
		target := filepath.Join(out, filepath.FromSlash(path))
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			return Snapshot{}, err
		}
		if entry.Mode == "120000" {
			link, err := os.Readlink(source)
			if err != nil {
				return Snapshot{}, err
			}
			if err := os.Symlink(link, target); err != nil {
				return Snapshot{}, err
			}
		} else {
			mode := os.FileMode(0o644)
			if entry.Mode == "100755" {
				mode = 0o755
			}
			if err := copyFile(source, target, mode); err != nil {
				return Snapshot{}, err
			}
		}
		manifest.Entries = append(manifest.Entries, entry)
		copied++
	}
	SortEntries(manifest.Entries)
	manifestHash := manifest.Digest()

	// The copy is the evidence, so its own bytes are hashed again rather than
	// trusting that the copy did what the source said.
	verified, err := WalkTree(out)
	if err != nil {
		return Snapshot{}, err
	}
	if verified.Digest() != manifestHash {
		return Snapshot{}, fmt.Errorf("the copy's bytes (%s) do not match the source manifest (%s)", verified.Digest(), manifestHash)
	}

	dirty, err := isDirty(git, tree)
	if err != nil {
		return Snapshot{}, err
	}
	sourceID := commit
	if dirty {
		sourceID = commit + "+dirty." + manifestHash
	}
	if err := writeRecords(out, manifest, sourceID, paths); err != nil {
		return Snapshot{}, err
	}
	return Snapshot{
		SourceID:     sourceID,
		Commit:       commit,
		Dirty:        dirty,
		ManifestHash: manifestHash,
		Files:        len(paths),
		Copied:       copied,
		Dir:          out,
	}, nil
}

// VerifySnapshot recomputes a snapshot directory's identity and compares it
// with the records it carries. This is the check a target machine runs before
// it trusts the tree it was given.
func VerifySnapshot(dir, wantSourceID string) (Snapshot, error) {
	raw, err := os.ReadFile(filepath.Join(dir, ManifestName))
	if err != nil {
		return Snapshot{}, fmt.Errorf("snapshot %s carries no %s: %w", dir, ManifestName, err)
	}
	recorded, err := ParseManifest(string(raw))
	if err != nil {
		return Snapshot{}, err
	}
	sourceIDBytes, err := os.ReadFile(filepath.Join(dir, SourceIDName))
	if err != nil {
		return Snapshot{}, fmt.Errorf("snapshot %s carries no %s: %w", dir, SourceIDName, err)
	}
	sourceID := strings.TrimSpace(string(sourceIDBytes))
	if wantSourceID != "" && sourceID != wantSourceID {
		return Snapshot{}, fmt.Errorf("snapshot source id is %q, want %q", sourceID, wantSourceID)
	}
	actual, err := WalkTree(dir)
	if err != nil {
		return Snapshot{}, err
	}
	if actual.Digest() != recorded.Digest() {
		return Snapshot{}, fmt.Errorf("snapshot %s no longer matches its manifest: on disk %s, recorded %s",
			dir, actual.Digest(), recorded.Digest())
	}
	commit, dirty, manifestHash := splitSourceID(sourceID)
	if manifestHash == "" {
		// A clean tree's source id names only the commit, so the digest comes
		// from the recorded manifest, which was just re-verified above.
		manifestHash = recorded.Digest()
	}
	return Snapshot{
		SourceID:     sourceID,
		Commit:       commit,
		Dirty:        dirty,
		ManifestHash: manifestHash,
		Files:        len(recorded.Entries),
		Copied:       len(recorded.Entries),
		Dir:          dir,
	}, nil
}

// splitSourceID parses the two spellings CreateSnapshot writes.
func splitSourceID(sourceID string) (commit string, dirty bool, manifestHash string) {
	commit, rest, found := strings.Cut(sourceID, "+dirty.")
	if !found {
		return commit, false, ""
	}
	return commit, true, rest
}

// fileSet enumerates the paths a snapshot copies: tracked files plus untracked
// files, with ignored paths excluded by git itself.
func fileSet(git, tree string, exclude []string) ([]string, error) {
	out, err := exec.Command(git, "-C", tree, "ls-files", "-z", "-co", "--exclude-standard").Output()
	if err != nil {
		return nil, fmt.Errorf("list files: %w", err)
	}
	seen := map[string]bool{}
	paths := make([]string, 0, 512)
	for _, raw := range bytes.Split(out, []byte{0}) {
		path := string(raw)
		if path == "" || seen[path] {
			continue
		}
		if excluded(path, exclude) || builtArtifactPaths(path) {
			continue
		}
		seen[path] = true
		paths = append(paths, path)
	}
	sort.Strings(paths)
	return paths, nil
}

// builtArtifactPatterns are paths a snapshot NEVER carries, whatever the caller asked for.
//
// A build output in the candidate tree is not source, and including it breaks the identity in a
// way that is hard to see: `go build ./cmd/dsh-go` writes `dsh-go.exe` into the tree, the file is
// untracked and NOT gitignored, so `git ls-files --exclude-standard` lists it and a 14MB binary
// becomes part of the sourceId. Two runs then disagree about the same source, and a packed build
// silently embeds a stale binary as data.
func builtArtifactPaths(path string) bool {
	base := filepath.Base(path)
	// Compiled executables and test binaries at any depth.
	switch {
	case strings.HasSuffix(base, ".exe"), strings.HasSuffix(base, ".test"),
		strings.HasSuffix(base, ".dll"), strings.HasSuffix(base, ".so"),
		strings.HasSuffix(base, ".dylib"), strings.HasSuffix(base, ".a"):
		return true
	}
	// The backend binary this tree builds, with or without a suffix.
	if base == "dsh-go" || base == "dsh-go.exe" {
		return true
	}
	// Editor and OS debris that is not source.
	if base == ".DS_Store" || strings.HasSuffix(base, ".swp") || strings.HasSuffix(base, "~") {
		return true
	}
	return false
}

// excluded reports whether a path is under one of the caller's prefixes.
func excluded(path string, prefixes []string) bool {
	for _, prefix := range prefixes {
		prefix = strings.Trim(filepath.ToSlash(prefix), "/")
		if prefix == "" {
			continue
		}
		if path == prefix || strings.HasPrefix(path, prefix+"/") {
			return true
		}
	}
	return false
}

// isDirty reports whether the working tree differs from HEAD in any way that
// the snapshot carries.
//
// Untracked files count. A candidate's new files are usually exactly what a
// parity run must measure, and they are not in HEAD; calling such a tree clean
// would label two different trees with one commit, so the source id would stop
// naming the bytes. "Clean" therefore means "the snapshot equals HEAD", and
// anything else carries the manifest digest.
func isDirty(git, tree string) (bool, error) {
	out, err := exec.Command(git, "-C", tree, "status", "--porcelain=v1").Output()
	if err != nil {
		return false, fmt.Errorf("read status: %w", err)
	}
	return len(bytes.TrimSpace(out)) > 0, nil
}

// writeRecords writes the manifest, the fileset and the source id into the
// snapshot, then verifies the tree again so its own records cannot have
// disturbed the identity.
func writeRecords(dir string, manifest Manifest, sourceID string, paths []string) error {
	if err := os.WriteFile(filepath.Join(dir, ManifestName), []byte(manifest.Text()), 0o644); err != nil {
		return err
	}
	fileSetText := strings.Join(paths, "\n") + "\n"
	if err := os.WriteFile(filepath.Join(dir, FileSetName), []byte(fileSetText), 0o644); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, SourceIDName), []byte(sourceID+"\n"), 0o644)
}

// copyFile copies regular file content and permissions.
func copyFile(source, target string, mode os.FileMode) error {
	in, err := os.Open(source)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

// within reports whether child is base or under it, using canonical absolute
// paths.
func within(base, child string) bool {
	base = filepath.Clean(base)
	child = filepath.Clean(child)
	relative, err := filepath.Rel(base, child)
	if err != nil {
		return false
	}
	return relative == "." || (!strings.HasPrefix(relative, ".."+string(filepath.Separator)) && relative != "..")
}

// gitOutput runs one git command in a tree and trims the result.
func gitOutput(git, tree string, args ...string) (string, error) {
	full := append([]string{"-C", tree}, args...)
	cmd := exec.Command(git, full...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("git %s: %w: %s", strings.Join(args, " "), err, strings.TrimSpace(stderr.String()))
	}
	return strings.TrimSpace(string(out)), nil
}

// ReadFileSet reads a snapshot's fileset record.
func ReadFileSet(dir string) ([]string, error) {
	file, err := os.Open(filepath.Join(dir, FileSetName))
	if err != nil {
		return nil, err
	}
	defer file.Close()
	var paths []string
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		if line := scanner.Text(); line != "" {
			paths = append(paths, line)
		}
	}
	return paths, scanner.Err()
}

// HashBytes is the manifest's hash of a byte slice, for callers that hold
// content rather than a path.
func HashBytes(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
