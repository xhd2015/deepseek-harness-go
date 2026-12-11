// Package parity identifies the two source trees a parity run compares, so a
// run can prove which bytes it measured.
//
// A candidate is never named by a version string. `go mod edit
// -replace=module=module@<sha>` does not preserve the full SHA: Go records a
// pseudo-version whose revision is a twelve-byte prefix, and the main Version
// stays whatever the require line said (v0.1.89 included). An identity check
// that reads Version therefore passes on the exact tree the run must not test.
//
// What this package does instead is copy the tree once into an isolated
// directory and hash the bytes that were copied. The copy is the single source
// both builds read, and the manifest is what a later machine re-verifies. It
// records every file's mode, size and content hash — including files that are
// new in the working tree, which a diff-only or name-only digest would miss.
package parity

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// ManifestName and SourceIDName are the two files a snapshot carries about
// itself. They are excluded from the manifest, so a snapshot never hashes the
// record of its own identity.
const (
	ManifestName = ".parity-manifest"
	SourceIDName = ".parity-source-id"
	// FileSetName lists the paths the snapshot took from the tree. It exists so
	// a reviewer can see which files were in scope without re-running git.
	FileSetName = ".parity-fileset"
)

// Entry is one file's identity in a snapshot.
type Entry struct {
	// Mode is the octal file mode git tracks: 100644, 100755 or 120000.
	Mode string
	// Size is the number of bytes hashed: file content, or a symlink target.
	Size int64
	// SHA256 is the hex digest of the same bytes.
	SHA256 string
	// Path is slash-separated and relative to the tree root.
	Path string
}

// Line renders one manifest line: mode, size, digest, path.
func (e Entry) Line() string {
	return fmt.Sprintf("%s %d %s %s", e.Mode, e.Size, e.SHA256, e.Path)
}

// Manifest is a tree's identity: its entries, ordered by path byte-wise so two
// machines that copy the same files produce the same text.
type Manifest struct {
	Entries []Entry
}

// Digest is the manifest's own hash, which is what a dirty tree's source id
// carries.
func (m Manifest) Digest() string {
	sum := sha256.New()
	for _, entry := range m.Entries {
		_, _ = io.WriteString(sum, entry.Line())
		_, _ = io.WriteString(sum, "\n")
	}
	return hex.EncodeToString(sum.Sum(nil))
}

// Text renders the manifest as one line per entry.
func (m Manifest) Text() string {
	var builder strings.Builder
	for _, entry := range m.Entries {
		builder.WriteString(entry.Line())
		builder.WriteString("\n")
	}
	return builder.String()
}

// Entry describes one path's current bytes. A symlink is hashed by its target,
// which is what the mode 120000 entry means; a directory, socket or device has
// no content identity and is reported as absent so a caller skips it.
func DescribeEntry(path, absolute string) (Entry, bool, error) {
	info, err := os.Lstat(absolute)
	if err != nil {
		if os.IsNotExist(err) {
			// A tracked file deleted from the working tree is in the index but
			// has no bytes here; "absent" is its identity, and the snapshot
			// simply does not carry it.
			return Entry{}, false, nil
		}
		return Entry{}, false, err
	}
	mode := ""
	switch {
	case info.Mode()&os.ModeSymlink != 0:
		mode = "120000"
	case info.Mode().IsRegular():
		if info.Mode().Perm()&0o111 != 0 {
			mode = "100755"
		} else {
			mode = "100644"
		}
	default:
		return Entry{}, false, nil
	}
	var bytes []byte
	if mode == "120000" {
		target, readErr := os.Readlink(absolute)
		if readErr != nil {
			return Entry{}, false, readErr
		}
		bytes = []byte(target)
	} else {
		bytes, err = os.ReadFile(absolute)
		if err != nil {
			if os.IsNotExist(err) {
				return Entry{}, false, nil
			}
			return Entry{}, false, err
		}
	}
	sum := sha256.Sum256(bytes)
	return Entry{
		Mode:   mode,
		Size:   int64(len(bytes)),
		SHA256: hex.EncodeToString(sum[:]),
		Path:   path,
	}, true, nil
}

// SortEntries orders entries the way the manifest prints them: by path, using
// byte comparison so the order does not depend on locale.
func SortEntries(entries []Entry) {
	sort.Slice(entries, func(i, j int) bool { return entries[i].Path < entries[j].Path })
}

// ParseManifest reads manifest text back into entries. An unknown line is an
// error rather than a skipped entry: a manifest that cannot be read exactly is
// not evidence of anything.
func ParseManifest(text string) (Manifest, error) {
	var manifest Manifest
	for index, line := range strings.Split(text, "\n") {
		if line == "" {
			continue
		}
		// The path is everything after the third space so a name containing a
		// space survives.
		mode, rest, ok := strings.Cut(line, " ")
		if !ok {
			return Manifest{}, fmt.Errorf("manifest line %d: no mode: %q", index+1, line)
		}
		size, rest, ok := strings.Cut(rest, " ")
		if !ok {
			return Manifest{}, fmt.Errorf("manifest line %d: no size: %q", index+1, line)
		}
		digest, path, ok := strings.Cut(rest, " ")
		if !ok {
			return Manifest{}, fmt.Errorf("manifest line %d: no path: %q", index+1, line)
		}
		var parsedSize int64
		if _, err := fmt.Sscanf(size, "%d", &parsedSize); err != nil {
			return Manifest{}, fmt.Errorf("manifest line %d: bad size %q: %w", index+1, size, err)
		}
		manifest.Entries = append(manifest.Entries, Entry{
			Mode:   mode,
			Size:   parsedSize,
			SHA256: digest,
			Path:   path,
		})
	}
	return manifest, nil
}

// WalkTree hashes every regular file and symlink under root, using the same
// rules as a snapshot so a copied tree and its source compare directly.
func WalkTree(root string) (Manifest, error) {
	var manifest Manifest
	err := filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		if info.IsDir() {
			// .git is never part of a snapshot; a snapshot copies whole trees,
			// so its own record files are the only names to skip.
			return nil
		}
		relative, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		relative = filepath.ToSlash(relative)
		switch relative {
		case ManifestName, SourceIDName, FileSetName:
			return nil
		}
		entry, present, err := DescribeEntry(relative, path)
		if err != nil {
			return err
		}
		if present {
			manifest.Entries = append(manifest.Entries, entry)
		}
		return nil
	})
	if err != nil {
		return Manifest{}, err
	}
	SortEntries(manifest.Entries)
	return manifest, nil
}
