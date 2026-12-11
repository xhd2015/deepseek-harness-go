package agent

import (
	"os"
	"path/filepath"
)

// writeExecutable creates a file with the execute bit set, standing in for a
// resolved shell binary on a host that has none.
func writeExecutable(path string) error {
	return os.WriteFile(path, []byte("#!/bin/sh\n"), 0o755)
}

// symlinkOrSkip creates a symlink, letting a caller skip on hosts without them.
func symlinkOrSkip(t testingT, target, link string) error {
	return os.Symlink(target, link)
}

// testingT is the part of *testing.T the helper needs.
type testingT interface {
	Helper()
	Fatalf(format string, args ...any)
}

// ensureDir makes a directory for a helper that writes a file.
func ensureDir(path string) error {
	return os.MkdirAll(filepath.Dir(path), 0o755)
}
