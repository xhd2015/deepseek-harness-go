package build

import (
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// TestCopyFileReplacesAtomically guards the macOS code-signing invariant: a
// binary replaced while another process has it mapped must keep the mapped
// inode intact, or the kernel kills that process with SIGKILL (Code Signature
// Invalid). Overwriting the destination in place would truncate the mapped
// file; a rename leaves it whole.
func TestCopyFileReplacesAtomically(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("renaming over an open destination is not supported on Windows")
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "new")
	dst := filepath.Join(dir, "old")
	if err := os.WriteFile(src, []byte("new contents"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dst, []byte("old contents"), 0o755); err != nil {
		t.Fatal(err)
	}
	held, err := os.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer held.Close()

	if err := CopyFile(src, dst); err != nil {
		t.Fatalf("CopyFile() error = %v", err)
	}

	got, err := os.ReadFile(dst)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "new contents" {
		t.Fatalf("dst = %q, want the new contents", got)
	}
	info, err := os.Stat(dst)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm()&0o111 == 0 {
		t.Fatalf("dst mode = %v, want an executable file", info.Mode())
	}
	old, err := io.ReadAll(held)
	if err != nil {
		t.Fatal(err)
	}
	if string(old) != "old contents" {
		t.Fatalf("held file = %q, want the old contents; dst was overwritten in place", old)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if strings.Contains(entry.Name(), ".tmp-") {
			t.Fatalf("CopyFile left a temp file behind: %s", entry.Name())
		}
	}
}
