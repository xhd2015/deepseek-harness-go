package host

import (
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A compaction-rules file that cannot be read must fail boot with the file
// named, not silently revert the runner to defaults.
func TestHostRefusesACorruptCompactionRulesFile(t *testing.T) {
	dir := t.TempDir()
	dataDir := filepath.Join(dir, "data")
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, "compaction-rules.json"), []byte(`{"version":1,"percent":1}`), 0o644); err != nil {
		t.Fatal(err)
	}
	_, cleanup, err := NewServer(Options{
		UserHome: dir,
		DataDir:  dataDir,
		Addr:     "127.0.0.1:0",
		Stderr:   io.Discard,
	})
	if err == nil {
		cleanup()
		t.Fatal("boot accepted an out-of-range compaction rules file")
	}
	if !strings.Contains(err.Error(), "compaction-rules.json") {
		t.Fatalf("error = %v, want the file named", err)
	}
}
