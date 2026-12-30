package host

import (
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A settings document the build cannot honour must fail boot with the file
// named, the way a corrupt compaction-rules file does: a permission default
// that cannot be read must not quietly become another gear.
func TestHostRefusesACorruptSettingsFile(t *testing.T) {
	dir := t.TempDir()
	dataDir := filepath.Join(dir, "data")
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, "settings.json"),
		[]byte(`{"version":1,"namespaces":{"permission":{"defaultPreset":"writable-everywhere"}}}`), 0o644); err != nil {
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
		t.Fatal("boot accepted a settings document naming a preset this build does not offer")
	}
	if !strings.Contains(err.Error(), "settings.json") {
		t.Fatalf("error = %v, want the file named", err)
	}
}

// TestHostServesAndStoresTheDefaultPermission is the whole path the page uses:
// the stored document is served through settings/describe, a settings/mutate
// write answers the new revision and lands on disk in the same shape.
func TestHostServesAndStoresTheDefaultPermission(t *testing.T) {
	dir := t.TempDir()
	dataDir := filepath.Join(dir, "data")
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		t.Fatal(err)
	}
	settingsPath := filepath.Join(dataDir, "settings.json")
	if err := os.WriteFile(settingsPath,
		[]byte(`{"version":1,"namespaces":{"permission":{"defaultPreset":"read-only","revision":4}}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	handler, cleanup, err := Mount(Options{
		UserHome: dir,
		DataDir:  dataDir,
		Port:     0,
		Stderr:   io.Discard,
	})
	if err != nil {
		t.Fatalf("Mount: %v", err)
	}
	defer cleanup()

	describe := serve(t, handler, http.MethodPost, "/api/settings/describe",
		`{"type":"client-request","rpcId":"r1","method":"settings/describe","payload":{"args":{}}}`)
	if describe.status != http.StatusOK {
		t.Fatalf("POST /api/settings/describe = %d %s", describe.status, describe.body)
	}
	for _, want := range []string{`"ok":true`, `"ns":"permission"`, `"defaultPreset":"read-only"`, `"revision":4`} {
		if !strings.Contains(describe.body, want) {
			t.Fatalf("describe body lacks %s: %s", want, describe.body)
		}
	}

	mutate := serve(t, handler, http.MethodPost, "/api/settings/mutate",
		`{"type":"client-request","rpcId":"r2","method":"settings/mutate","payload":{"args":{`+
			`"ns":"permission","ops":[{"op":"set","path":["defaultPreset"],"value":"danger-full-access"}],"expectedRevision":4}}}`)
	if mutate.status != http.StatusOK || !strings.Contains(mutate.body, `"defaultPreset":"danger-full-access"`) {
		t.Fatalf("POST /api/settings/mutate = %d %s", mutate.status, mutate.body)
	}
	if !strings.Contains(mutate.body, `"revision":5`) {
		t.Fatalf("mutate body lacks the next revision: %s", mutate.body)
	}

	stored, err := os.ReadFile(settingsPath)
	if err != nil {
		t.Fatalf("read settings.json: %v", err)
	}
	for _, want := range []string{`"version":1`, `"defaultPreset":"danger-full-access"`, `"revision":5`} {
		if !strings.Contains(string(stored), want) {
			t.Fatalf("stored settings lack %s: %s", want, stored)
		}
	}

	// A write naming the revision the first apply superseded is refused, and the
	// file keeps the accepted value.
	stale := serve(t, handler, http.MethodPost, "/api/settings/mutate",
		`{"type":"client-request","rpcId":"r3","method":"settings/mutate","payload":{"args":{`+
			`"ns":"permission","ops":[{"op":"set","path":["defaultPreset"],"value":"read-only"}],"expectedRevision":4}}}`)
	if !strings.Contains(stale.body, `"code":"settings/conflict"`) {
		t.Fatalf("stale write body = %s", stale.body)
	}
	stored, err = os.ReadFile(settingsPath)
	if err != nil {
		t.Fatalf("read settings.json: %v", err)
	}
	if !strings.Contains(string(stored), `"defaultPreset":"danger-full-access"`) {
		t.Fatalf("stale write reached the file: %s", stored)
	}
}
