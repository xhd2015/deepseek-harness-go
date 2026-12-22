package session

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestProjectKeyFoldsHome(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	cwd := filepath.Join(home, "Projects", "x")
	if got, want := ProjectKey(cwd), "--~007E-Projects-x--"; got != want {
		t.Fatalf("ProjectKey(%q) = %q, want %q", cwd, got, want)
	}
	if got, want := ProjectKey(home), "--~007E--"; got != want {
		t.Fatalf("ProjectKey(home) = %q, want %q", got, want)
	}
	if got, want := ProjectKey("/opt/eluc-container"), "--opt-eluc-container--"; got != want {
		t.Fatalf("ProjectKey(outside) = %q, want %q", got, want)
	}
}

func TestHeaderCwdPersistsHomeRelative(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	cwd := filepath.Join(home, "Projects", "x")
	header := Header{
		Type:            "session",
		Version:         FormatVersion,
		ID:              "session-abc",
		CreatedAt:       1,
		Cwd:             cwd,
		IsSeeded:        false,
		DelegationDepth: 0,
	}
	raw, err := EncodeHeader(header)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"cwd":"~/Projects/x"`) {
		t.Fatalf("encoded header did not fold home path: %s", raw)
	}
	if strings.Contains(string(raw), home) {
		t.Fatalf("encoded header contains absolute home path: %s", raw)
	}
	decoded, err := DecodeHeader(raw)
	if err != nil {
		t.Fatal(err)
	}
	if decoded.Cwd != cwd {
		t.Fatalf("decoded cwd = %q, want %q", decoded.Cwd, cwd)
	}

	// A legacy header with an absolute cwd still decodes and rewrites portably.
	legacy := `{"type":"session","version":4,"id":"session-legacy","createdAt":1,"cwd":` +
		mustJSONString(cwd) + `,"isSeeded":false,"delegationDepth":0}`
	decodedLegacy, err := DecodeHeader([]byte(legacy))
	if err != nil {
		t.Fatal(err)
	}
	if decodedLegacy.Cwd != cwd {
		t.Fatalf("legacy decoded cwd = %q, want %q", decodedLegacy.Cwd, cwd)
	}
	rawLegacy, err := EncodeHeader(decodedLegacy)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(rawLegacy), `"cwd":"~/Projects/x"`) {
		t.Fatalf("legacy header was not rewritten portably: %s", rawLegacy)
	}

	// Relative and unsupported ~user paths are refused.
	for _, bad := range []string{"relative/path", "~other/path"} {
		line, err := json.Marshal(Header{
			Type: "session", Version: FormatVersion, ID: "session-bad", CreatedAt: 1,
			Cwd: bad, IsSeeded: false, DelegationDepth: 0,
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := DecodeHeader(line); err == nil {
			t.Fatalf("DecodeHeader accepted cwd %q", bad)
		}
	}
}

func mustJSONString(s string) string {
	raw, _ := json.Marshal(s)
	return string(raw)
}

func TestStoreCreateHomeRelativeAndLegacyKeyReadable(t *testing.T) {
	home := t.TempDir()
	cwd := filepath.Join(home, "Projects", "x")
	if err := os.MkdirAll(cwd, 0o755); err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()

	// Create under a different HOME so the directory key is the legacy
	// absolute-path key.
	t.Setenv("HOME", t.TempDir())
	store, err := NewStore(root)
	if err != nil {
		t.Fatal(err)
	}
	legacy, err := store.Create(cwd, "std-no-subagent")
	if err != nil {
		t.Fatalf("create legacy-key session: %v", err)
	}
	legacyID, legacyDir := legacy.ID(), legacy.Dir()
	if err := legacy.Close(); err != nil {
		t.Fatal(err)
	}
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}

	t.Setenv("HOME", home)
	store, err = NewStore(root)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })

	created, err := store.Create(cwd, "std-no-subagent")
	if err != nil {
		t.Fatalf("create home-relative session: %v", err)
	}
	if created.Header().Cwd != cwd {
		t.Fatalf("created header cwd = %q, want %q", created.Header().Cwd, cwd)
	}
	wantDir := filepath.Join(root, ProjectKey(cwd), created.ID())
	if created.Dir() != wantDir {
		t.Fatalf("created dir = %q, want %q", created.Dir(), wantDir)
	}
	if !strings.Contains(created.Dir(), "--~007E-Projects-x--") {
		t.Fatalf("created dir key did not fold home: %q", created.Dir())
	}

	portable, err := store.Create("~/Projects/x", "std-no-subagent")
	if err != nil {
		t.Fatalf("create with portable cwd: %v", err)
	}
	if portable.Header().Cwd != cwd {
		t.Fatalf("portable header cwd = %q, want %q", portable.Header().Cwd, cwd)
	}

	entries, err := store.List()
	if err != nil {
		t.Fatal(err)
	}
	foundLegacy := false
	for _, entry := range entries {
		if entry.Header.ID == legacyID {
			foundLegacy = true
			if entry.Header.Cwd != cwd {
				t.Fatalf("legacy header cwd = %q, want %q", entry.Header.Cwd, cwd)
			}
		}
	}
	if !foundLegacy {
		t.Fatal("legacy absolute-key session missing from List")
	}
	if _, err := os.Stat(legacyDir); err != nil {
		t.Fatalf("legacy session dir disappeared: %v", err)
	}
	opened, err := store.Open(legacyID)
	if err != nil {
		t.Fatalf("Open legacy session: %v", err)
	}
	if opened.Header().Cwd != cwd {
		t.Fatalf("opened legacy header cwd = %q, want %q", opened.Header().Cwd, cwd)
	}
}
