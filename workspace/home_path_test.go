package workspace

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPersistedWorkspacePathsFoldHome(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := t.TempDir()
	registry, err := Open(dir)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	project := filepath.Join(home, "Projects", "x")
	item, created := registry.Add(project)
	if !created {
		t.Fatal("Add did not report a new workspace")
	}
	registry.SetSessions(project, []string{"session-a"})

	raw, err := os.ReadFile(filepath.Join(dir, FileName))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"path": "~/Projects/x"`) {
		t.Fatalf("workspace.json did not fold home path:\n%s", raw)
	}
	if strings.Contains(string(raw), home) {
		t.Fatalf("workspace.json contains absolute home path:\n%s", raw)
	}

	again, created := registry.Add("~/Projects/x")
	if created || again.ID != item.ID {
		t.Fatalf("portable spelling created a second workspace: %+v created=%v", again, created)
	}

	reopened, err := Open(dir)
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	got, ok := reopened.Get(item.ID)
	if !ok || got.Path != project {
		t.Fatalf("reopened workspace = %+v ok=%v, want path %q", got, ok, project)
	}
	reopened.SetSessions("~/Projects/x", []string{"session-b"})
	raw, err = os.ReadFile(filepath.Join(dir, FileName))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"session-b"`) || strings.Contains(string(raw), home) {
		t.Fatalf("workspace.json after portable SetSessions:\n%s", raw)
	}

	outside, created := reopened.Add("/opt/eluc-container")
	if !created {
		t.Fatal("outside-home workspace was not created")
	}
	if outside.Path != "/opt/eluc-container" {
		t.Fatalf("outside-home path = %q", outside.Path)
	}
}

func TestLegacyAbsoluteWorkspacePathLoadsAndRewrites(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := t.TempDir()
	project := filepath.Join(home, "Projects", "legacy")
	now := "2026-12-22T00:00:00.000Z"
	unit := unitFile{
		Unit: unitHeader{Name: UnitName, Version: UnitVersion},
		Global: globalIndex{
			Initialized:  true,
			WorkspaceIDs: []string{"ws-legacy"},
		},
		Tables: map[string]map[string]map[string]any{
			"workspaces": {
				"ws-legacy": {
					"path":       project,
					"title":      "legacy",
					"sessionIds": []any{},
					"createdAt":  now,
					"updatedAt":  now,
				},
			},
		},
	}
	raw, err := json.Marshal(unit)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, FileName), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	registry, err := Open(dir)
	if err != nil {
		t.Fatalf("Open legacy: %v", err)
	}
	item, ok := registry.Get("ws-legacy")
	if !ok || item.Path != project {
		t.Fatalf("legacy workspace = %+v ok=%v", item, ok)
	}
	registry.SetSessions(project, []string{"session-legacy"})
	rewritten, err := os.ReadFile(filepath.Join(dir, FileName))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(rewritten), `"path": "~/Projects/legacy"`) {
		t.Fatalf("legacy workspace was not rewritten portably:\n%s", rewritten)
	}
}
