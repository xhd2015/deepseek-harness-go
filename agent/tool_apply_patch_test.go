package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func readFileForTest(t *testing.T, path string) string {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func applyPatchOutcome(t *testing.T, executor *ToolExecutor, root, patch string) (string, ToolOutcome) {
	t.Helper()
	inv := ToolInvocation{SessionID: "s", SessionDir: root, Cwd: root, Name: applyPatchToolName}
	encoded, err := json.Marshal(map[string]any{"input": patch})
	if err != nil {
		t.Fatal(err)
	}
	inv.Arguments = string(encoded)
	outcome := executor.ExecuteOutcome(context.Background(), inv)
	return outcome.Text, outcome
}

// TestApplyPatchCommitsEveryOperation: one patch adds, updates, deletes and moves
// files, and the report names each effect in DSH's wording.
func TestApplyPatchCommitsEveryOperation(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	writeTestFile(t, filepath.Join(root, "b.txt"), "one\ntwo\n")
	writeTestFile(t, filepath.Join(root, "d.txt"), "gone\n")
	patch := "*** Begin Patch\n" +
		"*** Add File: a.txt\n+hello\n" +
		"*** Update File: b.txt\n*** Move to: c.txt\n one\n-two\n+TWO\n" +
		"*** Delete File: d.txt\n" +
		"*** End Patch"
	text, outcome := applyPatchOutcome(t, executor, root, patch)
	if outcome.IsError {
		t.Fatalf("patch failed: %s", text)
	}
	want := "Success. Updated the following files:\nA " + filepath.Join(root, "a.txt") +
		"\nM " + filepath.Join(root, "c.txt") + "\nD " + filepath.Join(root, "d.txt")
	if text != want {
		t.Fatalf("text = %q\nwant  %q", text, want)
	}
	if got := readFileForTest(t, filepath.Join(root, "a.txt")); got != "hello\n" {
		t.Fatalf("a.txt = %q", got)
	}
	if got := readFileForTest(t, filepath.Join(root, "c.txt")); got != "one\nTWO\n" {
		t.Fatalf("c.txt = %q", got)
	}
	if _, err := os.Stat(filepath.Join(root, "b.txt")); !os.IsNotExist(err) {
		t.Fatalf("source still exists: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "d.txt")); !os.IsNotExist(err) {
		t.Fatalf("deleted file still exists: %v", err)
	}
	meta, ok := outcome.Meta.(map[string]any)
	if !ok {
		t.Fatalf("meta = %T", outcome.Meta)
	}
	if meta["stopped"] != false {
		t.Fatalf("stopped = %v", meta["stopped"])
	}
	diffs, _ := meta["diffs"].([]any)
	// Only the update produces a diff: a creation stores none, and a deletion is
	// reported as removed text.
	paths := make([]string, 0, len(diffs))
	for _, raw := range diffs {
		diff, _ := raw.(map[string]any)
		paths = append(paths, diff["path"].(string))
	}
	joined := strings.Join(paths, ",")
	// A move removes its source (a deletion diff) and creates its destination
	// (a creation stores none), so the reported diffs name the source.
	if !strings.Contains(joined, filepath.Join(root, "b.txt")) || !strings.Contains(joined, filepath.Join(root, "d.txt")) {
		t.Fatalf("diff paths = %v", paths)
	}
}

// TestApplyPatchRejectsWithoutWriting: a patch that fails preflight changes
// nothing at all, and the error names every problem.
func TestApplyPatchRejectsWithoutWriting(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	writeTestFile(t, filepath.Join(root, "keep.txt"), "original\n")
	patch := "*** Begin Patch\n" +
		"*** Update File: keep.txt\n-original\n+changed\n" +
		"*** Update File: missing.txt\n-x\n+y\n" +
		"*** End Patch"
	text, outcome := applyPatchOutcome(t, executor, root, patch)
	if !outcome.IsError {
		t.Fatalf("patch succeeded: %s", text)
	}
	if !strings.HasPrefix(text, "Patch rejected before any change (1 problems):") {
		t.Fatalf("text = %q", text)
	}
	if got := readFileForTest(t, filepath.Join(root, "keep.txt")); got != "original\n" {
		t.Fatalf("keep.txt = %q, want the original", got)
	}
}

// TestApplyPatchStopsAfterAFailure: a commit failure stops later operations and
// reports completed, failed and not executed separately.
func TestApplyPatchStopsAfterAFailure(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	writeTestFile(t, filepath.Join(root, "a.txt"), "a\n")
	writeTestFile(t, filepath.Join(root, "b.txt"), "b\n")
	locked := filepath.Join(root, "locked")
	if err := os.MkdirAll(locked, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(locked, 0o755) })
	patch := "*** Begin Patch\n" +
		"*** Update File: a.txt\n-a\n+A\n" +
		"*** Add File: locked/new.txt\n+x\n" +
		"*** Update File: b.txt\n-b\n+B\n" +
		"*** End Patch"
	text, outcome := applyPatchOutcome(t, executor, root, patch)
	// A commit failure is not a tool error: the report keeps the completed effects
	// and names the failure, so completed diff metadata survives.
	if outcome.IsError {
		t.Fatalf("a commit failure was reported as a tool error: %s", text)
	}
	if !strings.HasPrefix(text, "Patch stopped after 1 of 3 operations.") {
		t.Fatalf("text = %q", text)
	}
	if !strings.Contains(text, "Failed:") || !strings.Contains(text, "Not executed:") {
		t.Fatalf("text = %q", text)
	}
	if got := readFileForTest(t, filepath.Join(root, "a.txt")); got != "A\n" {
		t.Fatalf("a.txt = %q, want the first operation committed", got)
	}
	if got := readFileForTest(t, filepath.Join(root, "b.txt")); got != "b\n" {
		t.Fatalf("b.txt = %q, want it untouched", got)
	}
}

// TestApplyPatchDoesNotRequireARead: DSH's write/edit/apply_patch have no
// read-before-write policy, so patching a file nobody read must succeed. This is
// the one place it deliberately differs from this executor's edit/write gate.
func TestApplyPatchDoesNotRequireARead(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	writeTestFile(t, filepath.Join(root, "fresh.txt"), "old\n")
	patch := "*** Begin Patch\n*** Update File: fresh.txt\n-old\n+new\n*** End Patch"
	text, outcome := applyPatchOutcome(t, executor, root, patch)
	if outcome.IsError {
		t.Fatalf("patch was refused: %s", text)
	}
	if got := readFileForTest(t, filepath.Join(root, "fresh.txt")); got != "new\n" {
		t.Fatalf("fresh.txt = %q", got)
	}
}

// TestApplyPatchSchemaAndPresets: the schema carries exactly one argument, and
// the tool follows this backend's own preset table.
func TestApplyPatchSchemaAndPresets(t *testing.T) {
	definition := applyPatchDefinition()
	properties, _ := definition.Parameters["properties"].(map[string]any)
	if len(properties) != 1 {
		t.Fatalf("properties = %v, want only input", properties)
	}
	if _, ok := properties["input"]; !ok {
		t.Fatalf("properties = %v", properties)
	}
	executor, _ := newToolTestExecutor(t)
	names := func(preset string) map[string]bool {
		allowed := map[string]bool{}
		for _, tool := range executor.toolsFor(preset) {
			allowed[tool.Name] = true
		}
		return allowed
	}
	if !names("standard")[applyPatchToolName] || !names("creator")[applyPatchToolName] {
		t.Fatal("standard/creator must offer apply_patch")
	}
	if names("minimal")[applyPatchToolName] {
		t.Fatal("minimal must not offer apply_patch")
	}
}
