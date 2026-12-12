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
		"\n  file_digest: " + fileDigestOfPath(filepath.Join(root, "a.txt")) +
		"\nM " + filepath.Join(root, "c.txt") +
		"\n  file_digest: " + fileDigestOfPath(filepath.Join(root, "c.txt")) +
		"\nD " + filepath.Join(root, "d.txt") +
		"\n<warning>it is suggested to read these files before editing them: " +
		filepath.Join(root, "a.txt") + ", " + filepath.Join(root, "c.txt") + "</warning>"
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
	if meta["phase"] != "commit" || meta["cancelled"] != false {
		t.Fatalf("meta = %v", meta)
	}
	operations, _ := meta["operations"].([]any)
	if len(operations) != 3 {
		t.Fatalf("operations = %v", meta["operations"])
	}
	// Every completed operation carries path/before/after, and a move records
	// both endpoints so its destination is part of the value.
	var move map[string]any
	var paths []string
	for _, raw := range operations {
		operation, _ := raw.(map[string]any)
		if operation["kind"] == "move" {
			move = operation
		}
		for _, change := range operation["changes"].([]any) {
			entry, _ := change.(map[string]any)
			paths = append(paths, entry["path"].(string))
			if _, ok := entry["before"]; !ok {
				t.Fatalf("change without before: %v", entry)
			}
		}
	}
	joined := strings.Join(paths, ",")
	if !strings.Contains(joined, filepath.Join(root, "c.txt")) || !strings.Contains(joined, filepath.Join(root, "b.txt")) {
		t.Fatalf("change paths = %v", paths)
	}
	if move == nil {
		t.Fatalf("no move operation: %v", operations)
	}
	changes := move["changes"].([]any)
	if len(changes) != 2 {
		t.Fatalf("move changes = %v", changes)
	}
	destination, _ := changes[1].(map[string]any)
	if destination["path"] != filepath.Join(root, "c.txt") || destination["before"] != nil {
		t.Fatalf("move destination = %v", destination)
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

// TestApplyPatchSchemaAndPresets: the schema carries the patch text and the
// optional per-file digests, and the tool follows this backend's own preset table.
func TestApplyPatchSchemaAndPresets(t *testing.T) {
	definition := applyPatchDefinition()
	properties, _ := definition.Parameters["properties"].(map[string]any)
	if len(properties) != 2 {
		t.Fatalf("properties = %v, want input and file_digests", properties)
	}
	if _, ok := properties["file_digests"]; !ok {
		t.Fatalf("properties = %v, want file_digests among them", properties)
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

// TestApplyPatchRefusalWording: DSH's preflight messages are part of the tool's
// contract, so the missing source names the verb and the path, not an internal
// sentence.
func TestApplyPatchRefusalWording(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	patch := "*** Begin Patch\n*** Update File: nope.txt\n-x\n+y\n*** End Patch"
	text, outcome := applyPatchOutcome(t, executor, root, patch)
	if !outcome.IsError {
		t.Fatalf("patch succeeded: %s", text)
	}
	want := "only one"
	_ = want
	if !strings.Contains(text, "cannot edit ") || !strings.Contains(text, "not found") {
		t.Fatalf("text = %q", text)
	}
	if !strings.Contains(text, filepath.Join(root, "nope.txt")) {
		t.Fatalf("text = %q, want the path", text)
	}
	// A hunk that does not match names the patch line and the first old line.
	writeTestFile(t, filepath.Join(root, "file.txt"), "alpha\n")
	mismatch := "*** Begin Patch\n*** Update File: file.txt\n-missing\n+new\n*** End Patch"
	text, outcome = applyPatchOutcome(t, executor, root, mismatch)
	if !outcome.IsError || !strings.Contains(text, "cannot patch ") || !strings.Contains(text, "does not match") {
		t.Fatalf("mismatch = %q", text)
	}
}

// TestApplyPatchAddOverwrites: without an observation policy DSH's add has no
// create-if-absent guard, so adding over an existing file replaces it.
func TestApplyPatchAddOverwrites(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	writeTestFile(t, filepath.Join(root, "existing.txt"), "old\n")
	patch := "*** Begin Patch\n*** Add File: existing.txt\n+new\n*** End Patch"
	text, outcome := applyPatchOutcome(t, executor, root, patch)
	if outcome.IsError {
		t.Fatalf("add over an existing file was refused: %s", text)
	}
	if got := readFileForTest(t, filepath.Join(root, "existing.txt")); got != "new\n" {
		t.Fatalf("content = %q", got)
	}
}

// TestApplyPatchDisplayKeepsTheWorkspaceSpelling: a workspace reached through a
// symlink is reported as the caller spelled it, the way DSH's displayPath is.
func TestApplyPatchDisplayKeepsTheWorkspaceSpelling(t *testing.T) {
	base := t.TempDir()
	real := filepath.Join(base, "real")
	if err := os.MkdirAll(real, 0o755); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(base, "link")
	if err := os.Symlink(real, link); err != nil {
		t.Skipf("symlink unavailable: %v", err)
	}
	writeTestFile(t, filepath.Join(real, "a.txt"), "old\n")
	executor := NewToolExecutor(link)
	patch := "*** Begin Patch\n*** Update File: a.txt\n-old\n+new\n*** End Patch"
	text, outcome := applyPatchOutcome(t, executor, link, patch)
	if outcome.IsError {
		t.Fatalf("patch failed: %s", text)
	}
	if !strings.Contains(text, filepath.Join(link, "a.txt")) {
		t.Fatalf("text = %q, want the %s spelling", text, link)
	}
}
