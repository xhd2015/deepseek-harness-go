package agent

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// digestOf pulls the digest a tool result reported, so a test can carry it into
// the next call the way a model would.
func digestOf(t *testing.T, output string) string {
	t.Helper()
	match := regexp.MustCompile(`<file_digest[^>]*>(fd1_[A-Za-z0-9_-]+)</file_digest>`).FindStringSubmatch(output)
	if match == nil {
		return ""
	}
	return match[1]
}

// TestReadDigestIsStableAndTracksContent is the contract the edit guard rests on:
// the value a read returns identifies those bytes and no others.
func TestReadDigestIsStableAndTracksContent(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	inv := ToolInvocation{SessionID: "digest-read"}
	writeTestFile(t, filepath.Join(root, "note.txt"), "alpha\n")

	first, isError := callTool(t, executor, inv, "read", map[string]any{"file_path": "note.txt"})
	if isError {
		t.Fatalf("read failed: %s", first)
	}
	again, _ := callTool(t, executor, inv, "read", map[string]any{"file_path": "note.txt"})
	if digestOf(t, first) == "" || digestOf(t, first) != digestOf(t, again) {
		t.Fatalf("digest is not stable: %q then %q", first, again)
	}
	writeTestFile(t, filepath.Join(root, "note.txt"), "alpha\nbeta\n")
	changed, _ := callTool(t, executor, inv, "read", map[string]any{"file_path": "note.txt"})
	if digestOf(t, changed) == digestOf(t, first) {
		t.Fatalf("digest survived a content change: %q", changed)
	}
}

// TestEditDigestVerdicts is the three-way contract: absent suggests a read,
// matched says nothing, mismatched cautions -- and all three apply the edit.
func TestEditDigestVerdicts(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	inv := ToolInvocation{SessionID: "digest-edit"}
	path := filepath.Join(root, "code.go")
	writeTestFile(t, path, "one\ntwo\n")

	read, _ := callTool(t, executor, inv, "read", map[string]any{"file_path": "code.go"})
	stale := digestOf(t, read)

	absent, isError := callTool(t, executor, inv, "edit", map[string]any{
		"file_path": "code.go", "old_string": "one", "new_string": "ONE",
	})
	if isError || !strings.Contains(absent, "<warning>"+digestWarningSuggested+"</warning>") {
		t.Fatalf("edit without a digest = %q, %v", absent, isError)
	}

	matched, isError := callTool(t, executor, inv, "edit", map[string]any{
		"file_path": "code.go", "old_string": "ONE", "new_string": "1",
		"file_digest": digestOf(t, absent),
	})
	if isError || strings.Contains(matched, "<warning>") {
		t.Fatalf("edit with the returned digest = %q, %v; want no warning", matched, isError)
	}

	// The digest taken before the two edits is now stale, and the edit still runs.
	mismatched, isError := callTool(t, executor, inv, "edit", map[string]any{
		"file_path": "code.go", "old_string": "two", "new_string": "2", "file_digest": stale,
	})
	if isError || !strings.Contains(mismatched, "<warning>"+digestWarningMismatched+"</warning>") {
		t.Fatalf("edit with a stale digest = %q, %v", mismatched, isError)
	}
	if content, err := os.ReadFile(path); err != nil || string(content) != "1\n2\n" {
		t.Fatalf("content = %q, %v; want every edit applied", content, err)
	}
}

// TestEditDigestExplainsAMissingOldString: when the literal is gone, the caution
// is the only thing that says why.
func TestEditDigestExplainsAMissingOldString(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	inv := ToolInvocation{SessionID: "digest-miss"}
	path := filepath.Join(root, "gone.go")
	writeTestFile(t, path, "first\n")
	read, _ := callTool(t, executor, inv, "read", map[string]any{"file_path": "gone.go"})
	stale := digestOf(t, read)
	writeTestFile(t, path, "second\n")

	output, isError := callTool(t, executor, inv, "edit", map[string]any{
		"file_path": "gone.go", "old_string": "first", "new_string": "third", "file_digest": stale,
	})
	if !isError {
		t.Fatalf("an edit whose literal vanished succeeded: %q", output)
	}
	if !strings.Contains(output, "old_string was not found") || !strings.Contains(output, digestWarningMismatched) {
		t.Fatalf("failure = %q; want the reason and the caution", output)
	}
}

// TestEditDigestCoversCRLFBytes: the digest is of the bytes on disk, so a CRLF
// file read and then edited matches instead of looking changed.
func TestEditDigestCoversCRLFBytes(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	inv := ToolInvocation{SessionID: "digest-crlf"}
	path := filepath.Join(root, "crlf.txt")
	writeTestFile(t, path, "alpha\r\nbeta\r\n")

	read, _ := callTool(t, executor, inv, "read", map[string]any{"file_path": "crlf.txt"})
	output, isError := callTool(t, executor, inv, "edit", map[string]any{
		"file_path": "crlf.txt", "old_string": "beta", "new_string": "gamma",
		"file_digest": digestOf(t, read),
	})
	if isError || strings.Contains(output, "<warning>") {
		t.Fatalf("CRLF edit with its own digest = %q, %v; want a clean match", output, isError)
	}
	// The digest returned afterwards must match what a fresh read reports.
	reread, _ := callTool(t, executor, inv, "read", map[string]any{"file_path": "crlf.txt"})
	if digestOf(t, output) == "" || digestOf(t, output) != digestOf(t, reread) {
		t.Fatalf("returned digest %q does not match a re-read %q", digestOf(t, output), digestOf(t, reread))
	}
}

// TestApplyPatchFileDigests covers the per-file half: matched files stay quiet, a
// stale entry cautions without refusing, and an entry-free file is called out.
func TestApplyPatchFileDigests(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	inv := ToolInvocation{SessionID: "digest-patch", Cwd: root}
	writeTestFile(t, filepath.Join(root, "a.txt"), "alpha\n")
	writeTestFile(t, filepath.Join(root, "b.txt"), "beta\n")

	readA, _ := callTool(t, executor, inv, "read", map[string]any{"file_path": "a.txt"})
	readB, _ := callTool(t, executor, inv, "read", map[string]any{"file_path": "b.txt"})
	digestA, digestB := digestOf(t, readA), digestOf(t, readB)
	if digestA == "" || digestB == "" {
		t.Fatal("reads returned no digest")
	}
	// b.txt changes after it was read.
	writeTestFile(t, filepath.Join(root, "b.txt"), "beta\nmore\n")

	patch := "*** Begin Patch\n*** Update File: a.txt\n@@\n-alpha\n+ALPHA\n*** Update File: b.txt\n@@\n beta\n+tail\n*** End Patch"
	output, isError := callTool(t, executor, inv, applyPatchToolName, map[string]any{
		"input":        patch,
		"file_digests": map[string]any{"a.txt": digestA, "./b.txt": digestB},
	})
	if isError {
		t.Fatalf("patch failed: %s", output)
	}
	if strings.Count(output, "file_digest:") != 2 {
		t.Fatalf("patch did not report a digest per file:\n%s", output)
	}
	if !strings.Contains(output, digestWarningMismatched) || !strings.Contains(output, "b.txt") {
		t.Fatalf("patch did not caution about the changed file:\n%s", output)
	}
	for _, path := range []string{"a.txt", "b.txt"} {
		content, err := os.ReadFile(filepath.Join(root, path))
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(content), strings.ToUpper(strings.TrimSuffix(path, ".txt"))) && !strings.Contains(string(content), "tail") {
			t.Fatalf("%s = %q; the patch did not apply", path, content)
		}
	}
}

// TestApplyPatchSuggestsReadForUnclaimedFiles: a file with no digest entry still
// applies, and the report names it.
func TestApplyPatchSuggestsReadForUnclaimedFiles(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	inv := ToolInvocation{SessionID: "digest-patch-suggest", Cwd: root}
	writeTestFile(t, filepath.Join(root, "c.txt"), "c\n")

	patch := "*** Begin Patch\n*** Update File: c.txt\n@@\n-c\n+C\n*** End Patch"
	output, isError := callTool(t, executor, inv, applyPatchToolName, map[string]any{"input": patch})
	if isError {
		t.Fatalf("patch failed: %s", output)
	}
	if !strings.Contains(output, "it is suggested to read these files before editing them: ") || !strings.Contains(output, "c.txt</warning>") {
		t.Fatalf("patch did not suggest a read:\n%s", output)
	}
}

// TestReadDirectoryListing covers the directory answer: subdirectories first and
// marked, files with sizes, and the warning that this is not what read is for.
func TestReadDirectoryListing(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	inv := ToolInvocation{SessionID: "read-dir"}
	if err := os.MkdirAll(filepath.Join(root, "tree", "zeta"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "tree", "alpha"), 0o755); err != nil {
		t.Fatal(err)
	}
	writeTestFile(t, filepath.Join(root, "tree", "note.txt"), "12345")

	output, isError := callTool(t, executor, inv, "read", map[string]any{"file_path": "tree"})
	if isError {
		t.Fatalf("directory read failed: %s", output)
	}
	want := fmt.Sprintf("<path>%s</path>\n<type>dir</type>\n<content>\nalpha/    dir\nzeta/     dir\nnote.txt  5 B\n</content>\n"+
		"<warning>read is only used for file, don't use it on dirs. Use glob to list or search a tree.</warning>",
		filepath.ToSlash(filepath.Join(root, "tree")))
	if output != want {
		t.Fatalf("directory listing:\n%s\nwant:\n%s", output, want)
	}
	if strings.Contains(output, "<file_digest>") {
		t.Fatal("a directory listing carried a digest")
	}

	// An empty directory still answers, rather than leaving a blank frame.
	empty, isError := callTool(t, executor, inv, "read", map[string]any{"file_path": "tree/alpha"})
	if isError || !strings.Contains(empty, "(empty directory)") {
		t.Fatalf("empty directory read = %q, %v", empty, isError)
	}
}

// TestReadDirectoryPagination keeps a huge directory from spending the context a
// whole tree would: offset/limit page it, and the tail says how much is left.
func TestReadDirectoryPagination(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	dir := filepath.Join(root, "many")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for index := 0; index < 205; index++ {
		writeTestFile(t, filepath.Join(dir, fmt.Sprintf("f%03d.txt", index)), "x")
	}
	inv := ToolInvocation{SessionID: "read-dir-page"}
	output, isError := callTool(t, executor, inv, "read", map[string]any{"file_path": "many"})
	if isError {
		t.Fatalf("directory read failed: %s", output)
	}
	if !strings.Contains(output, "(and 5 more. Use offset=201 to continue.)") {
		t.Fatalf("default limit is not 200:\n%s", output)
	}
	output, isError = callTool(t, executor, inv, "read", map[string]any{"file_path": "many", "offset": 203})
	if isError || !strings.Contains(output, "f202.txt") || strings.Contains(output, "f200.txt") {
		t.Fatalf("paged listing = %q, %v", output, isError)
	}
}

// TestDigestIsOfferedToEdit: the value a read returns says what to do with it.
// An optional field explained only in prose is a field a model never passes.
func TestDigestIsOfferedToEdit(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	inv := ToolInvocation{SessionID: "digest-hint"}
	writeTestFile(t, filepath.Join(root, "hint.txt"), "content\n")

	output, isError := callTool(t, executor, inv, "read", map[string]any{"file_path": "hint.txt"})
	if isError {
		t.Fatalf("read failed: %s", output)
	}
	if !strings.Contains(output, `<file_digest hint="pass to edit">fd1_`) {
		t.Fatalf("read did not offer its digest to edit: %q", output)
	}
	edited, isError := callTool(t, executor, inv, "edit", map[string]any{
		"file_path": "hint.txt", "old_string": "content", "new_string": "changed",
	})
	if isError || !strings.Contains(edited, `<file_digest hint="pass to edit">fd1_`) {
		t.Fatalf("edit did not hand back a digest for the next edit: %q, %v", edited, isError)
	}
}

// TestJobOutputTimeoutWording pins the message DSH gives for a zero timeout, and
// that the argument is judged before the job id is resolved.
func TestJobOutputTimeoutWording(t *testing.T) {
	executor, _ := newToolTestExecutor(t)
	output, isError := callTool(t, executor, ToolInvocation{SessionID: "job-wording"}, "job_output", map[string]any{
		"job_id": "bash-missing", "timeout_ms": 0,
	})
	want := "invalid timeout_ms: expected a positive number of milliseconds, got 0"
	if !isError || output != want {
		t.Fatalf("job_output = %q, %v; want %q", output, isError, want)
	}
}
