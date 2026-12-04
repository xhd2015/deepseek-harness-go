package agent

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestGlobArgvPrunesDirectoryPrefix pins DSH's rg argv
// (packages/fs/tool-fs-search/src/glob.ts buildGlobCommand): a pattern with
// simple directory prefixes prunes the unrelated subtrees during traversal, which
// is what keeps a search for `eluc-react/package.json` from walking every file
// under the root first.
func TestGlobArgvPrunesDirectoryPrefix(t *testing.T) {
	argv := strings.Join(globArgv("eluc-react/package.json", "", false), " ")
	for _, want := range []string{"--files", "--glob=!**", "--glob={eluc-react}/", "--glob=eluc-react/package.json", "--sort=modified", "--no-ignore", "--hidden"} {
		if !strings.Contains(argv, want) {
			t.Errorf("argv missing %q:\n%s", want, argv)
		}
	}
	for _, name := range globVCSExcludes {
		if !strings.Contains(argv, "--glob=!**/"+name) {
			t.Errorf("argv does not exclude %s:\n%s", name, argv)
		}
	}
	// An explicit path turns pruning off: the root is the caller's choice and
	// ripgrep applies the globs relative to it.
	withPath := strings.Join(globArgv("eluc-react/package.json", "src", true), " ")
	if strings.Contains(withPath, "--glob={eluc-react}/") {
		t.Errorf("argv pruned under an explicit path:\n%s", withPath)
	}
	if !strings.HasSuffix(withPath, "-- src") {
		t.Errorf("explicit path is not behind --:\n%s", withPath)
	}
	// A pattern with no directory prefix cannot prune anything.
	plain := strings.Join(globArgv("*.txt", "", false), " ")
	if strings.Contains(plain, "--glob={") {
		t.Errorf("plain pattern pruned something:\n%s", plain)
	}
}

// TestGlobFallsBackWithoutRipgrep keeps the walk working where ripgrep is not
// installed: DSH always ships the binary, this build cannot.
func TestGlobFallsBackWithoutRipgrep(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	writeTestFile(t, filepath.Join(root, "sub", "a.txt"), "a")
	t.Setenv("PATH", t.TempDir())
	output, isError := callTool(t, executor, ToolInvocation{SessionID: "glob-norg"}, "glob", map[string]any{"pattern": "*.txt"})
	if isError || !strings.Contains(output, "sub/a.txt") {
		t.Fatalf("fallback glob = %q, %v", output, isError)
	}
}

// TestBashTimeoutWithoutJobRegistryKills: with no registry to promote into, the
// deadline still kills the command, DSH's fallback when background execution is
// unavailable.
func TestBashTimeoutWithoutJobRegistryKills(t *testing.T) {
	executor, _ := newToolTestExecutor(t)
	executor.jobs = nil
	output, isError := callTool(t, executor, ToolInvocation{SessionID: "bash-nojobs"}, "bash", map[string]any{
		"description": "Sleep briefly", "command": "sleep 2", "timeoutMs": 100,
	})
	if isError || !strings.Contains(output, "[timed out after 100ms]") {
		t.Fatalf("timeout without registry = %q, %v", output, isError)
	}
	_ = os.Getenv("PATH")
}
