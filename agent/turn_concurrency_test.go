package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// fakeRg installs a ripgrep stand-in that records every start and end, so a test
// can read the overlap out of the file instead of trusting a duration. A pattern
// containing "slow" sleeps long enough for the overlap to be visible.
func fakeRg(t *testing.T) string {
	t.Helper()
	bin := t.TempDir()
	log := filepath.Join(bin, "rg.log")
	script := "#!/bin/sh\n" +
		"echo start >> " + log + "\n" +
		"case \"$*\" in *slow*) sleep 0.3 ;; *) sleep 0.02 ;; esac\n" +
		"echo end >> " + log + "\n"
	if err := os.WriteFile(filepath.Join(bin, "rg"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	return log
}

// maxOverlap reads the deepest start/end overlap from an rg log.
func maxOverlap(t *testing.T, logPath string) int {
	t.Helper()
	raw, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatal(err)
	}
	current, deepest := 0, 0
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		switch line {
		case "start":
			current++
			if current > deepest {
				deepest = current
			}
		case "end":
			current--
		}
	}
	return deepest
}

// newConcurrencySession opens a session whose working directory is cwd.
func newConcurrencySession(t *testing.T, cwd string) *session.Session {
	t.Helper()
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(cwd, "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	t.Cleanup(func() { _ = opened.Close() })
	return opened
}

// globCall builds one pending glob call.
func globCall(id, pattern string, seq int64) pendingCall {
	return pendingCall{
		block: llm.ContentBlock{Type: "tool-call", ID: id, Name: "glob", Arguments: `{"pattern":"` + pattern + `"}`},
		seq:   seq,
	}
}

// resultOrder lists the call ids of the committed tool results, in log order.
func resultOrder(t *testing.T, opened *session.Session) []string {
	t.Helper()
	order := []string{}
	for _, event := range opened.Events() {
		if event.Type != session.EventToolResult {
			continue
		}
		var stored struct {
			Message struct {
				ToolCallID string `json:"toolCallId"`
			} `json:"message"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			t.Fatal(err)
		}
		order = append(order, stored.Message.ToolCallID)
	}
	return order
}

// TestConcurrencySafeCallsOverlap is DSH's parallel batch: two reads of one step
// run at the same time instead of one after the other.
//
// The proof is the ripgrep log, not the clock: this machine's process startup is
// slow enough to swallow a 300ms sleep, and an overlap nobody can read out of the
// log is not worth asserting.
func TestConcurrencySafeCallsOverlap(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	log := fakeRg(t)
	runner := &Runner{tools: executor}
	opened := newConcurrencySession(t, root)
	calls := []pendingCall{globCall("call-1", "slow-one", 1), globCall("call-2", "slow-two", 2)}

	runner.runToolCalls(context.Background(), opened, 1, 1, calls)
	if overlap := maxOverlap(t, log); overlap != 2 {
		t.Fatalf("the two reads never ran at once: deepest overlap %d", overlap)
	}
	if order := resultOrder(t, opened); strings.Join(order, ",") != "call-1,call-2" {
		t.Fatalf("results committed out of model order: %v", order)
	}
}

// TestOverlappingResultsCommitInModelOrder: the fast call finishes first and still
// commits second, because the model's order is the log's order.
func TestOverlappingResultsCommitInModelOrder(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	fakeRg(t)
	runner := &Runner{tools: executor}
	opened := newConcurrencySession(t, root)
	calls := []pendingCall{globCall("call-1", "slow-first", 1), globCall("call-2", "fast-second", 2)}

	runner.runToolCalls(context.Background(), opened, 1, 1, calls)
	if order := resultOrder(t, opened); strings.Join(order, ",") != "call-1,call-2" {
		t.Fatalf("results committed out of model order: %v", order)
	}
}

// TestExclusiveCallIsABarrier: a bash call between two reads stops the group, so
// the two reads never overlap each other or the shell.
func TestExclusiveCallIsABarrier(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	log := fakeRg(t)
	runner := &Runner{tools: executor}
	opened := newConcurrencySession(t, root)
	calls := []pendingCall{
		globCall("call-1", "slow-one", 1),
		{
			block: llm.ContentBlock{Type: "tool-call", ID: "call-2", Name: "bash", Arguments: `{"command":"true"}`},
			seq:   2,
		},
		globCall("call-3", "slow-two", 3),
	}

	runner.runToolCalls(context.Background(), opened, 1, 1, calls)
	if overlap := maxOverlap(t, log); overlap != 1 {
		t.Fatalf("two reads ran at once across a barrier: overlap %d", overlap)
	}
	if order := resultOrder(t, opened); strings.Join(order, ",") != "call-1,call-2,call-3" {
		t.Fatalf("results committed out of model order: %v", order)
	}
}

// TestOverlappingGroupIsBounded: the pool never exceeds DSH's
// DEFAULT_MAX_PARALLEL_TOOL_CALLS, however many calls one step carries.
func TestOverlappingGroupIsBounded(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	log := fakeRg(t)
	runner := &Runner{tools: executor}
	opened := newConcurrencySession(t, root)
	calls := make([]pendingCall, 0, toolParallelLimit+2)
	for index := 0; index < toolParallelLimit+2; index++ {
		calls = append(calls, globCall("call-"+strconv.Itoa(index+1), "slow-"+strconv.Itoa(index), int64(index+1)))
	}

	runner.runToolCalls(context.Background(), opened, 1, 1, calls)
	if overlap := maxOverlap(t, log); overlap != toolParallelLimit {
		t.Fatalf("the pool reached %d concurrent calls, want %d", overlap, toolParallelLimit)
	}
	if order := resultOrder(t, opened); len(order) != len(calls) {
		t.Fatalf("%d results for %d calls", len(order), len(calls))
	}
}
