package agent

import (
	"context"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestEveryCommittedToolCallGetsAResult is DSH's ToolCallRecovery guarantee: a step
// that ends early must not leave a tool/call without a tool/result, because the next
// request would carry a call the model never got an answer to.
func TestEveryCommittedToolCallGetsAResult(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	blocks := []llm.ContentBlock{
		{Type: "tool-call", ID: "call-1", Name: "bash", Arguments: `{"command":"true"}`},
		{Type: "tool-call", ID: "call-2", Name: "read", Arguments: `{"path":"/etc/hosts"}`},
	}
	calls, err := runner.appendToolCalls(opened, 1, 1, blocks)
	if err != nil {
		t.Fatal(err)
	}
	if len(calls) != 2 {
		t.Fatalf("committed %d calls, want 2", len(calls))
	}
	// Only the first one got a result before the step ended.
	for _, call := range calls[:1] {
		runner.appendToolResult(opened, 1, 1, call, runner.executeTool(context.Background(), opened, call))
	}
	if err := runner.answerMissingToolResults(opened, 1, 1, calls); err != nil {
		t.Fatal(err)
	}

	answered := map[int64]bool{}
	for _, event := range opened.Events() {
		if event.Type != session.EventToolResult {
			continue
		}
		for _, source := range event.SourceEventSeqs {
			answered[source] = true
		}
	}
	for _, call := range calls {
		if !answered[call.seq] {
			t.Fatalf("call %s (seq %d) has no result", call.block.ID, call.seq)
		}
	}
	// Recovery is idempotent: a call that already has a result is not answered twice.
	before := 0
	for _, event := range opened.Events() {
		if event.Type == session.EventToolResult {
			before++
		}
	}
	if err := runner.answerMissingToolResults(opened, 1, 1, calls); err != nil {
		t.Fatal(err)
	}
	after := 0
	for _, event := range opened.Events() {
		if event.Type == session.EventToolResult {
			after++
		}
	}
	if after != before {
		t.Fatalf("a second recovery wrote %d extra results", after-before)
	}
}
