package agent

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// toolCallMessage builds the surface event an assistant step writes when it asks
// for n tool calls.
func toolCallMessage(t *testing.T, seq, turn, step int64, calls int) session.Event {
	t.Helper()
	content := make([]any, 0, calls)
	for i := 0; i < calls; i++ {
		content = append(content, map[string]any{"type": "tool-call", "id": "c", "name": "bash", "arguments": "{}"})
	}
	data, err := json.Marshal(map[string]any{
		"turn": turn, "step": step,
		"message": map[string]any{"role": "assistant", "id": session.NewID(), "content": content},
	})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return session.Event{Seq: seq, Type: session.EventAssistantMessage, Data: data}
}

// toolResultEvent builds the surface event one tool result writes.
func toolResultEvent(t *testing.T, seq, turn, step int64) session.Event {
	t.Helper()
	data, err := json.Marshal(map[string]any{
		"turn": turn, "step": step,
		"message": map[string]any{"role": "tool", "toolCallId": "c", "content": []any{}},
	})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return session.Event{Seq: seq, Type: session.EventToolResult, Data: data}
}

// TestBalancedCutsSplitsAnOpenPair pins the reason the cut moves at all: a cut
// between a tool-call and its result would hand the model an orphaned call.
func TestBalancedCutsSplitsAnOpenPair(t *testing.T) {
	call := toolCallMessage(t, 0, 1, 1, 2)
	first := toolResultEvent(t, 1, 1, 1)
	second := toolResultEvent(t, 2, 1, 1)
	events := []session.Event{call, first, second}
	cuts := balancedCuts(events, compactionNodesOf(events))
	if !cuts[0] {
		t.Fatal("the cut before the surface is always balanced")
	}
	if cuts[1] || cuts[2] {
		t.Fatalf("cuts inside an open pair are balanced: %v", cuts)
	}
	if !cuts[3] {
		t.Fatal("the cut after both results is balanced")
	}
}

// TestBalancedCutsClosesEndedSteps is the fix for a failed step that appended
// tool-calls without results: its step/end closes them, so later cuts are usable
// and a compaction can still shrink the session.
func TestBalancedCutsClosesEndedSteps(t *testing.T) {
	call := toolCallMessage(t, 0, 1, 1, 2)
	answered := toolResultEvent(t, 1, 1, 1)
	ended := session.Event{Seq: 2, Type: session.EventStepEnd, Data: []byte(`{"turn":1,"step":1}`)}
	events := []session.Event{call, answered, ended}
	surface := []session.Event{call, answered}
	cuts := balancedCuts(events, compactionNodesOf(surface))
	if !cuts[2] {
		t.Fatalf("a step/end left the pairing open: %v", cuts)
	}
}

func TestBalancedCutsUseReplacementPosition(t *testing.T) {
	call := toolCallMessage(t, 0, 1, 1, 1)
	original := toolResultEvent(t, 1, 1, 1)
	ended := session.Event{Seq: 2, Type: session.EventStepEnd, Data: []byte(`{"turn":1,"step":1}`)}
	next := session.Event{Seq: 3, Type: session.EventUserMessage}
	replacement := toolResultEvent(t, 4, 1, 1)
	cuts := balancedCuts(
		[]session.Event{call, original, ended, next, replacement},
		compactionNodesOf([]session.Event{call, replacement, next}),
	)
	if cuts[1] || !cuts[2] || !cuts[3] {
		t.Fatalf("cuts = %v, want unbalanced only between the call and its result", cuts)
	}
}

// TestBalancedCutsIgnoresAnOrphanResult keeps a log whose call rows are absent
// from freezing every cut: a result with no outstanding call leaves the balance
// where it was instead of driving it negative.
func TestBalancedCutsIgnoresAnOrphanResult(t *testing.T) {
	result := toolResultEvent(t, 0, 1, 1)
	events := []session.Event{result}
	cuts := balancedCuts(events, compactionNodesOf(events))
	if !cuts[1] {
		t.Fatalf("an orphan result unbalanced the cut: %v", cuts)
	}
}

// TestSummarizerRetainTokensMatchesDSH pins the numbers DSH asserts for
// retainTokensForSummarizer (compaction-basic/tests/compaction-basic.spec.ts).
func TestSummarizerRetainTokensMatchesDSH(t *testing.T) {
	cases := []struct {
		name                                  string
		total, window, surface, first, expect int64
	}{
		{"under the window", 1_000, 500_000, 1_000, 100, 0},
		{"over the window", 501_179, 500_000, 376_893, 1_559, 501_179 - 500_000 + 40_000},
		{"no window", 100, 0, 100, 10, 0},
		{"surface is the limit", 8_000, 128, 4_000, 400, 3_600},
	}
	for _, test := range cases {
		if got := summarizerRetainTokens(test.total, test.window, test.surface, test.first); got != test.expect {
			t.Errorf("%s: retain = %d, want %d", test.name, got, test.expect)
		}
	}
}

// TestCompactionInstructionMatchesDSH pins the directive word for word: it is the
// final user message of the auxiliary call, and DSH changed it in 0.2.3-alpha.4
// from an eight-section template to this short brief.
func TestCompactionInstructionMatchesDSH(t *testing.T) {
	want := "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.\n\n" +
		"Include:\n" +
		"- Current progress and key decisions made\n" +
		"- Important context, constraints, or user preferences\n" +
		"- What remains to be done (clear next steps)\n" +
		"- Any critical data, examples, or references needed to continue\n\n" +
		"Be concise, structured, and focused on helping the next LLM seamlessly continue the work.\n\n" +
		"- Output only the checkpoint text: do not call any tool.\n" +
		"- If the conversation contains an earlier " + summaryOpenTag + " block, preserve facts that are still true and merge newer information into this summary instead of copying it forward.\n"
	if compactionInstruction != want {
		t.Fatalf("instruction drifted from DSH:\n%q\nwant:\n%q", compactionInstruction, want)
	}
	if !strings.Contains(compactionInstruction, summaryOpenTag) {
		t.Fatal("the prior-checkpoint rule must name the summary tag the reader looks for")
	}
}

func compactionNodesOf(events []session.Event) []compactionNode {
	nodes := make([]compactionNode, 0, len(events))
	for _, event := range events {
		nodes = append(nodes, compactionNodeOf(event))
	}
	return nodes
}
