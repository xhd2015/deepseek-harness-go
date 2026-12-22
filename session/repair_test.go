package session

import (
	"encoding/json"
	"strings"
	"testing"
)

// crashTail builds a log that died mid-step: a turn and step opened, two calls
// committed, only the first answered.
func crashTail(t *testing.T, cause string) (*Session, []Event) {
	t.Helper()
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	t.Cleanup(func() { _ = opened.Close() })
	if _, err := opened.Append(EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(EventStepStart, map[string]any{"turn": 1, "step": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"content": []any{
				map[string]any{"type": "tool-call", "id": "call-a", "name": "bash", "arguments": "{}"},
				map[string]any{"type": "tool-call", "id": "call-b", "name": "bash", "arguments": "{}"},
			},
		},
	}); err != nil {
		t.Fatal(err)
	}
	callA, err := opened.Append(EventToolCall, map[string]any{"turn": 1, "step": 1, "callId": "call-a", "name": "bash", "arguments": "{}"})
	if err != nil {
		t.Fatal(err)
	}
	callB, err := opened.Append(EventToolCall, map[string]any{"turn": 1, "step": 1, "callId": "call-b", "name": "bash", "arguments": "{}"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := opened.AppendWithSource(EventToolResult, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"role": "tool", "toolCallId": "call-a",
			"source":  map[string]any{"kind": "tool", "callId": "call-a"},
			"content": []any{map[string]any{"type": "text", "text": "done"}},
		},
	}, []int64{callA.Seq}); err != nil {
		t.Fatal(err)
	}
	_ = callB
	return opened, opened.Events()
}

// TestOpenTurnClosersRepairsACrashTail: an open turn gets one error result per
// unanswered call, then step/end and turn/end, with sequences continuing and the
// last timestamp reused.
func TestOpenTurnClosersRepairsACrashTail(t *testing.T) {
	_, events := crashTail(t, CloseCauseInterrupted)
	closers := OpenTurnClosers(events, CloseCauseInterrupted)
	if len(closers) != 3 {
		t.Fatalf("closers = %d events (%v), want result + step/end + turn/end", len(closers), eventTypes(closers))
	}
	if closers[0].Type != EventToolResult || closers[1].Type != EventStepEnd || closers[2].Type != EventTurnEnd {
		t.Fatalf("closure order = %v", eventTypes(closers))
	}
	last := events[len(events)-1]
	if closers[0].Seq != last.Seq+1 {
		t.Fatalf("first closer seq = %d, want %d", closers[0].Seq, last.Seq+1)
	}
	if closers[0].Time != last.Time {
		t.Fatal("the closer invented a timestamp instead of reusing the last one")
	}
	var result struct {
		Message struct {
			ID         string `json:"id"`
			ToolCallID string `json:"toolCallId"`
			Content    []struct {
				Text string `json:"text"`
			} `json:"content"`
		} `json:"message"`
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(closers[0].Data, &result); err != nil {
		t.Fatal(err)
	}
	// Only call-b is unanswered, and it started: that is an unknown outcome.
	if result.Message.ToolCallID != "call-b" {
		t.Fatalf("repaired %q, want call-b", result.Message.ToolCallID)
	}
	if result.Error.Code != ToolOutcomeUnknown {
		t.Fatalf("code = %q, want %s", result.Error.Code, ToolOutcomeUnknown)
	}
	if !strings.Contains(result.Message.Content[0].Text, "Do not retry blindly") {
		t.Fatalf("the wording does not warn against blind retries: %q", result.Message.Content[0].Text)
	}
	if !strings.HasPrefix(result.Message.ID, CloseCauseInterrupted+"-tool-result-call-b-") {
		t.Fatalf("message id = %q", result.Message.ID)
	}
}

// TestOpenTurnClosersDistinguishesForkWording: a fork seed must tell the model the
// parent may have finished the call after the branch point.
func TestOpenTurnClosersDistinguishesForkWording(t *testing.T) {
	_, events := crashTail(t, CloseCauseForked)
	closers := OpenTurnClosers(events, CloseCauseForked)
	if len(closers) == 0 {
		t.Fatal("a fork seed with an open tail was left open")
	}
	var result struct {
		Message struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		} `json:"message"`
	}
	if err := json.Unmarshal(closers[0].Data, &result); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(result.Message.Content[0].Text, "The history inherited by this branch") {
		t.Fatalf("fork wording missing: %q", result.Message.Content[0].Text)
	}
	var end struct {
		Reason struct {
			Kind string `json:"kind"`
		} `json:"reason"`
	}
	if err := json.Unmarshal(closers[len(closers)-1].Data, &end); err != nil {
		t.Fatal(err)
	}
	if end.Reason.Kind != CloseCauseForked {
		t.Fatalf("turn end reason = %q", end.Reason.Kind)
	}
}

// TestOpenTurnClosersLeavesABalancedLogAlone: a log that ends inside no turn needs
// nothing, so a clean session is never rewritten.
func TestOpenTurnClosersLeavesABalancedLogAlone(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = opened.Close() })
	if _, err := opened.Append(EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(EventTurnEnd, map[string]any{"turn": 1, "reason": map[string]any{"kind": "completed"}}); err != nil {
		t.Fatal(err)
	}
	if closers := OpenTurnClosers(opened.Events(), CloseCauseInterrupted); len(closers) != 0 {
		t.Fatalf("a balanced log produced %d closers", len(closers))
	}
}

// TestOpenTurnClosersAnswersACallWhoseStepClosedBeforeResult is the shape a
// failed tool/call append leaves: the assistant message committed the tool-call
// block, no tool/call row arrived, and the step closed -- while the turn itself
// stayed open because its turn/end write failed too. The repair must still answer
// the call before closing the turn, or every later request carries a dangling
// tool_use.
func TestOpenTurnClosersAnswersACallWhoseStepClosedBeforeResult(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = opened.Close() })
	if _, err := opened.Append(EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(EventStepStart, map[string]any{"turn": 1, "step": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"content": []any{
				map[string]any{"type": "tool-call", "id": "call-a", "name": "bash", "arguments": "{}"},
			},
		},
	}); err != nil {
		t.Fatal(err)
	}
	// The step closed even though the call never got a tool/call row or a result.
	if _, err := opened.Append(EventStepEnd, map[string]any{"turn": 1, "step": 1}); err != nil {
		t.Fatal(err)
	}

	events := opened.Events()
	closers := OpenTurnClosers(events, CloseCauseInterrupted)
	if len(closers) != 2 {
		t.Fatalf("closers = %d events (%v), want result + turn/end", len(closers), eventTypes(closers))
	}
	if closers[0].Type != EventToolResult || closers[1].Type != EventTurnEnd {
		t.Fatalf("closure order = %v, want tool/result then turn/end", eventTypes(closers))
	}
	var result struct {
		Message struct {
			ToolCallID string `json:"toolCallId"`
		} `json:"message"`
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(closers[0].Data, &result); err != nil {
		t.Fatal(err)
	}
	if result.Message.ToolCallID != "call-a" {
		t.Fatalf("repaired %q, want call-a", result.Message.ToolCallID)
	}
	if result.Error.Code != ToolNotStarted {
		t.Fatalf("code = %q, want %s (no tool/call was ever recorded)", result.Error.Code, ToolNotStarted)
	}
}

func eventTypes(events []Event) []string {
	out := make([]string, 0, len(events))
	for _, event := range events {
		out = append(out, event.Type)
	}
	return out
}
