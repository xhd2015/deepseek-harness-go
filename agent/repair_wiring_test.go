package agent

import (
	"encoding/json"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestCrashedSessionTailIsClosedBeforeTheNextTurn: a log that died mid-step is
// repaired when the session is resumed, so the next request carries no dangling call.
func TestCrashedSessionTailIsClosedBeforeTheNextTurn(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	// Simulate the crash: an open turn and step with one started call and no result.
	if _, err := opened.Append(session.EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(session.EventStepStart, map[string]any{"turn": 1, "step": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{"content": []any{
			map[string]any{"type": "tool-call", "id": "call-x", "name": "bash", "arguments": "{}"},
		}},
	}); err != nil {
		t.Fatal(err)
	}
	call, err := opened.Append(session.EventToolCall, map[string]any{
		"turn": 1, "step": 1, "callId": "call-x", "name": "bash", "arguments": "{}",
	})
	if err != nil {
		t.Fatal(err)
	}
	_ = call

	// Resuming runs a new turn; the repair must land before it.
	runTurn(t, runner, opened, "continue where you left off")

	var repaired struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
		Message struct {
			ToolCallID string `json:"toolCallId"`
			Content    []struct {
				Text string `json:"text"`
			} `json:"content"`
		} `json:"message"`
	}
	found := false
	turnsEnded := 0
	for _, event := range opened.Events() {
		if event.Type == session.EventTurnEnd {
			turnsEnded++
		}
		if event.Type != session.EventToolResult {
			continue
		}
		var stored struct {
			Message struct {
				ToolCallID string `json:"toolCallId"`
			} `json:"message"`
			Error struct {
				Code string `json:"code"`
			} `json:"error"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		if stored.Message.ToolCallID == "call-x" && stored.Error.Code == session.ToolOutcomeUnknown {
			_ = json.Unmarshal(event.Data, &repaired)
			found = true
		}
	}
	if !found {
		t.Fatalf("the interrupted call was not repaired; events=%v", typesOf(opened.Events()))
	}
	if len(repaired.Message.Content) == 0 || repaired.Message.Content[0].Text == "" {
		t.Fatal("the repaired result carries no wording")
	}
	// The crashed turn is closed, and the new turn is the one that runs.
	if turnsEnded != 2 {
		t.Fatalf("turn/end rows = %d, want 2 (crashed turn closed, new turn finished): %v", turnsEnded, typesOf(opened.Events()))
	}
}
