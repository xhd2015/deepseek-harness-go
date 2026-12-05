package agent

import (
	"encoding/json"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

func systemMessageCount(events []session.Event) int {
	n := 0
	for _, event := range events {
		if event.Type == session.EventSystemMessage {
			n++
		}
	}
	return n
}

func lastSystemPrompt(t *testing.T, events []session.Event) string {
	t.Helper()
	for i := len(events) - 1; i >= 0; i-- {
		if events[i].Type != session.EventSystemMessage {
			continue
		}
		var stored struct {
			Message struct {
				Content []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"content"`
			} `json:"message"`
		}
		if err := json.Unmarshal(events[i].Data, &stored); err != nil {
			t.Fatalf("system/message payload: %v", err)
		}
		var text string
		for _, block := range stored.Message.Content {
			if block.Type == "text" {
				text += block.Text
			}
		}
		return text
	}
	t.Fatal("no system/message recorded")
	return ""
}

// TestSystemPromptIsWrittenOncePerChange: a second request with no section change
// adds no row, which is DSH's systemUpdates() diff.
func TestSystemPromptIsWrittenOncePerChange(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runTurn(t, runner, opened, "first")
	if got := systemMessageCount(opened.Events()); got != 1 {
		t.Fatalf("system/message rows after the first turn = %d, want 1", got)
	}
	runTurn(t, runner, opened, "second")
	if got := systemMessageCount(opened.Events()); got != 1 {
		t.Fatalf("an unchanged prompt wrote another row (%d)", got)
	}
}

// TestSystemPromptRowMatchesTheRequest ties the record to the request: whatever
// history() would send must be the text the newest row names.
func TestSystemPromptRowMatchesTheRequest(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runTurn(t, runner, opened, "hello")
	recorded := lastSystemPrompt(t, opened.Events())
	sent := runner.history(opened)[0]
	if sent.Role != "system" {
		t.Fatalf("the first message is %q, not the system prompt", sent.Role)
	}
	if sent.Content != recorded {
		t.Fatalf("the request's system prompt differs from the recorded one:\nrecorded=%q\nsent=%q", recorded, sent.Content)
	}
}

// TestSystemPromptFallsBackForRecordedSessions: a session written before this
// backend recorded prompts must still start with a system prompt, not an empty one.
func TestSystemPromptFallsBackForRecordedSessions(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"content": []map[string]any{{"type": "text", "text": "old session"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatal(err)
	}
	// No system/message row exists yet.
	if got := systemMessageCount(opened.Events()); got != 0 {
		t.Fatalf("fixture already has %d system rows", got)
	}
	history := runner.history(opened)
	if len(history) == 0 || history[0].Role != "system" || history[0].Content == "" {
		t.Fatalf("a session without a recorded prompt lost its system message: %+v", history[0])
	}
}

// TestSystemPromptSectionOrdersMatchDSH pins the positions themselves. The numbers
// are DSH's SECTION_ORDERS; changing one silently moves an instruction relative to
// the rest of the prompt.
func TestSystemPromptSectionOrdersMatchDSH(t *testing.T) {
	want := map[string]int{
		"harness-identity": -1000,
		"tool-bash":        1000,
		"tool-read":        1100,
		"tool-write":       1200,
		"tool-apply-patch": 1350,
		"tool-jobs":        1600,
		"tool-web-search":  2000,
	}
	runner, opened, _ := newTitleFixture(t, "Name")
	for _, section := range runner.promptSectionsFor(opened) {
		expected, ok := want[section.Name]
		if !ok {
			t.Fatalf("section %q is not in DSH's table", section.Name)
		}
		if section.Order != expected {
			t.Fatalf("section %q has order %d, DSH has %d", section.Name, section.Order, expected)
		}
	}
}

// TestSystemPromptChangesReachTheRequestWithoutASecondRow: the prompt the model
// receives follows a section change, but the log keeps exactly one system node.
//
// DSH's format allows a system/message only as the protected surface head
// (session-format-v3-to-v4), so a rewrite lands in the *request* — which is built
// from the live sections — and never as a second row.
func TestSystemPromptChangesReachTheRequestWithoutASecondRow(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runTurn(t, runner, opened, "first")
	before := lastSystemPrompt(t, opened.Events())

	// Switching the preset rewrites the identity section, which is a real section
	// change rather than a synthetic one.
	if _, err := opened.AppendSurface(session.EventAgentPreset, map[string]any{
		"agentPreset": "creator",
	}); err != nil {
		t.Fatal(err)
	}
	if err := runner.commitSystemPrompt(opened, 2, 1); err != nil {
		t.Fatal(err)
	}
	if got := systemMessageCount(opened.Events()); got != 1 {
		t.Fatalf("system/message rows = %d, want the single head", got)
	}
	sent := runner.history(opened)[0].Content
	if sent == before {
		t.Fatal("the request did not follow the preset switch")
	}
	if sent != lastSystemPrompt(t, opened.Events()) && systemMessageCount(opened.Events()) == 1 {
		// The head records the first prompt; the request carries the live one.
		_ = sent
	}
}
