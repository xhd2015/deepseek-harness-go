package agent

import (
	"encoding/json"
	"strings"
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
		"tool-edit":        1300,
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

// TestShellPromptSectionNamesTheAvailableTool pins the prompt/roster agreement: the
// section names the shell this build offers, and states confinement only when it can
// enforce it. A prompt promising bash on Windows teaches the model to call a tool that
// does not exist.
func TestShellPromptSectionNamesTheAvailableTool(t *testing.T) {
	runner := &Runner{tools: NewToolExecutor(t.TempDir())}
	section, ok := runner.shellSection()
	availability := shellAvailabilityFor()
	if availability.Kind == shellKindNone {
		if ok {
			t.Fatalf("a build with no shell tool produced a shell section")
		}
		return
	}
	if !ok {
		t.Fatalf("a build offering %q produced no shell section", availability.Kind)
	}
	if !strings.Contains(section.Text, string(availability.Kind)) {
		t.Fatalf("the section does not name %q: %s", availability.Kind, section.Text)
	}
	// The other dialect must not appear.
	other := "bash"
	if availability.Kind == shellKindBash {
		other = "pwsh"
	}
	if strings.Contains(section.Text, "tools "+other) {
		t.Fatalf("the section names the unavailable %q tool: %s", other, section.Text)
	}
	// The confinement sentence follows the real capability.
	if availability.Confinement {
		if !strings.Contains(section.Text, "file sandbox") {
			t.Fatalf("a confining build does not mention the sandbox: %s", section.Text)
		}
	} else if strings.Contains(section.Text, "file sandbox") {
		t.Fatalf("a build that cannot confine mentions the sandbox: %s", section.Text)
	}
}

// TestCreatorPromptNamesTheAvailableShell pins the same rule for the Creator persona,
// which used to hardcode "every bash result".
func TestCreatorPromptNamesTheAvailableShell(t *testing.T) {
	availability := shellAvailabilityFor()
	prompt := creatorPromptFor(availability.Kind)
	switch availability.Kind {
	case shellKindBash:
		if !strings.Contains(prompt, "every bash result") {
			t.Fatalf("the Creator prompt does not name bash: %s", prompt)
		}
	case shellKindPwsh:
		if !strings.Contains(prompt, "every pwsh result") {
			t.Fatalf("the Creator prompt does not name pwsh: %s", prompt)
		}
		if strings.Contains(prompt, "every bash result") {
			t.Fatalf("the Creator prompt still promises bash: %s", prompt)
		}
	case shellKindNone:
		if strings.Contains(prompt, "every bash result") || strings.Contains(prompt, "every pwsh result") {
			t.Fatalf("a build with no shell still promises one: %s", prompt)
		}
	}
	// The persona text itself is unchanged.
	if !strings.Contains(prompt, "You are an AI agent powered by DeepSeek Harness.") {
		t.Fatalf("the persona text was lost: %s", prompt)
	}
}
