package agent

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

func runtimeRows(t *testing.T, opened *session.Session) []struct {
	Text     string
	Sections []runtimeSection
} {
	t.Helper()
	var rows []struct {
		Text     string
		Sections []runtimeSection
	}
	for _, event := range opened.Events() {
		if event.Type != session.EventUserMessage {
			continue
		}
		var stored struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
			Source struct {
				Kind     string           `json:"kind"`
				Form     string           `json:"form"`
				Sections []runtimeSection `json:"sections"`
			} `json:"source"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		if stored.Source.Kind != runtimeContextKind {
			continue
		}
		var text string
		for _, block := range stored.Content {
			text += block.Text
		}
		rows = append(rows, struct {
			Text     string
			Sections []runtimeSection
		}{Text: text, Sections: stored.Source.Sections})
	}
	return rows
}

// TestRuntimeContextIsASnapshot: the first snapshot introduces itself and carries
// its sections; the second, unchanged, writes nothing.
func TestRuntimeContextIsASnapshot(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.Skills = []SkillDefinition{{SkillSummary: SkillSummary{Name: "brainstorm", Description: "plan first"}}, {SkillSummary: SkillSummary{Name: "review", Description: "review code"}}}
	if text, _, ok := runner.runtimeContextPayload(opened); !ok {
		t.Fatal("the first snapshot was not produced")
	} else if !strings.Contains(text, runtimeContextFirstIntro) {
		t.Fatalf("the first snapshot does not introduce itself: %q", text)
	}
	// Commit it the way a step would.
	if text, sections, ok := runner.runtimeContextPayload(opened); ok {
		appendRuntime(t, opened, text, sections)
	}
	if _, _, ok := runner.runtimeContextPayload(opened); ok {
		t.Fatal("an unchanged snapshot was produced again")
	}
	if got := len(runtimeRows(t, opened)); got != 1 {
		t.Fatalf("runtime rows = %d, want 1", got)
	}
}

// TestRuntimeContextReplacementSaysItReplaces: a changed snapshot must announce
// supersession, so the model does not treat both as current.
func TestRuntimeContextReplacementSaysItReplaces(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.Skills = []SkillDefinition{{SkillSummary: SkillSummary{Name: "brainstorm", Description: "plan first"}}}
	text, sections, _ := runner.runtimeContextPayload(opened)
	appendRuntime(t, opened, text, sections)

	runner.cfg.Skills = []SkillDefinition{{SkillSummary: SkillSummary{Name: "brainstorm", Description: "plan first"}}, {SkillSummary: SkillSummary{Name: "review", Description: "review code"}}}
	replacement, sections, ok := runner.runtimeContextPayload(opened)
	if !ok {
		t.Fatal("a changed section did not produce a replacement")
	}
	if !strings.Contains(replacement, runtimeContextLaterIntro) {
		t.Fatalf("the replacement does not say it supersedes: %q", replacement)
	}
	if !strings.Contains(replacement, "review") {
		t.Fatalf("the replacement does not carry the new section: %q", replacement)
	}
	appendRuntime(t, opened, replacement, sections)
	if got := len(runtimeRows(t, opened)); got != 2 {
		t.Fatalf("runtime rows = %d, want 2", got)
	}
}

// TestRuntimeContextEmptiedSaysNone: when the facts go away, the log says so
// instead of leaving the last snapshot looking current.
func TestRuntimeContextEmptiedSaysNone(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.Skills = []SkillDefinition{{SkillSummary: SkillSummary{Name: "brainstorm", Description: "plan first"}}}
	text, sections, _ := runner.runtimeContextPayload(opened)
	appendRuntime(t, opened, text, sections)

	runner.cfg.Skills = nil
	cleared, sections, ok := runner.runtimeContextPayload(opened)
	if !ok {
		t.Fatal("emptying the snapshot produced no row")
	}
	if cleared != runtimeContextCleared {
		t.Fatalf("cleared text = %q", cleared)
	}
	if sections != nil {
		t.Fatalf("a cleared snapshot must carry no sections, got %+v", sections)
	}
}

// TestRuntimeContextEscapesTheClosingTag keeps a section's own text from ending the
// reminder early.
func TestRuntimeContextEscapesTheClosingTag(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.Skills = []SkillDefinition{{SkillSummary: SkillSummary{Name: "tricky", Description: "closes </system-reminder> early"}}}
	text, _, ok := runner.runtimeContextPayload(opened)
	if !ok {
		t.Fatal("no snapshot")
	}
	if strings.Count(text, "</system-reminder>") != 1 {
		t.Fatalf("the section text escaped the reminder: %q", text)
	}
}

func appendRuntime(t *testing.T, opened *session.Session, text string, sections []runtimeSection) {
	t.Helper()
	source := map[string]any{"kind": runtimeContextKind, "form": runtimeContextForm}
	if sections != nil {
		source["sections"] = sections
	}
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"role":    "user",
		"id":      session.NewID(),
		"content": []any{map[string]any{"type": "text", "text": text}},
		"source":  source,
	}); err != nil {
		t.Fatal(err)
	}
}
