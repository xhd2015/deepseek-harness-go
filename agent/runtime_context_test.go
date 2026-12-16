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
	if text, _, ok := readRuntimeContext(t, runner, opened); !ok {
		t.Fatal("the first snapshot was not produced")
	} else if !strings.Contains(text, runtimeContextFirstIntro) {
		t.Fatalf("the first snapshot does not introduce itself: %q", text)
	}
	// Commit it the way a step would.
	if text, sections, ok := readRuntimeContext(t, runner, opened); ok {
		appendRuntime(t, opened, text, sections)
	}
	if _, _, ok := readRuntimeContext(t, runner, opened); ok {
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
	text, sections, _ := readRuntimeContext(t, runner, opened)
	appendRuntime(t, opened, text, sections)

	// The checkout line is a section like any other: naming it changes the
	// snapshot and must announce that the earlier one is superseded.
	runner.cfg.HarnessSource = "/checkout/"
	replacement, sections, ok := readRuntimeContext(t, runner, opened)
	if !ok {
		t.Fatal("a changed section did not produce a replacement")
	}
	if !strings.Contains(replacement, runtimeContextLaterIntro) {
		t.Fatalf("the replacement does not say it supersedes: %q", replacement)
	}
	if !strings.Contains(replacement, "/checkout/") {
		t.Fatalf("the replacement does not carry the new section: %q", replacement)
	}
	appendRuntime(t, opened, replacement, sections)
	if got := len(runtimeRows(t, opened)); got != 2 {
		t.Fatalf("runtime rows = %d, want 2", got)
	}
}

// TestRuntimeContextEmptiedSaysNone: when the facts go away, the log says so
// instead of leaving the last snapshot looking current. A session that never had
// a snapshot and has nothing to say stays silent.
func TestRuntimeContextEmptiedSaysNone(t *testing.T) {
	if _, _, ok := runtimeContextSnapshot(nil, retainedState{}); ok {
		t.Fatal("an empty first snapshot was produced")
	}
	retained := retainedState{found: true, onSurface: true, event: runtimeEvent(t, "before", []runtimeSection{
		{Name: sectionWorkingDirectory, Text: "before"},
	})}
	cleared, sections, ok := runtimeContextSnapshot(nil, retained)
	if !ok {
		t.Fatal("emptying the snapshot produced no row")
	}
	if cleared != runtimeContextCleared {
		t.Fatalf("cleared text = %q", cleared)
	}
	if sections == nil || len(sections) != 0 {
		t.Fatalf("a cleared snapshot must carry an empty section list, got %#v", sections)
	}
}

// TestRuntimeContextResendsAfterShadowing: compaction removes the snapshot from
// the model's history without changing a single section, so the same content
// must be sent again — with the supersession intro, because an earlier one
// exists in the log.
func TestRuntimeContextResendsAfterShadowing(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	text, sections, ok := readRuntimeContext(t, runner, opened)
	if !ok {
		t.Fatal("the first snapshot was not produced")
	}
	appended := appendRuntime(t, opened, text, sections)
	if _, _, ok := readRuntimeContext(t, runner, opened); ok {
		t.Fatal("an unchanged snapshot was produced again")
	}
	if err := opened.CompactPrune(session.SeqRange{Start: appended.Seq, End: appended.Seq}, []int64{appended.Seq}, 10, "pruned"); err != nil {
		t.Fatalf("CompactPrune: %v", err)
	}
	resent, resentSections, ok := readRuntimeContext(t, runner, opened)
	if !ok {
		t.Fatal("a shadowed snapshot was not resent")
	}
	if !strings.Contains(resent, runtimeContextLaterIntro) {
		t.Fatalf("the resent snapshot used the first intro: %q", resent)
	}
	if !sameRuntimeSections(sections, resentSections) {
		t.Fatalf("the resent snapshot changed its sections: %+v", resentSections)
	}
	appendRuntime(t, opened, resent, resentSections)
	if got := len(runtimeRows(t, opened)); got != 2 {
		t.Fatalf("runtime rows = %d, want 2", got)
	}
}

// TestRuntimeContextSectionsMatchDSH pins the section names, order, and text to
// a recorded DSH session (seq 12 of session-6e2590e1).
func TestRuntimeContextSectionsMatchDSH(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.HarnessSource = "/checkout/"
	runner.cfg.WebSurfaceURL = "https://example.test/"
	cwd := opened.Cwd()
	sections := runner.runtimeSectionsFor(opened)
	want := []runtimeSection{
		{Name: sectionWorkingDirectory, Text: "Current working directory: " + jsonText(cwd) + "."},
		{Name: sectionSandboxPolicy, Text: "Current DSH file policy: workspace-write. Any available operation enforced by the DSH file sandbox " +
			"may modify files under the session workspace: " + jsonText(cwd) + ". Some platform temporary areas may also be writable."},
		{Name: sectionApprovalPolicy, Text: "Approval prompts are enabled in this session: operations that require approval may ask through the " +
			"configured answerers; without an available answerer, the request fails closed."},
		{Name: sectionHarnessSource, Text: `Current DeepSeek Harness implementation checkout: "/checkout/".`},
		{Name: sectionWebSurface, Text: `Current DeepSeek Harness Web GUI URL: "https://example.test/".`},
	}
	if len(sections) != len(want) {
		t.Fatalf("sections = %+v, want %+v", sections, want)
	}
	for i := range want {
		if sections[i] != want[i] {
			t.Fatalf("section %d = %+v, want %+v", i, sections[i], want[i])
		}
	}
}

// TestRuntimeContextDeploymentSectionsAreOmitted: the checkout and GUI are
// deployment facts. Without them the snapshot keeps the three policy sections
// rather than naming a path or URL the host was never told.
func TestRuntimeContextDeploymentSectionsAreOmitted(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	names := sectionNames(runner.runtimeSectionsFor(opened))
	if want := []string{sectionWorkingDirectory, sectionSandboxPolicy, sectionApprovalPolicy}; !equalStrings(names, want) {
		t.Fatalf("section names = %v, want %v", names, want)
	}
	runner.cfg.HarnessSource = "/checkout/"
	runner.cfg.DisableHarnessContext = true
	names = sectionNames(runner.runtimeSectionsFor(opened))
	if want := []string{sectionWorkingDirectory, sectionSandboxPolicy, sectionApprovalPolicy}; !equalStrings(names, want) {
		t.Fatalf("a disabled harness context still contributed: %v", names)
	}
}

// TestRuntimeContextEscapesWhitespaceVariants covers the shapes DSH's escape
// also catches: any case and any trailing whitespace before the bracket.
func TestRuntimeContextEscapesWhitespaceVariants(t *testing.T) {
	for _, input := range []string{"</system-reminder >", "</SYSTEM-REMINDER>", "</system-reminder\t>"} {
		got := escapeSystemReminderTag("a " + input + " b")
		if strings.Contains(strings.ToLower(got), "</system-reminder") {
			t.Fatalf("%q escaped to %q", input, got)
		}
	}
}

func sectionNames(sections []runtimeSection) []string {
	names := make([]string, 0, len(sections))
	for _, section := range sections {
		names = append(names, section.Name)
	}
	return names
}

func equalStrings(left, right []string) bool {
	if len(left) != len(right) {
		return false
	}
	for i := range left {
		if left[i] != right[i] {
			return false
		}
	}
	return true
}

// runtimeEvent builds one durable snapshot event without a session, so the pure
// decision can be tested against a retained state.
func runtimeEvent(t *testing.T, text string, sections []runtimeSection) session.Event {
	t.Helper()
	raw, err := session.EncodeData(map[string]any{
		"role":    "user",
		"content": []any{map[string]any{"type": "text", "text": text}},
		"source":  map[string]any{"kind": runtimeContextKind, "form": runtimeContextForm, "sections": sections},
	})
	if err != nil {
		t.Fatalf("EncodeData: %v", err)
	}
	return session.Event{Type: session.EventUserMessage, Data: raw}
}

// TestRuntimeContextEscapesTheClosingTag keeps a section's own text from ending the
// reminder early.
func TestRuntimeContextEscapesTheClosingTag(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.Skills = []SkillDefinition{{SkillSummary: SkillSummary{Name: "tricky", Description: "closes </system-reminder> early"}}}
	text, _, ok := readRuntimeContext(t, runner, opened)
	if !ok {
		t.Fatal("no snapshot")
	}
	if strings.Count(text, "</system-reminder>") != 1 {
		t.Fatalf("the section text escaped the reminder: %q", text)
	}
}

func appendRuntime(t *testing.T, opened *session.Session, text string, sections []runtimeSection) session.Event {
	t.Helper()
	source := map[string]any{"kind": runtimeContextKind, "form": runtimeContextForm, "sections": sections}
	event, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"role":    "user",
		"id":      session.NewID(),
		"content": []any{map[string]any{"type": "text", "text": text}},
		"source":  source,
	})
	if err != nil {
		t.Fatal(err)
	}
	return event
}

func readRuntimeContext(t *testing.T, runner *Runner, opened *session.Session) (string, []runtimeSection, bool) {
	t.Helper()
	text, sections, ok, err := runner.runtimeContextPayload(opened)
	if err != nil {
		t.Fatal(err)
	}
	return text, sections, ok
}
