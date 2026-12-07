package agent

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestReadSkillFoldsBlockScalarDescription: a skill written the way the shipped
// ones are (`description: >-` plus an indented paragraph) must publish the
// sentence, not the YAML indicator.
func TestReadSkillFoldsBlockScalarDescription(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "SKILL.md")
	content := "---\nname: brainstorm\ndescription: >-\n  Brainstorming specialist. Use before implementing\n  any feature, fix or cli design.\n---\n\n# Body\n"
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write skill: %v", err)
	}
	skill, err := readSkill(path)
	if err != nil {
		t.Fatalf("readSkill: %v", err)
	}
	if want := "Brainstorming specialist. Use before implementing any feature, fix or cli design."; skill.Description != want {
		t.Fatalf("description = %q, want %q", skill.Description, want)
	}
	if skill.Name != "brainstorm" {
		t.Fatalf("name = %q", skill.Name)
	}
	if !strings.Contains(skill.Content, "# Body") {
		t.Fatalf("body = %q", skill.Content)
	}
}

// TestSkillCatalogTextMatchesDSH pins the first-publish wording.
func TestSkillCatalogTextMatchesDSH(t *testing.T) {
	got := renderSkillCatalog([]skillCatalogEntry{
		{Name: "brainstorm", Description: "plan first"},
		{Name: "review", Description: "review code"},
	}, false, false)
	want := strings.Join([]string{
		"<system-reminder>",
		"A skill is a reusable set of task-specific instructions. The following skills are available in this session:",
		"",
		"<available_skills>",
		"- `brainstorm`: plan first",
		"- `review`: review code",
		"</available_skills>",
		"",
		"If the user names a skill, or the task clearly matches a skill's description, call the `skill` tool with the exact skill name before taking task actions. Load all applicable skills, then follow their full instructions. This catalog contains summaries only; do not infer or follow a skill's instructions until it has been loaded.",
		"A user may also invoke a skill directly; its <skill_content> block then appears in this conversation. Follow it, and do not call the `skill` tool again for that skill.",
		"</system-reminder>",
	}, "\n")
	if got != want {
		t.Fatalf("catalog text =\n%s\nwant\n%s", got, want)
	}
}

// TestSkillCatalogUpdateTextMatchesDSH pins the replacement wording.
func TestSkillCatalogUpdateTextMatchesDSH(t *testing.T) {
	got := renderSkillCatalog([]skillCatalogEntry{{Name: "review", Description: "review code"}}, false, true)
	if !strings.Contains(got, "The available skill catalog changed. This complete catalog replaces every earlier available-skills list in this session:") {
		t.Fatalf("update intro missing:\n%s", got)
	}
	if !strings.Contains(got, "Use only names in this replacement catalog.") {
		t.Fatalf("update guidance missing:\n%s", got)
	}
	if !strings.Contains(got, "- `review`: review code") {
		t.Fatalf("entry missing:\n%s", got)
	}
}

// TestSkillCatalogPublishedOnceThenOnChange: an unchanged catalog writes nothing,
// a changed one appends a replacement instead of editing the earlier row.
func TestSkillCatalogPublishedOnceThenOnChange(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.Skills = []SkillDefinition{{SkillSummary: SkillSummary{Name: "brainstorm", Description: "plan first"}}}
	producer := skillCatalogInjector{runner: runner}

	first, ok, err := produceOnly(t, producer, injectInput{sess: opened})
	if err != nil || !ok {
		t.Fatalf("first catalog: ok=%v err=%v", ok, err)
	}
	appendInjectedOrFail(t, opened, first)
	if _, ok, _ := produceOnly(t, producer, injectInput{sess: opened}); ok {
		t.Fatal("an unchanged catalog was produced twice")
	}

	runner.cfg.Skills = append(runner.cfg.Skills, SkillDefinition{SkillSummary: SkillSummary{Name: "review", Description: "review code"}})
	second, ok, err := produceOnly(t, producer, injectInput{sess: opened})
	if err != nil || !ok {
		t.Fatalf("changed catalog: ok=%v err=%v", ok, err)
	}
	if second.source["update"] != true {
		t.Fatalf("a replacement catalog is not marked as one: %+v", second.source)
	}
	appendInjectedOrFail(t, opened, second)

	// The earlier row is still in the log: a replacement is an append.
	if got := len(catalogRows(t, opened)); got != 2 {
		t.Fatalf("catalog rows = %d, want 2", got)
	}
}

// TestSkillCatalogRepublishedAfterShadowing: compaction removes the catalog from
// the model's history, so the same entries must be published again.
func TestSkillCatalogRepublishedAfterShadowing(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.Skills = []SkillDefinition{{SkillSummary: SkillSummary{Name: "brainstorm", Description: "plan first"}}}
	producer := skillCatalogInjector{runner: runner}
	first, ok, _ := produceOnly(t, producer, injectInput{sess: opened})
	if !ok {
		t.Fatal("no first catalog")
	}
	event := appendInjectedOrFail(t, opened, first)
	if err := opened.CompactPrune(session.SeqRange{Start: event.Seq, End: event.Seq}, []int64{event.Seq}, 10, "pruned"); err != nil {
		t.Fatalf("CompactPrune: %v", err)
	}
	again, ok, err := produceOnly(t, producer, injectInput{sess: opened})
	if err != nil || !ok {
		t.Fatalf("shadowed catalog: ok=%v err=%v", ok, err)
	}
	if again.source["update"] != true {
		t.Fatalf("a republished catalog is not marked as a replacement: %+v", again.source)
	}
	// The entries are unchanged; only the wording says the earlier list is
	// replaced, because the model may still be holding names from it.
	if !strings.Contains(again.text, "The available skill catalog changed.") {
		t.Fatalf("the republished catalog did not use the replacement wording:\n%s", again.text)
	}
	if !strings.Contains(again.text, "- `brainstorm`: plan first") {
		t.Fatalf("the republished catalog lost its entries:\n%s", again.text)
	}
}

// TestSkillCatalogEmptyFirstIsSilent: no skills and no earlier list means there is
// nothing to say.
func TestSkillCatalogEmptyFirstIsSilent(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	if _, ok, _ := produceOnly(t, skillCatalogInjector{runner: runner}, injectInput{sess: opened}); ok {
		t.Fatal("an empty first catalog was published")
	}
}

// TestSkillCatalogEmptyAfterPublicationSaysSo: once a list was published, an empty
// one must say that earlier names no longer work.
func TestSkillCatalogEmptyAfterPublicationSaysSo(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.Skills = []SkillDefinition{{SkillSummary: SkillSummary{Name: "brainstorm", Description: "plan first"}}}
	producer := skillCatalogInjector{runner: runner}
	first, ok, _ := produceOnly(t, producer, injectInput{sess: opened})
	if !ok {
		t.Fatal("no first catalog")
	}
	appendInjectedOrFail(t, opened, first)
	runner.cfg.Skills = nil
	empty, ok, _ := produceOnly(t, producer, injectInput{sess: opened})
	if !ok {
		t.Fatal("an emptied catalog published nothing")
	}
	if !strings.Contains(empty.text, "No skills are currently available through the `skill` tool. Do not use names from earlier skill catalogs.") {
		t.Fatalf("emptied catalog text:\n%s", empty.text)
	}
}

// TestSkillCatalogDescriptionBoundsAndEscapes: a long description is truncated
// with an ellipsis, and the rendered line cannot open a tag the reader would act
// on.
func TestSkillCatalogDescriptionBoundsAndEscapes(t *testing.T) {
	long := strings.Repeat("a", catalogDescriptionMaxLength+50)
	entries := skillCatalogEntriesFor([]SkillDefinition{{SkillSummary: SkillSummary{Name: "long", Description: long}}})
	if got := len([]rune(entries[0].Description)); got != catalogDescriptionMaxLength {
		t.Fatalf("bounded description length = %d, want %d", got, catalogDescriptionMaxLength)
	}
	if !strings.HasSuffix(entries[0].Description, "...") {
		t.Fatalf("bounded description = %q", entries[0].Description)
	}
	text := renderSkillCatalog([]skillCatalogEntry{{Name: "tricky", Description: "a <b> & c"}}, false, false)
	if !strings.Contains(text, "- `tricky`: a &lt;b&gt; &amp; c") {
		t.Fatalf("entry was not escaped:\n%s", text)
	}
}

// TestSkillCatalogSourceShape pins the durable fields a reader keys on.
func TestSkillCatalogSourceShape(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.Skills = []SkillDefinition{{SkillSummary: SkillSummary{Name: "brainstorm", Description: "plan first"}}}
	message, ok, _ := produceOnly(t, skillCatalogInjector{runner: runner}, injectInput{sess: opened})
	if !ok {
		t.Fatal("no catalog")
	}
	if message.source["kind"] != "skill-catalog" || message.source["form"] != "catalog" {
		t.Fatalf("source = %+v", message.source)
	}
	entries, ok := message.source["entries"].([]skillCatalogEntry)
	if !ok || len(entries) != 1 || entries[0].Name != "brainstorm" {
		t.Fatalf("entries = %+v", message.source["entries"])
	}
	if _, marked := message.source["update"]; marked {
		t.Fatalf("a first catalog must not be marked as a replacement: %+v", message.source)
	}
}

func appendInjectedOrFail(t *testing.T, opened *session.Session, message injected) session.Event {
	t.Helper()
	event, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"role":    "user",
		"id":      session.NewID(),
		"content": []any{map[string]any{"type": "text", "text": message.text}},
		"source":  message.source,
	})
	if err != nil {
		t.Fatalf("append: %v", err)
	}
	return event
}

func catalogRows(t *testing.T, opened *session.Session) []session.Event {
	t.Helper()
	var rows []session.Event
	for _, event := range opened.Events() {
		if event.Type == session.EventUserMessage && sourceKindOf(event) == skillCatalogEventType {
			rows = append(rows, event)
		}
	}
	return rows
}
