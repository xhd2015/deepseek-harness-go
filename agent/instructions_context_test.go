package agent

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// newInstructionFixture builds a runner whose session works in `dir`.
func newInstructionFixture(t *testing.T, dir string) (*Runner, *session.Session) {
	t.Helper()
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(dir, "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	t.Cleanup(func() { _ = opened.Close() })
	runner := New(Config{
		Provider: "fake-provider",
		Model:    "fake-model",
		DSHHome:  filepath.Join(dir, "harness-home"),
	})
	t.Cleanup(runner.Close)
	return runner, opened
}

// writeInstructionFile writes one instruction file into a project directory.
func writeInstructionFile(t *testing.T, dir, name, content string) {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// TestInstructionBaselineMatchesDSH pins the baseline text and the durable source
// a recorded DSH session carries.
func TestInstructionBaselineMatchesDSH(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, ".git"), 0o755); err != nil {
		t.Fatalf("mkdir .git: %v", err)
	}
	writeInstructionFile(t, dir, "AGENTS.md", "# Rules\n\nBe brief.\n")
	runner, opened := newInstructionFixture(t, dir)

	message, ok, err := produceOnly(t, instructionsInjector{runner: runner}, injectInput{sess: opened})
	if err != nil || !ok {
		t.Fatalf("baseline: ok=%v err=%v", ok, err)
	}
	want := "<system-reminder>\n" + instructionsIntro + "\n\nInstructions from: AGENTS.md\n\n# Rules\n\nBe brief.\n</system-reminder>"
	if message.text != want {
		t.Fatalf("text =\n%s\nwant\n%s", message.text, want)
	}
	if message.source["kind"] != instructionsKind || message.source["form"] != instructionsForm {
		t.Fatalf("source = %+v", message.source)
	}
	if message.source["baseline"] != true {
		t.Fatalf("baseline flag = %v", message.source["baseline"])
	}
	identity, _ := message.source["baselineIdentity"].(string)
	for _, fragment := range []string{`"projectRoot":""`, `"maxBytes":65536`, `"instructionFileCandidates":["AGENTS.md","CLAUDE.md"]`} {
		if !strings.Contains(identity, fragment) {
			t.Fatalf("baselineIdentity = %q, missing %q", identity, fragment)
		}
	}
	changes, _ := message.source["changes"].([]instructionChange)
	if len(changes) != 1 {
		t.Fatalf("changes = %+v", changes)
	}
	if changes[0].Action != "set" || changes[0].Path != "AGENTS.md" || changes[0].Scope != ".\x00AGENTS.md" || changes[0].Digest == "" {
		t.Fatalf("change = %+v", changes[0])
	}
}

// TestInstructionDeltaUsesTheFourTexts: a newly discovered file, a changed file,
// and a removed file each render their own wording.
func TestInstructionDeltaUsesTheFourTexts(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, ".git"), 0o755); err != nil {
		t.Fatalf("mkdir .git: %v", err)
	}
	writeInstructionFile(t, dir, "AGENTS.md", "# Root\n")
	// The session works inside the nested directory, so a file written there
	// later is one the chain newly covers.
	nested := filepath.Join(dir, "packages", "app")
	if err := os.MkdirAll(nested, 0o755); err != nil {
		t.Fatalf("mkdir nested: %v", err)
	}
	runner, opened := newInstructionFixture(t, nested)
	producer := instructionsInjector{runner: runner}
	baseline, ok, _ := produceOnly(t, producer, injectInput{sess: opened})
	if !ok {
		t.Fatal("no baseline")
	}
	appendInjectedOrFail(t, opened, baseline)

	// set: a file in the working directory the chain now covers.
	writeInstructionFile(t, dir, "packages/app/AGENTS.md", "# App\n")
	set, ok, err := produceOnly(t, producer, injectInput{sess: opened})
	if err != nil || !ok {
		t.Fatalf("set: ok=%v err=%v", ok, err)
	}
	if !strings.Contains(set.text, "Additional instructions from: packages/app/AGENTS.md") {
		t.Fatalf("set text = %q", set.text)
	}
	if !strings.Contains(set.text, "These instructions apply to work under `packages/app`.") {
		t.Fatalf("set text = %q", set.text)
	}
	setChanges, _ := set.source["changes"].([]instructionChange)
	if len(setChanges) != 1 || setChanges[0].Action != "set" {
		t.Fatalf("set changes = %+v", setChanges)
	}
	appendInjectedOrFail(t, opened, set)

	// replace: the file the model already read changed.
	writeInstructionFile(t, dir, "packages/app/AGENTS.md", "# App v2\n")
	replace, ok, _ := produceOnly(t, producer, injectInput{sess: opened})
	if !ok {
		t.Fatal("replace produced nothing")
	}
	if !strings.Contains(replace.text, "Updated instructions from: packages/app/AGENTS.md") {
		t.Fatalf("replace text = %q", replace.text)
	}
	if !strings.Contains(replace.text, "This file changed after it was loaded.") {
		t.Fatalf("replace text = %q", replace.text)
	}
	replaceChanges, _ := replace.source["changes"].([]instructionChange)
	if len(replaceChanges) != 1 || replaceChanges[0].Action != "replace" {
		t.Fatalf("replace changes = %+v", replaceChanges)
	}
	appendInjectedOrFail(t, opened, replace)

	// remove: the file disappeared.
	if err := os.Remove(filepath.Join(dir, "packages/app/AGENTS.md")); err != nil {
		t.Fatalf("remove: %v", err)
	}
	remove, ok, _ := produceOnly(t, producer, injectInput{sess: opened})
	if !ok {
		t.Fatal("remove produced nothing")
	}
	if !strings.Contains(remove.text, "Instructions removed: packages/app/AGENTS.md") {
		t.Fatalf("remove text = %q", remove.text)
	}
	if !strings.Contains(remove.text, "The previously loaded instructions from this file no longer apply.") {
		t.Fatalf("remove text = %q", remove.text)
	}
}

// TestInstructionBaselineRepublishedAfterShadowing: once compaction removes the
// baseline, the chain must be published again in full.
func TestInstructionBaselineRepublishedAfterShadowing(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, ".git"), 0o755); err != nil {
		t.Fatalf("mkdir .git: %v", err)
	}
	writeInstructionFile(t, dir, "AGENTS.md", "# Root\n")
	runner, opened := newInstructionFixture(t, dir)
	producer := instructionsInjector{runner: runner}
	baseline, ok, _ := produceOnly(t, producer, injectInput{sess: opened})
	if !ok {
		t.Fatal("no baseline")
	}
	event := appendInjectedOrFail(t, opened, baseline)
	if _, ok, _ := produceOnly(t, producer, injectInput{sess: opened}); ok {
		t.Fatal("an unchanged chain produced a message")
	}
	if err := opened.CompactPrune(session.SeqRange{Start: event.Seq, End: event.Seq}, []int64{event.Seq}, 10, "pruned"); err != nil {
		t.Fatalf("CompactPrune: %v", err)
	}
	again, ok, _ := produceOnly(t, producer, injectInput{sess: opened})
	if !ok {
		t.Fatal("a shadowed baseline was not republished")
	}
	if again.source["baseline"] != true {
		t.Fatalf("republished message is not a baseline: %+v", again.source)
	}
	if !strings.Contains(again.text, "This complete workspace instruction baseline replaces all earlier workspace instruction baselines.") {
		t.Fatalf("republished text = %q", again.text)
	}
}

// TestInstructionChainOrdersBroadToSpecific: the user-global chain comes first,
// then the project chain from the repository root down.
func TestInstructionChainOrdersBroadToSpecific(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, ".git"), 0o755); err != nil {
		t.Fatalf("mkdir .git: %v", err)
	}
	writeInstructionFile(t, dir, "harness-home/AGENTS.md", "# Global\n")
	writeInstructionFile(t, dir, "AGENTS.md", "# Root\n")
	writeInstructionFile(t, dir, "packages/app/AGENTS.md", "# App\n")
	runner, opened := newInstructionFixture(t, dir)
	nested := filepath.Join(dir, "packages", "app")
	// The session's working directory decides how deep the project chain goes.
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	deep, err := store.Create(nested, "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	t.Cleanup(func() { _ = deep.Close() })
	_ = opened
	chain, _, err := runner.instructionChain(deep.Cwd(), nil)
	if err != nil {
		t.Fatalf("chain: %v", err)
	}
	var paths []string
	for _, file := range chain {
		paths = append(paths, file.displayPath)
	}
	want := []string{filepath.Join(dir, "harness-home", "AGENTS.md"), "AGENTS.md", "packages/app/AGENTS.md"}
	if !equalStrings(paths, want) {
		t.Fatalf("chain = %v, want %v", paths, want)
	}
}

// TestSkillInvocationInjectsTheBody: a `/name` gesture loads that skill without a
// tool call, and an unknown or path-like token does not.
func TestSkillInvocationInjectsTheBody(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.Skills = []SkillDefinition{{
		SkillSummary: SkillSummary{Name: "brainstorm", Description: "plan first"},
		Content:      "# Brainstorm\n\nAsk first.",
		ResourceBase: "/skills/brainstorm",
	}}
	stepStart, err := opened.Append(session.EventStepStart, map[string]any{"turn": 1, "step": 1})
	if err != nil {
		t.Fatalf("step start: %v", err)
	}
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"role": "user", "id": session.NewID(),
		"content": []any{map[string]any{"type": "text", "text": "/brainstorm make a plan for /usr/bin and 5/8"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatalf("append: %v", err)
	}
	message, ok, err := produceOnly(t, skillInvocationInjector{runner: runner}, injectInput{sess: opened, stepStartSeq: stepStart.Seq})
	if err != nil || !ok {
		t.Fatalf("invocation: ok=%v err=%v", ok, err)
	}
	if !strings.Contains(message.text, `<skill_content name="brainstorm">`) {
		t.Fatalf("text = %q", message.text)
	}
	if !strings.Contains(message.text, "Ask first.") {
		t.Fatalf("text = %q", message.text)
	}
	if message.source["kind"] != skillInvocationKind || message.source["name"] != "brainstorm" || message.source["form"] != "instructions" {
		t.Fatalf("source = %+v", message.source)
	}
}

// TestSkillInvocationIgnoresUnknownNames: a gesture that names nothing stays
// plain prose.
func TestSkillInvocationIgnoresUnknownNames(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	stepStart, _ := opened.Append(session.EventStepStart, map[string]any{"turn": 1, "step": 1})
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"role": "user", "id": session.NewID(),
		"content": []any{map[string]any{"type": "text", "text": "/not-a-skill and /usr/bin"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatalf("append: %v", err)
	}
	if _, ok, _ := produceOnly(t, skillInvocationInjector{runner: runner}, injectInput{sess: opened, stepStartSeq: stepStart.Seq}); ok {
		t.Fatal("an unknown skill was injected")
	}
}

// TestSkillInvocationEmitsOneMessagePerGesture: DSH's listener appends one
// sourced message per invoked name, each naming its own skill, so a prompt that
// invokes two skills produces two rows rather than one combined one.
func TestSkillInvocationEmitsOneMessagePerGesture(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runner.cfg.Skills = []SkillDefinition{
		{SkillSummary: SkillSummary{Name: "alpha", Description: "first"}, Content: "# Alpha", ResourceBase: "/skills/alpha"},
		{SkillSummary: SkillSummary{Name: "beta", Description: "second"}, Content: "# Beta", ResourceBase: "/skills/beta"},
	}
	stepStart, _ := opened.Append(session.EventStepStart, map[string]any{"turn": 1, "step": 1})
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"role": "user", "id": session.NewID(),
		"content": []any{map[string]any{"type": "text", "text": "use /alpha and /beta"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatalf("append: %v", err)
	}
	messages, err := (skillInvocationInjector{runner: runner}).produce(injectInput{sess: opened, stepStartSeq: stepStart.Seq})
	if err != nil {
		t.Fatalf("produce: %v", err)
	}
	if len(messages) != 2 {
		t.Fatalf("messages = %d, want 2", len(messages))
	}
	if messages[0].source["name"] != "alpha" || messages[1].source["name"] != "beta" {
		t.Fatalf("names = %v, %v", messages[0].source["name"], messages[1].source["name"])
	}
	if !strings.Contains(messages[0].text, `<skill_content name="alpha">`) || !strings.Contains(messages[1].text, `<skill_content name="beta">`) {
		t.Fatalf("bodies were mixed: %q / %q", messages[0].text, messages[1].text)
	}
}

// TestInstructionTouchReachesASubdirectory is the behaviour DSH has and this
// backend did not: a session working at the repository root learns a
// subdirectory's AGENTS.md by touching a file under it, because the working
// directory's own ancestors never name that directory.
func TestInstructionTouchReachesASubdirectory(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, ".git"), 0o755); err != nil {
		t.Fatalf("mkdir .git: %v", err)
	}
	writeInstructionFile(t, dir, "AGENTS.md", "# Root\n")
	writeInstructionFile(t, dir, "external/dep/AGENTS.md", "# Dep rules\n")
	runner, opened := newInstructionFixture(t, dir)
	producer := instructionsInjector{runner: runner}

	// The baseline carries the root file and nothing from the subdirectory.
	baseline, ok, err := produceOnly(t, producer, injectInput{sess: opened})
	if err != nil || !ok {
		t.Fatalf("baseline: ok=%v err=%v", ok, err)
	}
	if strings.Contains(baseline.text, "external/dep/AGENTS.md") {
		t.Fatalf("the baseline already reached a subdirectory the cwd never names:\n%s", baseline.text)
	}
	appendInjectedOrFail(t, opened, baseline)

	// A successful read under that subdirectory, then the next snapshot.
	runner.noteTouchedFile(opened, "read", `{"file_path":"external/dep/x.go"}`)
	touched, ok, err := produceOnly(t, producer, injectInput{sess: opened})
	if err != nil || !ok {
		t.Fatalf("touch: ok=%v err=%v", ok, err)
	}
	for _, want := range []string{
		"Additional instructions from: external/dep/AGENTS.md",
		"These instructions apply to work under `external/dep`.",
		"# Dep rules",
	} {
		if !strings.Contains(touched.text, want) {
			t.Fatalf("touch message is missing %q:\n%s", want, touched.text)
		}
	}
	appendInjectedOrFail(t, opened, touched)

	// The touch is consumed once: the next step adds nothing.
	if _, ok, _ := produceOnly(t, producer, injectInput{sess: opened}); ok {
		t.Fatal("a consumed touch produced another message")
	}

	// The directory stays watched: editing the file it revealed is a change.
	writeInstructionFile(t, dir, "external/dep/AGENTS.md", "# Dep rules v2\n")
	changed, ok, err := produceOnly(t, producer, injectInput{sess: opened})
	if err != nil || !ok {
		t.Fatalf("change: ok=%v err=%v", ok, err)
	}
	if !strings.Contains(changed.text, "external/dep/AGENTS.md") || !strings.Contains(changed.text, "# Dep rules v2") {
		t.Fatalf("change message =\n%s", changed.text)
	}
	appendInjectedOrFail(t, opened, changed)

	// A touch outside the working directory expands nothing.
	runner.noteTouchedFile(opened, "edit", `{"file_path":"../elsewhere/AGENTS.md"}`)
	if _, ok, _ := produceOnly(t, producer, injectInput{sess: opened}); ok {
		t.Fatal("a touch outside the cwd produced a message")
	}
	// A tool whose path does not mean "the model looked here" is ignored.
	runner.noteTouchedFile(opened, "apply_patch", `{"file_path":"external/dep/y.go"}`)
	if _, ok, _ := produceOnly(t, producer, injectInput{sess: opened}); ok {
		t.Fatal("apply_patch expanded the instruction chain")
	}
}

// TestInstructionDuplicatesRenderOnce: AGENTS.md and CLAUDE.md holding the same
// text are one message, and so are the two user-global roots when one copies the
// other. DSH dedupes per candidate group for the same reason.
func TestInstructionDuplicatesRenderOnce(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, ".git"), 0o755); err != nil {
		t.Fatalf("mkdir .git: %v", err)
	}
	writeInstructionFile(t, dir, "AGENTS.md", "# Same rules\n")
	writeInstructionFile(t, dir, "CLAUDE.md", "# Same rules\n")
	// The two user-global roots hold a copy of each other.
	runner, opened := newInstructionFixture(t, dir)
	writeInstructionFile(t, runner.cfg.DSHHome, "AGENTS.md", "# Global rules\n")
	agentsHome := filepath.Join(dir, "agents-home")
	t.Setenv("DSH_AGENTS_HOME", agentsHome)
	writeInstructionFile(t, agentsHome, "AGENTS.md", "# Global rules\n")

	message, ok, err := produceOnly(t, instructionsInjector{runner: runner}, injectInput{sess: opened})
	if err != nil || !ok {
		t.Fatalf("baseline: ok=%v err=%v", ok, err)
	}
	if count := strings.Count(message.text, "# Same rules"); count != 1 {
		t.Fatalf("the duplicated project file rendered %d times:\n%s", count, message.text)
	}
	if count := strings.Count(message.text, "# Global rules"); count != 1 {
		t.Fatalf("the duplicated user-global file rendered %d times:\n%s", count, message.text)
	}
}

// TestInstructionBudgetSaysItCut: a chain over the byte budget says so, and the
// truncation lands on a rune boundary instead of splitting a character.
func TestInstructionBudgetSaysItCut(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, ".git"), 0o755); err != nil {
		t.Fatalf("mkdir .git: %v", err)
	}
	// One file over the whole budget, written in multi-byte runes so a byte slice
	// would land mid-character.
	body := strings.Repeat("规", instructionMaxBytes)
	writeInstructionFile(t, dir, "AGENTS.md", body)
	runner, opened := newInstructionFixture(t, dir)

	message, ok, err := produceOnly(t, instructionsInjector{runner: runner}, injectInput{sess: opened})
	if err != nil || !ok {
		t.Fatalf("baseline: ok=%v err=%v", ok, err)
	}
	if !strings.HasPrefix(message.text, "<system-reminder>\n"+instructionsCompactIntro) {
		t.Fatalf("the budget cut was not announced:\n%.120s", message.text)
	}
	if !utf8.ValidString(message.text) {
		t.Fatal("truncation split a character")
	}
	if len(message.text) > instructionMaxBytes+len(instructionsCompactIntro)+64 {
		t.Fatalf("the message is %d bytes, well over the %d budget", len(message.text), instructionMaxBytes)
	}
}

// TestInstructionCacheSkipsUnchangedReads: the second snapshot of an unchanged
// tree does not read the files again, and a changed file is read and reported.
func TestInstructionCacheSkipsUnchangedReads(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, ".git"), 0o755); err != nil {
		t.Fatalf("mkdir .git: %v", err)
	}
	writeInstructionFile(t, dir, "AGENTS.md", "# One\n")
	runner, opened := newInstructionFixture(t, dir)
	producer := instructionsInjector{runner: runner}
	baseline, ok, _ := produceOnly(t, producer, injectInput{sess: opened})
	if !ok {
		t.Fatal("no baseline")
	}
	appendInjectedOrFail(t, opened, baseline)

	cached, hit := runner.cachedInstructionFile(filepath.Join(dir, "AGENTS.md"), ".\x00AGENTS.md", fileSizeOf(t, filepath.Join(dir, "AGENTS.md")), modTimeOf(t, filepath.Join(dir, "AGENTS.md")))
	if !hit || cached.digest == "" {
		t.Fatalf("the first read was not cached: %+v %v", cached, hit)
	}

	// A changed file invalidates its entry, so the delta still sees the change.
	writeInstructionFile(t, dir, "AGENTS.md", "# Two\n")
	if _, hit := runner.cachedInstructionFile(filepath.Join(dir, "AGENTS.md"), ".\x00AGENTS.md", fileSizeOf(t, filepath.Join(dir, "AGENTS.md")), modTimeOf(t, filepath.Join(dir, "AGENTS.md"))); hit {
		t.Fatal("a changed file was served from the cache")
	}
	changed, ok, err := produceOnly(t, producer, injectInput{sess: opened})
	if err != nil || !ok {
		t.Fatalf("change: ok=%v err=%v", ok, err)
	}
	if !strings.Contains(changed.text, "# Two") {
		t.Fatalf("the changed file was not re-read:\n%s", changed.text)
	}
}

// fileSizeOf and modTimeOf are the version a cache entry is validated against.
func fileSizeOf(t *testing.T, path string) int64 {
	t.Helper()
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	return info.Size()
}

func modTimeOf(t *testing.T, path string) int64 {
	t.Helper()
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	return info.ModTime().UnixNano()
}
