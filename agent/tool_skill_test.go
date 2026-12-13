package agent

import (
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// writeSkill plants one skill file in a root.
func writeSkill(t *testing.T, root, dir, frontmatter, body string) {
	t.Helper()
	target := filepath.Join(root, dir)
	if err := os.MkdirAll(target, 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	content := "---\n" + frontmatter + "---\n\n" + body + "\n"
	if err := os.WriteFile(filepath.Join(target, skillFileName), []byte(content), 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
}

// TestSkillLoadsItsInstructions is the acceptance criterion: a model names a real
// skill and gets its body, not a no-op.
func TestSkillLoadsItsInstructions(t *testing.T) {
	root := t.TempDir()
	writeSkill(t, root, "brainstorm", "name: brainstorm\ndescription: Plan before building.\n",
		"# Brainstorm\n\nAsk before implementing.")
	writeSkill(t, root, "office", "name: office\ndescription: Office files.\n", "Office body.")

	skills, err := LoadSkills([]SkillRoot{{Path: root, Source: "test"}})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if len(skills) != 2 {
		t.Fatalf("loaded %d skills: %v", len(skills), skills)
	}
	// A flat `<name>.md` is the other accepted shape.
	flat := filepath.Join(root, "flat.md")
	if err := os.WriteFile(flat, []byte("# Flat\n\nno frontmatter\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	skills, err = LoadSkills([]SkillRoot{{Path: root, Source: "test"}})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if _, ok := FindSkill(skills, "flat"); !ok {
		t.Fatalf("a flat skill was not named after its file: %v", namesOf(skills))
	}

	executor := NewToolExecutor(root)
	executor.SetSkills(skills)
	output, isError := callTool(t, executor, ToolInvocation{SessionID: "skill-1"}, "skill", map[string]any{
		"name": "brainstorm",
	})
	if isError {
		t.Fatalf("skill failed: %s", output)
	}
	// The framing is what tells the model where the instructions begin.
	for _, want := range []string{"<skill_content name=\"brainstorm\">", "<skill_instructions>", "Ask before implementing."} {
		if !strings.Contains(output, want) {
			t.Fatalf("output is missing %q: %s", want, output)
		}
	}
}

// TestSkillNamesTheMissingName keeps a typo from reading as success.
func TestSkillNamesTheMissingName(t *testing.T) {
	root := t.TempDir()
	writeSkill(t, root, "brainstorm", "name: brainstorm\ndescription: Plan.\n", "body")
	skills, err := LoadSkills([]SkillRoot{{Path: root, Source: "test"}})
	if err != nil {
		t.Fatal(err)
	}
	executor := NewToolExecutor(root)
	executor.SetSkills(skills)
	output, isError := callTool(t, executor, ToolInvocation{SessionID: "skill-2"}, "skill", map[string]any{
		"name": "brainstrm",
	})
	if !isError {
		t.Fatalf("an unknown skill was accepted: %s", output)
	}
	if !strings.Contains(output, "brainstrm") || !strings.Contains(output, "brainstorm") {
		t.Fatalf("the error neither names the typo nor lists the catalog: %s", output)
	}
}

// TestSkillRefusesUserOnlySkills respects the invocation policy in the file.
//
// The miss above is the one a verification session hit in the field: it asked
// for a name this catalog does not hold, was told only the names it does, and
// went on to read a path under a directory no root names. The directories are
// the half of the answer that keeps it from inventing one.
func TestSkillNamesTheDirectoriesItSearched(t *testing.T) {
	agentsHome := t.TempDir()
	skillsDir := filepath.Join(agentsHome, "skills")
	writeSkill(t, skillsDir, "brainstorm", "name: brainstorm\ndescription: Plan.\n", "body")
	roots := SkillRoots(t.TempDir(), t.TempDir(), agentsHome, nil)
	skills, err := LoadSkills(roots)
	if err != nil {
		t.Fatal(err)
	}
	executor := NewToolExecutor(t.TempDir())
	executor.SetSkills(skills)
	output, isError := callTool(t, executor, ToolInvocation{SessionID: "skill-dirs"}, "skill", map[string]any{
		"name": "eluc-do-verification",
	})
	if !isError {
		t.Fatalf("an unknown skill was accepted: %s", output)
	}
	if want := "Skills for this session come from: " + filepath.ToSlash(skillsDir) + "."; !strings.Contains(output, want) {
		t.Fatalf("the error does not name the searched directory %q: %s", want, output)
	}
	if !strings.Contains(output, "brainstorm") {
		t.Fatalf("the error stopped listing the catalog: %s", output)
	}

	// A catalog built in memory has no roots to name, so it adds no clause
	// rather than an empty one.
	bare := NewToolExecutor(t.TempDir())
	bare.SetSkills([]SkillDefinition{{SkillSummary: SkillSummary{Name: "brainstorm"}}})
	output, _ = callTool(t, bare, ToolInvocation{SessionID: "skill-bare"}, "skill", map[string]any{"name": "nope"})
	if strings.Contains(output, "come from") {
		t.Fatalf("a rootless catalog claimed a directory: %s", output)
	}
}

func TestSkillRefusesUserOnlySkills(t *testing.T) {
	root := t.TempDir()
	writeSkill(t, root, "secret", "name: secret\ndescription: x\ndisable-model-invocation: true\n", "body")
	skills, err := LoadSkills([]SkillRoot{{Path: root, Source: "test"}})
	if err != nil {
		t.Fatal(err)
	}
	executor := NewToolExecutor(root)
	executor.SetSkills(skills)
	if _, isError := callTool(t, executor, ToolInvocation{SessionID: "s"}, "skill", map[string]any{"name": "secret"}); !isError {
		t.Fatal("a user-only skill was loaded for the model")
	}
}

// TestUserAgentsSkillsAreSearched is the gap the verification agent found: the
// person's own skills live in ~/.agents/skills, and a backend that never looks
// there answers "unknown skill" for names that plainly exist.
func TestUserAgentsSkillsAreSearched(t *testing.T) {
	agentsHome := t.TempDir()
	writeSkill(t, filepath.Join(agentsHome, "skills"), "brainstorm", "name: brainstorm\ndescription: Plan first.\n", "Ask before building.")

	roots := SkillRoots(t.TempDir(), t.TempDir(), agentsHome, nil)
	var sources []string
	for _, root := range roots {
		sources = append(sources, root.Source)
	}
	if !strings.Contains(strings.Join(sources, ","), "user-agents") {
		t.Fatalf("sources = %v, want the user agents root among them", sources)
	}
	skills, err := LoadSkills(roots)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	skill, ok := FindSkill(skills, "brainstorm")
	if !ok {
		t.Fatalf("a user-level skill was not found; loaded %v", namesOf(skills))
	}
	if skill.Description != "Plan first." {
		t.Fatalf("skill = %+v", skill)
	}
}

// TestAgentsHomeHonoursTheEnvironment keeps the root overridable for a deployment
// that keeps agents state elsewhere.
func TestAgentsHomeHonoursTheEnvironment(t *testing.T) {
	t.Setenv("DSH_AGENTS_HOME", "/opt/agents")
	if got := AgentsHome(); got != "/opt/agents" {
		t.Fatalf("AgentsHome = %q", got)
	}
}

// TestProjectSkillWinsOverUserSkill pins the precedence the roots encode.
func TestProjectSkillWinsOverUserSkill(t *testing.T) {
	project := t.TempDir()
	user := t.TempDir()
	writeSkill(t, project, "shared", "name: shared\ndescription: project.\n", "project body")
	writeSkill(t, user, "shared", "name: shared\ndescription: user.\n", "user body")
	skills, err := LoadSkills([]SkillRoot{
		{Path: project, Source: "project-dsh"},
		{Path: user, Source: "user-dsh"},
	})
	if err != nil {
		t.Fatal(err)
	}
	skill, ok := FindSkill(skills, "shared")
	if !ok || skill.Description != "project." {
		t.Fatalf("the user skill won: %+v", skill)
	}
}

// namesOf renders catalog names for a failure message.
func namesOf(skills []SkillDefinition) []string {
	names := make([]string, 0, len(skills))
	for _, skill := range skills {
		names = append(names, skill.Name)
	}
	return names
}

var _ = context.Background

// writeSkillAt writes one skill file at an explicit path and returns it.
func writeSkillAt(t *testing.T, path, frontmatter, body string) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	content := body
	if frontmatter != "" {
		content = "---\n" + frontmatter + "---\n\n" + body
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	return path
}

// TestSkillLoadsByExplicitPath is the capability the catalog cannot offer: a skill
// installed somewhere no skill root names.
func TestSkillLoadsByExplicitPath(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	// The resolved path is what resolvePath reports on macOS, where /var is a link
	// to /private/var.
	base, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	outside := filepath.Join(base, "elsewhere", "SKILL.md")
	writeSkillAt(t, outside, "name: remote-skill\ndescription: Lives outside.\n", "# Remote\n\nDo the thing.")

	output, isError := callTool(t, executor, ToolInvocation{SessionID: "explicit"}, "skill", map[string]any{
		"optional_explicit_path": outside,
	})
	if isError {
		t.Fatalf("skill by path failed: %s", output)
	}
	for _, want := range []string{`<skill_content name="remote-skill">`, "Referenced files resolve against: " + filepath.Dir(outside), "Do the thing."} {
		if !strings.Contains(output, want) {
			t.Fatalf("output is missing %q:\n%s", want, output)
		}
	}
	_ = root
}

// TestSkillExplicitPathExpandsHome: a skill under the person's home is named the
// way they would write it.
func TestSkillExplicitPathExpandsHome(t *testing.T) {
	home, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOME", home)
	writeSkillAt(t, filepath.Join(home, "skills", "home-skill", "SKILL.md"), "name: home-skill\n", "From home.")
	executor, _ := newToolTestExecutor(t)

	output, isError := callTool(t, executor, ToolInvocation{SessionID: "home-skill"}, "skill", map[string]any{
		"optional_explicit_path": "~/skills/home-skill/SKILL.md",
	})
	if isError || !strings.Contains(output, "From home.") {
		t.Fatalf("~/ path = %q, %v", output, isError)
	}
}

// TestSkillExplicitPathRules covers the four ways a path is refused, so a caller
// learns which one it hit.
func TestSkillExplicitPathRules(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	writeSkillAt(t, filepath.Join(root, "notes.txt"), "", "not a skill")

	cases := []struct {
		name string
		args map[string]any
		want string
	}{
		{"not markdown", map[string]any{"optional_explicit_path": filepath.Join(root, "notes.txt")},
			"optional_explicit_path must name a .md file"},
		{"missing", map[string]any{"optional_explicit_path": "~/no/such/SKILL.md"},
			`cannot read "~/no/such/SKILL.md": not found`},
		{"neither argument", map[string]any{},
			"name or optional_explicit_path is required"},
		{"misspelled path", map[string]any{"explicit_path": "x.md"},
			`unknown argument "explicit_path"; did you mean optional_explicit_path?`},
	}
	for _, testCase := range cases {
		output, isError := callTool(t, executor, ToolInvocation{SessionID: "rules"}, "skill", testCase.args)
		if !isError || !strings.Contains(output, testCase.want) {
			t.Fatalf("%s = %q, %v; want %q", testCase.name, output, isError, testCase.want)
		}
	}
}

// TestSkillExplicitPathHonoursUserOnly keeps the frontmatter flag meaningful: a
// skill a person reserved for themselves is not reachable through a path either.
func TestSkillExplicitPathHonoursUserOnly(t *testing.T) {
	executor, _ := newToolTestExecutor(t)
	path := writeSkillAt(t, filepath.Join(t.TempDir(), "secret", "SKILL.md"),
		"name: secret\ndisable-model-invocation: true\n", "body")

	output, isError := callTool(t, executor, ToolInvocation{SessionID: "secret"}, "skill", map[string]any{
		"optional_explicit_path": path,
	})
	if !isError || !strings.Contains(output, "not available for model invocation") {
		t.Fatalf("user-only skill by path = %q, %v", output, isError)
	}
}

// TestSkillExplicitPathRefusesAnOversizedBody: the body goes into the context, so
// a file that would crowd out the work is refused rather than half-read.
func TestSkillExplicitPathRefusesAnOversizedBody(t *testing.T) {
	executor, _ := newToolTestExecutor(t)
	big := strings.Repeat("x", skillExplicitMaxBytes+1)
	path := writeSkillAt(t, filepath.Join(t.TempDir(), "big", "SKILL.md"), "name: big\n", big)

	output, isError := callTool(t, executor, ToolInvocation{SessionID: "big"}, "skill", map[string]any{
		"optional_explicit_path": path,
	})
	if !isError || !strings.Contains(output, "the limit for a skill file is") {
		t.Fatalf("oversized skill = %q, %v", output, isError)
	}
}

// TestSkillExplicitPathWinsOverAName: the file is the authority when both are
// given, and the result says where it came from.
func TestSkillExplicitPathWinsOverAName(t *testing.T) {
	root := t.TempDir()
	writeSkill(t, root, "brainstorm", "name: brainstorm\n", "catalog body")
	skills, err := LoadSkills([]SkillRoot{{Path: root, Source: "test"}})
	if err != nil {
		t.Fatal(err)
	}
	executor := NewToolExecutor(root)
	executor.SetSkills(skills)
	path := writeSkillAt(t, filepath.Join(t.TempDir(), "other", "SKILL.md"), "name: other-skill\n", "other body")

	output, isError := callTool(t, executor, ToolInvocation{SessionID: "both"}, "skill", map[string]any{
		"name": "brainstorm", "optional_explicit_path": path,
	})
	if isError || !strings.Contains(output, `name="other-skill"`) || !strings.Contains(output, "other body") {
		t.Fatalf("both arguments = %q (error=%v)", output, isError)
	}
	outcome := executor.ExecuteOutcome(context.Background(), ToolInvocation{
		SessionID: "both", Name: "skill",
		Arguments: `{"name":"brainstorm","optional_explicit_path":` + strconv.Quote(path) + `}`,
	})
	meta, _ := outcome.Meta.(map[string]any)
	if meta == nil || meta["source"] != "explicit" || meta["path"] == "" {
		t.Fatalf("meta = %+v", outcome.Meta)
	}
}
