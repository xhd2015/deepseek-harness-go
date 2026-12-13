package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"unicode/utf8"
)

// skill loads one skill's instructions into the conversation.
//
// The session carries a catalog of names and descriptions; this tool pulls the
// body of one. It never answers "not found" silently: a model that asked for
// instructions and got nothing would proceed as if it had read them.

// skillToolName is the DSH tool name.
const skillToolName = "skill"

// skillDescription is DSH's wording, extended by the one thing this backend adds:
// a skill that lives outside the catalog can be loaded by its file.
const skillDescription = "Load the full instructions for a skill. Call it before acting on a task that names or clearly matches a skill in the session skill catalog; a skill that lives outside those directories is loaded by giving its file in optional_explicit_path."

// skillExplicitPathArg is the argument naming a skill file outside the catalog.
// The name is long on purpose: it says the path is the exception, not the rule.
const skillExplicitPathArg = "optional_explicit_path"

// skillExplicitMaxBytes bounds a skill file loaded by path. A body is meant to be
// read into the context, so a file large enough to crowd the window is refused
// rather than truncated into instructions that end mid-sentence.
const skillExplicitMaxBytes = 256 * 1024

// skillResult is the tool result: the skill's identity and its instructions.
type skillResult struct {
	Name     string `json:"name"`
	Provider string `json:"provider"`
	Content  string `json:"content"`
	// Path is the file the body was read from and Source says how it was found:
	// "catalog" for a name, "explicit" for a path the caller gave.
	Path     string          `json:"path,omitempty"`
	Source   string          `json:"source,omitempty"`
	Resource json.RawMessage `json:"resourceBase,omitempty"`
}

// skill loads and frames one skill.
func (e *ToolExecutor) skill(ctx context.Context, inv ToolInvocation, args map[string]any) ToolOutcome {
	_ = ctx
	// A misspelled path argument is worth one sentence: the name is long, and
	// "name or optional_explicit_path is required" reads as if nothing was given.
	if hint := skillUnknownPathArg(args); hint != "" {
		return ToolOutcome{Text: hint, IsError: true}
	}
	name, _ := stringArg(args, "name")
	name = strings.TrimSpace(name)
	explicit, _ := stringArg(args, skillExplicitPathArg)
	explicit = strings.TrimSpace(explicit)
	if explicit != "" {
		return e.skillFromPath(inv, explicit)
	}
	if name == "" {
		return ToolOutcome{Text: "name or " + skillExplicitPathArg + " is required", IsError: true}
	}
	definition, ok := FindSkill(e.skills, name)
	if !ok {
		// Names alone are not enough to recover from: a model that cannot find a
		// name has nothing to tell a typo from a skill that lives in a directory
		// this session never searched, so it invents a root -- one session read
		// ~/.eluc/agents/skills/browser-agent/SKILL.md, a directory no root names,
		// for a skill that was in its own catalog. Naming the directories is the
		// missing half of the answer.
		return ToolOutcome{
			Text: "skill " + `"` + name + `"` + " is unknown or no longer available." + skillDirsText(e.skills) +
				" Available skills: " + strings.Join(skillNames(e.skills), ", ") +
				". A skill outside those directories can be loaded by its file: give " + skillExplicitPathArg + " (it must end with .md).",
			IsError: true,
		}
	}
	if definition.DisableModelInvocation {
		return ToolOutcome{Text: "skill " + `"` + name + `"` + " is not available for model invocation", IsError: true}
	}
	resource := map[string]any{"kind": "directory", "path": definition.ResourceBase}
	encodedResource, err := json.Marshal(resource)
	if err != nil {
		return ToolOutcome{Text: "encode resource base: " + err.Error(), IsError: true}
	}
	encoded, err := json.Marshal(skillResult{
		Name:     definition.Name,
		Provider: "filesystem",
		Content:  definition.Content,
		Path:     filepath.ToSlash(definition.Path),
		Source:   "catalog",
		Resource: encodedResource,
	})
	if err != nil {
		return ToolOutcome{Text: "encode result: " + err.Error(), IsError: true}
	}
	// The model reads the framed form, so the instructions arrive exactly where
	// the conversation says they do.
	return ToolOutcome{
		Text:    RenderSkillContent(definition),
		Meta:    map[string]any{"skill": definition.Name},
		Content: nil,
		Present: json.RawMessage(encoded),
	}
}

// skillNames lists catalog names for an error message.
func skillNames(skills []SkillDefinition) []string {
	names := make([]string, 0, len(skills))
	for _, skill := range skills {
		if skill.DisableModelInvocation {
			continue
		}
		names = append(names, skill.Name)
	}
	return names
}

// skillDirsText names the directories this catalog came from, in precedence
// order, so a miss distinguishes "wrong name" from "a directory nothing here
// searches". A hand-built catalog has no roots to name and says nothing.
func skillDirsText(skills []SkillDefinition) string {
	seen := map[string]bool{}
	var roots []string
	for _, skill := range skills {
		if skill.root == "" || seen[skill.root] {
			continue
		}
		seen[skill.root] = true
		roots = append(roots, skill.root)
	}
	if len(roots) == 0 {
		return ""
	}
	return " Skills for this session come from: " + strings.Join(roots, ", ") + "."
}

// skillFromPath loads one skill file the caller named, for a skill that is not in
// this session's catalog.
//
// The read is deliberately not confined to the workspace: a skill is instructions
// the person installed, and the model may be working in a repository that holds
// none of them. If a read policy is ever added to this backend, this call site is
// the documented exception -- gating it would make a skill unloadable exactly when
// the guidance matters most.
func (e *ToolExecutor) skillFromPath(inv ToolInvocation, explicit string) ToolOutcome {
	if !strings.HasSuffix(strings.ToLower(explicit), ".md") {
		return ToolOutcome{Text: skillExplicitPathArg + " must name a .md file", IsError: true}
	}
	target, display, err := e.resolvePath(inv, explicit, false)
	if err != nil {
		return ToolOutcome{Text: fmt.Sprintf("cannot read %q: %s", display, pathErrorText(err)), IsError: true}
	}
	info, err := os.Stat(target)
	if err != nil {
		return ToolOutcome{Text: fmt.Sprintf("cannot read %q: %s", display, pathErrorText(err)), IsError: true}
	}
	if !info.Mode().IsRegular() {
		return ToolOutcome{Text: fmt.Sprintf("cannot read %q: not a regular file", display), IsError: true}
	}
	if info.Size() > skillExplicitMaxBytes {
		return ToolOutcome{Text: fmt.Sprintf("%s is %d bytes; the limit for a skill file is %d", skillExplicitPathArg, info.Size(), skillExplicitMaxBytes), IsError: true}
	}
	definition, err := readSkill(target)
	if err != nil {
		return ToolOutcome{Text: fmt.Sprintf("cannot read %q: %v", display, err), IsError: true}
	}
	if !utf8.ValidString(definition.Content) {
		return ToolOutcome{Text: fmt.Sprintf("cannot read %q: invalid UTF-8 text", display), IsError: true}
	}
	// A file that carries the marker says the same thing however it is reached;
	// honouring it only for catalog loads would make the flag meaningless.
	if definition.DisableModelInvocation {
		return ToolOutcome{Text: "skill " + `"` + definition.Name + `"` + " is not available for model invocation", IsError: true}
	}
	definition.Path = display
	resource := map[string]any{"kind": "directory", "path": definition.ResourceBase}
	encodedResource, err := json.Marshal(resource)
	if err != nil {
		return ToolOutcome{Text: "encode resource base: " + err.Error(), IsError: true}
	}
	encoded, err := json.Marshal(skillResult{
		Name:     definition.Name,
		Provider: "filesystem",
		Content:  definition.Content,
		Path:     filepath.ToSlash(display),
		Source:   "explicit",
		Resource: encodedResource,
	})
	if err != nil {
		return ToolOutcome{Text: "encode result: " + err.Error(), IsError: true}
	}
	return ToolOutcome{
		Text:    RenderSkillContent(definition),
		Meta:    map[string]any{"skill": definition.Name, "path": filepath.ToSlash(display), "source": "explicit"},
		Content: nil,
		Present: json.RawMessage(encoded),
	}
}

// skillUnknownPathArg reports a path-shaped argument the schema does not declare,
// so a typo costs one sentence instead of a round trip.
func skillUnknownPathArg(args map[string]any) string {
	for key := range args {
		if key == "name" || key == skillExplicitPathArg {
			continue
		}
		if strings.Contains(strings.ToLower(key), "path") {
			return "unknown argument " + strconv.Quote(key) + "; did you mean " + skillExplicitPathArg + "?"
		}
	}
	return ""
}
