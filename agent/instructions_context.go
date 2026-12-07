package agent

// Workspace instruction files as durable context.
//
// A checkout carries its rules in AGENTS.md (and its CLAUDE.md-compatible
// siblings). DSH loads the applicable chain at the first request and keeps it in
// step with the files afterwards, so an agent works from the repository's own
// guidance instead of guessing at conventions.
//
// The chain is user-global first ($DSH_HOME/AGENTS.md, then the shared agents
// root), then every project directory from the repository root down to the
// session's working directory, broad to specific. Each message is an ordinary
// sourced user message, so it replays, compacts, and resumes like any other
// history.

import (
	"crypto/sha1"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// instructionScopeSeparator joins a directory and a candidate name into one
// scope key. No path or file name can contain NUL, so distinct candidates in one
// directory never collide.
const instructionScopeSeparator = "\x00"

const (
	instructionsKind = "agent-instructions"
	instructionsForm = "instructions"

	// instructionMaxBytes caps the project chain and the user-global chain
	// separately, DSH's `maxBytes` default.
	instructionMaxBytes = 65536
	// instructionMaxSourceBytes caps one source file before rendering.
	instructionMaxSourceBytes = 1048576

	instructionsIntro = "The following workspace instructions may be relevant to your work. " +
		"Use them as guidance when applicable. More specific instructions take precedence over broader ones. " +
		"They do not override system, developer, or direct user instructions."
	instructionsReplacementIntro = "This complete workspace instruction baseline replaces all earlier workspace instruction baselines. " +
		instructionsIntro
	instructionsEmptyReplacementIntro = "This complete workspace instruction baseline replaces all earlier workspace instruction baselines. " +
		"No workspace instructions are currently active."
	instructionsAdditionalGuidance = "Use them as guidance when relevant; more specific instructions take precedence. " +
		"They do not override system, developer, or direct user instructions."
)

// instructionChange is one transition a durable message records.
type instructionChange struct {
	Action string `json:"action"`
	Scope  string `json:"scope"`
	Path   string `json:"path"`
	Digest string `json:"digest,omitempty"`
}

// instructionFile is one loaded candidate.
type instructionFile struct {
	// displayPath is what the model reads: project-relative, or ~-abbreviated for
	// a user-global file.
	displayPath string
	absolute    string
	// scope is the per-candidate key: directory plus file name.
	scope string
	content   string
	digest    string
	trimmed   string
	userGlobal bool
}

// instructionsInjector publishes the instruction chain.
type instructionsInjector struct{ runner *Runner }

func (instructionsInjector) name() string { return instructionsKind }

func (i instructionsInjector) produce(in injectInput) ([]injected, error) {
	runner := i.runner
	cwd := ""
	if in.sess != nil {
		cwd = in.sess.Cwd()
	}
	if cwd == "" {
		return nil, nil
	}
	chain, err := runner.instructionChain(cwd)
	if err != nil {
		return nil, err
	}
	state := instructionStateOf(in.sess)
	identity := instructionBaselineIdentity(runner.cfg.DSHHome, cwd)
	baseline := newestOnSurfaceWhere(in.sess, instructionsKind, func(source map[string]any) bool {
		flag, _ := source["baseline"].(bool)
		return flag
	})
	// A baseline that compaction shadowed is no longer in the model's history, so
	// the whole chain has to be published again rather than a delta applied to
	// instructions the model can no longer read.
	baselineVisible := baseline.found && baseline.onSurface
	if !baselineVisible || state.baselineIdentity != identity {
		message, ok, err := runner.instructionBaseline(chain, state, identity)
		return one(message, ok), err
	}
	message, ok, err := runner.instructionDelta(chain, state)
	return one(message, ok), err
}

// instructionState is what the log says the model has already been told.
type instructionState struct {
	baselineIdentity string
	baseline         bool
	// files maps a scope to the digest the model currently holds for it.
	files map[string]instructionChange
	order []string
}

// instructionStateOf folds every durable instruction message in log order.
func instructionStateOf(sess *session.Session) instructionState {
	state := instructionState{files: map[string]instructionChange{}}
	if sess == nil {
		return state
	}
	for _, event := range sess.Events() {
		if event.Type != session.EventUserMessage || sourceKindOf(event) != instructionsKind {
			continue
		}
		source := storedSourceOf(event)
		if source == nil {
			continue
		}
		if identity, ok := source["baselineIdentity"].(string); ok && identity != "" {
			state.baselineIdentity = identity
			state.baseline = true
		}
		raw, ok := source["changes"]
		if !ok {
			continue
		}
		encoded, err := json.Marshal(raw)
		if err != nil {
			continue
		}
		var changes []instructionChange
		if json.Unmarshal(encoded, &changes) != nil {
			continue
		}
		for _, change := range changes {
			switch change.Action {
			case "remove":
				delete(state.files, change.Scope)
			default:
				if _, exists := state.files[change.Scope]; !exists {
					state.order = append(state.order, change.Scope)
				}
				state.files[change.Scope] = change
			}
		}
	}
	return state
}

// instructionBaseline renders the complete chain.
func (r *Runner) instructionBaseline(chain []instructionFile, state instructionState, identity string) (injected, bool, error) {
	if len(chain) == 0 && !state.baseline {
		return injected{}, false, nil
	}
	changes := make([]instructionChange, 0, len(chain))
	scopes := make(map[string]bool, len(chain))
	for _, file := range chain {
		scopes[file.scope] = true
		changes = append(changes, instructionChange{
			Action: "set",
			Scope:  file.scope,
			Path:   file.displayPath,
			Digest: file.digest,
		})
	}
	// A rebuild retires scopes the new chain no longer covers, so a stale file
	// cannot look current after the baseline it belonged to was replaced.
	for scope, previous := range state.files {
		if scopes[scope] {
			continue
		}
		changes = append(changes, instructionChange{Action: "remove", Scope: scope, Path: previous.Path})
	}
	intro := instructionsIntro
	if state.baseline {
		if len(chain) == 0 {
			intro = instructionsEmptyReplacementIntro
		} else {
			intro = instructionsReplacementIntro
		}
	}
	text := renderInstructionFrame(intro, chain, baselineSection)
	source := map[string]any{
		"kind":             instructionsKind,
		"form":             instructionsForm,
		"baseline":         true,
		"baselineIdentity": identity,
		"changes":          changes,
	}
	return injected{text: text, source: source}, true, nil
}

// instructionDelta renders what changed since the last message.
func (r *Runner) instructionDelta(chain []instructionFile, state instructionState) (injected, bool, error) {
	current := make(map[string]instructionFile, len(chain))
	for _, file := range chain {
		current[file.scope] = file
	}
	changes := make([]instructionChange, 0, len(chain))
	sections := make([]string, 0, len(chain))
	for _, file := range chain {
		previous, seen := state.files[file.scope]
		switch {
		case !seen || previous.Action == "remove":
			changes = append(changes, instructionChange{Action: "set", Scope: file.scope, Path: file.displayPath, Digest: file.digest})
			sections = append(sections, additionalSection(file))
		case previous.Digest != file.digest:
			// A file the model already read that changed afterwards is a
			// replacement, not a discovery.
			changes = append(changes, instructionChange{Action: "replace", Scope: file.scope, Path: file.displayPath, Digest: file.digest})
			sections = append(sections, updatedSection(file))
		}
	}
	// Removals are ordered by path so the message is stable across runs: a map
	// iteration order would rewrite the same facts differently each time.
	removedPaths := make([]string, 0)
	removedScopes := make([]string, 0)
	for scope := range state.files {
		if _, still := current[scope]; still {
			continue
		}
		removedScopes = append(removedScopes, scope)
	}
	sort.Strings(removedScopes)
	for _, scope := range removedScopes {
		previous := state.files[scope]
		removedPaths = append(removedPaths, previous.Path)
		changes = append(changes, instructionChange{Action: "remove", Scope: scope, Path: previous.Path})
		sections = append(sections, removalSection(previous.Path))
	}
	_ = removedPaths
	if len(changes) == 0 {
		return injected{}, false, nil
	}
	text := "<system-reminder>\n" + strings.Join(sections, "\n\n") + "\n</system-reminder>"
	return injected{text: text, source: map[string]any{
		"kind":    instructionsKind,
		"form":    instructionsForm,
		"changes": changes,
	}}, true, nil
}

// baselineSection renders one file inside a baseline.
func baselineSection(file instructionFile) string {
	return "Instructions from: " + file.displayPath + "\n\n" + file.content
}

// additionalSection renders a newly applicable file.
func additionalSection(file instructionFile) string {
	applicability := "These instructions apply to work under `" + directoryScopeOf(file.displayPath) + "`."
	if file.userGlobal {
		applicability = "These user-global instructions apply to all work."
	}
	return "Additional instructions from: " + file.displayPath + "\n\n" +
		applicability + " " + instructionsAdditionalGuidance + "\n\n" + file.content
}

// updatedSection renders a file the model already read whose content changed.
func updatedSection(file instructionFile) string {
	return "Updated instructions from: " + file.displayPath + "\n\n" +
		"This file changed after it was loaded. Use the following content instead of the previously loaded instructions from this file.\n\n" +
		file.content
}

// removalSection retires a file that disappeared.
func removalSection(displayPath string) string {
	return "Instructions removed: " + displayPath + "\n\n" +
		"The previously loaded instructions from this file no longer apply."
}

// renderInstructionFrame wraps the baseline sections in the plugin-owned frame.
func renderInstructionFrame(intro string, chain []instructionFile, section func(instructionFile) string) string {
	parts := make([]string, 0, len(chain))
	for _, file := range chain {
		parts = append(parts, section(file))
	}
	body := strings.Join(parts, "\n\n")
	return "<system-reminder>\n" + intro + "\n\n" + body + "\n</system-reminder>"
}

// directoryScopeOf reads the project-relative directory a display path lives in.
func directoryScopeOf(displayPath string) string {
	directory := filepath.Dir(displayPath)
	if directory == "." || directory == "" {
		return "."
	}
	return filepath.ToSlash(directory)
}

// instructionBaselineIdentity is the discovery, precedence, and budget identity a
// resumed baseline is validated against.
func instructionBaselineIdentity(dshHome, cwd string) string {
	identity := map[string]any{
		"projectRoot":                   "",
		"projectRootMarkers":            []string{".git"},
		"maxBytes":                      instructionMaxBytes,
		"maxSourceBytes":                instructionMaxSourceBytes,
		"instructionFileCandidates":     []string{"AGENTS.md", "CLAUDE.md"},
		"localInstructionFileCandidates": []string{"AGENTS.local.md", "CLAUDE.local.md"},
	}
	if root := findInstructionProjectRoot(cwd); root != "" {
		if relative, err := filepath.Rel(cwd, root); err == nil {
			// DSH renders the project root relative to the working directory, and
			// an empty string when they are the same directory.
			if relative == "." {
				relative = ""
			}
			identity["projectRoot"] = filepath.ToSlash(relative)
		}
	}
	encoded, err := json.Marshal(identity)
	if err != nil {
		return ""
	}
	return string(encoded)
}

// findInstructionProjectRoot walks up from the working directory to the nearest
// marker directory, the way DSH discovers the repository root.
func findInstructionProjectRoot(cwd string) string {
	directory := filepath.Clean(cwd)
	for {
		if _, err := os.Stat(filepath.Join(directory, ".git")); err == nil {
			return directory
		}
		parent := filepath.Dir(directory)
		if parent == directory {
			return ""
		}
		directory = parent
	}
}

// instructionChain loads the applicable files, broad to specific.
func (r *Runner) instructionChain(cwd string) ([]instructionFile, error) {
	chain := make([]instructionFile, 0, 8)
	dshHome := r.cfg.DSHHome
	if dshHome == "" {
		dshHome = os.Getenv("DSH_HOME")
	}
	agentsHome := os.Getenv("DSH_AGENTS_HOME")
	if agentsHome == "" {
		if home, err := os.UserHomeDir(); err == nil {
			agentsHome = filepath.Join(home, ".agents")
		}
	}
	// User-global chain first: the harness home, then the shared agents root.
	userGlobal := make([]instructionFile, 0, 2)
	for _, root := range []struct {
		path  string
		scope string
	}{
		{path: dshHome, scope: "user-global"},
		{path: agentsHome, scope: "agents-global"},
	} {
		if root.path == "" {
			continue
		}
		file, ok := r.loadInstructionFile(filepath.Join(root.path, "AGENTS.md"), abbreviateHome(root.path)+"/AGENTS.md", root.scope+string(rune(0))+"AGENTS.md", true)
		if ok {
			userGlobal = append(userGlobal, file)
		}
	}
	// Project chain: every directory from the root down to the working directory.
	project := make([]instructionFile, 0, 8)
	root := findInstructionProjectRoot(cwd)
	if root == "" {
		root = filepath.Clean(cwd)
	}
	directories := make([]string, 0, 8)
	for directory := filepath.Clean(cwd); ; directory = filepath.Dir(directory) {
		directories = append(directories, directory)
		if directory == root || filepath.Dir(directory) == directory {
			break
		}
	}
	// Reverse: broad to specific.
	for index := len(directories) - 1; index >= 0; index-- {
		directory := directories[index]
		relative, err := filepath.Rel(root, directory)
		if err != nil {
			continue
		}
		for _, name := range []string{"AGENTS.md", "CLAUDE.md", "AGENTS.local.md", "CLAUDE.local.md"} {
			display := name
			scopeDirectory := "."
			if relative != "." {
				display = filepath.ToSlash(filepath.Join(relative, name))
				scopeDirectory = filepath.ToSlash(relative)
			}
			file, ok := r.loadInstructionFile(filepath.Join(directory, name), display, scopeDirectory+instructionScopeSeparator+name, false)
			if ok {
				project = append(project, file)
			}
		}
	}
	chain = append(chain, userGlobal...)
	chain = append(chain, project...)
	return boundInstructionChain(chain), nil
}

// loadInstructionFile reads one candidate, skipping missing and oversized files.
func (r *Runner) loadInstructionFile(absolute, displayPath, scope string, userGlobal bool) (instructionFile, bool) {
	info, err := os.Stat(absolute)
	if err != nil || !info.Mode().IsRegular() || info.Size() > instructionMaxSourceBytes {
		return instructionFile{}, false
	}
	content, err := os.ReadFile(absolute)
	if err != nil {
		return instructionFile{}, false
	}
	text := strings.TrimRight(string(content), "\n")
	if strings.TrimSpace(text) == "" {
		return instructionFile{}, false
	}
	sum := sha1.Sum(content)
	return instructionFile{
		displayPath: displayPath,
		absolute:    absolute,
		scope:       scope,
		content:     text,
		digest:      hex.EncodeToString(sum[:]),
		trimmed:     strings.TrimSpace(text),
		userGlobal:  userGlobal,
	}, true
}

// abbreviateHome renders a directory the way the model should read it.
func abbreviateHome(directory string) string {
	if home, err := os.UserHomeDir(); err == nil && strings.HasPrefix(directory, home) {
		return "~" + strings.TrimPrefix(directory, home)
	}
	return directory
}

// boundInstructionChain keeps the most specific files under the byte budget,
// dropping whole broader files first and truncating the last one that remains.
func boundInstructionChain(chain []instructionFile) []instructionFile {
	if len(chain) == 0 {
		return chain
	}
	kept := make([]instructionFile, 0, len(chain))
	total := 0
	for index := len(chain) - 1; index >= 0; index-- {
		file := chain[index]
		added := len(baselineSection(file)) + 2
		if total+added <= instructionMaxBytes {
			kept = append(kept, file)
			total += added
			continue
		}
		if len(kept) == 0 {
			// The most specific file alone is over budget: truncate it so the
			// model still sees the start of the guidance it was given.
			prefix := "Instructions from: " + file.displayPath + "\n\n"
			file.content = truncateInstruction(file.content, instructionMaxBytes-len(prefix)-2)
			kept = append(kept, file)
		}
		break
	}
	// Reverse back to broad-to-specific.
	for left, right := 0, len(kept)-1; left < right; left, right = left+1, right-1 {
		kept[left], kept[right] = kept[right], kept[left]
	}
	return kept
}

// truncateInstruction cuts a file's text to fit.
func truncateInstruction(content string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(content) <= maxBytes {
		return content
	}
	return content[:maxBytes]
}
