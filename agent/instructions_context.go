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
	"unicode/utf8"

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
	// instructionsCompactIntro replaces the baseline intro when the byte budget
	// forced a file out or cut one short. DSH says the same thing in the same
	// place: a model reading a truncated AGENTS.md otherwise believes the file
	// ended there.
	instructionsCompactIntro = "Workspace instructions were omitted or truncated to fit the configured byte budget."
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
	scope      string
	content    string
	digest     string
	trimmed    string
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
	state := instructionStateOf(in.sess)
	// The extra directories are what makes a subdirectory's AGENTS.md reachable:
	// the working directory's own ancestors never name one.
	chain, bounded, err := runner.instructionChain(cwd, runner.instructionExtraDirectories(in.sess, state))
	if err != nil {
		return nil, err
	}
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
		message, ok, err := runner.instructionBaseline(chain, bounded, state, identity)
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
	for _, event := range sess.Events(session.EventUserMessage) {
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
func (r *Runner) instructionBaseline(chain []instructionFile, bounded bool, state instructionState, identity string) (injected, bool, error) {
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
	if bounded {
		// The budget decided what the model gets; saying so is the difference
		// between "the file ends here" and "the file was cut".
		intro = instructionsCompactIntro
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
		"projectRoot":                    "",
		"projectRootMarkers":             []string{".git"},
		"maxBytes":                       instructionMaxBytes,
		"maxSourceBytes":                 instructionMaxSourceBytes,
		"instructionFileCandidates":      []string{"AGENTS.md", "CLAUDE.md"},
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
//
// extraDirs are absolute directories to probe besides the working directory's own
// ancestors: the scopes the model already holds and the directories this step's
// tools touched. Without them a subdirectory's AGENTS.md is invisible to a session
// whose working directory is the repository root, which is the difference this
// list exists to close.
func (r *Runner) instructionChain(cwd string, extraDirs []string) ([]instructionFile, bool, error) {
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
	directories := make([]string, 0, 8+len(extraDirs))
	for directory := filepath.Clean(cwd); ; directory = filepath.Dir(directory) {
		directories = append(directories, directory)
		if directory == root || filepath.Dir(directory) == directory {
			break
		}
	}
	// Reverse: broad to specific, then the extra directories DSH appends after the
	// working directory's own chain.
	ordered := make([]string, 0, len(directories)+len(extraDirs))
	seen := make(map[string]bool, len(directories)+len(extraDirs))
	for index := len(directories) - 1; index >= 0; index-- {
		directory := directories[index]
		if seen[directory] {
			continue
		}
		seen[directory] = true
		ordered = append(ordered, directory)
	}
	for _, directory := range extraDirs {
		directory = filepath.Clean(directory)
		if directory == "" || seen[directory] {
			continue
		}
		// A directory outside the project root has no project-relative display
		// path, and DSH never probes one.
		relative, err := filepath.Rel(root, directory)
		if err != nil || relative == ".." || strings.HasPrefix(relative, ".."+string(filepath.Separator)) {
			continue
		}
		seen[directory] = true
		ordered = append(ordered, directory)
	}
	for _, directory := range ordered {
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
	// A file whose content repeats an earlier candidate in its group renders once:
	// AGENTS.md and CLAUDE.md are often the same text, and the two user-global
	// roots frequently hold a copy of each other. DSH drops the later candidate for
	// the same reason (files.ts: dedupInstructionFilesByCandidateGroup).
	boundedChain, cut := boundInstructionChain(dedupeInstructionChain(chain))
	return boundedChain, cut, nil
}

// dedupeInstructionChain drops later candidates whose trimmed content repeats an
// earlier one in the same group.
//
// The group is the directory for a project file and one group for the whole
// user-global chain, which is DSH's rule: the two user-global roots are one
// source with two spellings, so identical content there is one message.
func dedupeInstructionChain(chain []instructionFile) []instructionFile {
	if len(chain) < 2 {
		return chain
	}
	seen := make(map[string]map[string]bool, 4)
	kept := make([]instructionFile, 0, len(chain))
	for _, file := range chain {
		group := instructionCandidateGroup(file)
		if group == "" {
			kept = append(kept, file)
			continue
		}
		contents := seen[group]
		if contents == nil {
			contents = map[string]bool{}
			seen[group] = contents
		}
		if contents[file.trimmed] {
			continue
		}
		contents[file.trimmed] = true
		kept = append(kept, file)
	}
	return kept
}

// instructionCandidateGroup names the group one candidate is deduplicated within.
func instructionCandidateGroup(file instructionFile) string {
	if file.userGlobal {
		return "user-global"
	}
	directory, _, found := strings.Cut(file.scope, instructionScopeSeparator)
	if !found {
		return ""
	}
	return directory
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
func boundInstructionChain(chain []instructionFile) ([]instructionFile, bool) {
	if len(chain) == 0 {
		return chain, false
	}
	kept := make([]instructionFile, 0, len(chain))
	total := 0
	bounded := false
	for index := len(chain) - 1; index >= 0; index-- {
		file := chain[index]
		added := len(baselineSection(file)) + 2
		if total+added <= instructionMaxBytes {
			kept = append(kept, file)
			total += added
			continue
		}
		bounded = true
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
	return kept, bounded
}

// truncateInstruction cuts a file's text to fit, on a rune boundary: a byte slice
// through a multi-byte character would put invalid UTF-8 in the prompt.
func truncateInstruction(content string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(content) <= maxBytes {
		return content
	}
	cut := content[:maxBytes]
	for len(cut) > 0 && !utf8.ValidString(cut) {
		_, size := utf8.DecodeLastRuneInString(cut)
		if size <= 0 {
			size = 1
		}
		cut = cut[:len(cut)-size]
	}
	return cut
}

// cachedInstruction is one instruction file as it was last read, with the version
// that read saw. A candidate whose stat matches is reused without opening it.
type cachedInstruction struct {
	file     instructionFile
	size     int64
	modified int64
}

// instructionCacheLimit bounds the cache. A chain is a handful of files per
// directory; anything beyond this is a session that walked a very deep tree.
const instructionCacheLimit = 256

// loadInstructionFile reads one candidate, skipping missing and oversized files.
//
// The read is cached per session and validated by size and modification time: an
// unchanged chain then costs one stat per candidate per step instead of a read of
// every file. A file that changed is read again, and its new digest is what the
// delta compares.
func (r *Runner) loadInstructionFile(absolute, displayPath, scope string, userGlobal bool) (instructionFile, bool) {
	info, err := os.Stat(absolute)
	if err != nil || !info.Mode().IsRegular() || info.Size() > instructionMaxSourceBytes {
		r.forgetInstructionFile(absolute)
		return instructionFile{}, false
	}
	size, modified := info.Size(), info.ModTime().UnixNano()
	if cached, ok := r.cachedInstructionFile(absolute, scope, size, modified); ok {
		return cached, true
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
	file := instructionFile{
		displayPath: displayPath,
		absolute:    absolute,
		scope:       scope,
		content:     text,
		digest:      hex.EncodeToString(sum[:]),
		trimmed:     strings.TrimSpace(text),
		userGlobal:  userGlobal,
	}
	r.rememberInstructionFile(cachedInstruction{file: file, size: size, modified: modified})
	return file, true
}

// cachedInstructionFile answers one candidate from the cache when the file it
// describes is still the file on disk.
//
// The scope is compared as well as the path: the same file reached through two
// project roots has the same absolute path and a different model-facing one, and
// serving one project's spelling to the other would rewrite the heading.
func (r *Runner) cachedInstructionFile(absolute, scope string, size, modified int64) (instructionFile, bool) {
	if r == nil || absolute == "" {
		return instructionFile{}, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	cached, ok := r.instructionCache[absolute]
	if !ok || cached.file.scope != scope || cached.size != size || cached.modified != modified {
		return instructionFile{}, false
	}
	return cached.file, true
}

// rememberInstructionFile records one read for the next step.
func (r *Runner) rememberInstructionFile(cached cachedInstruction) {
	if r == nil || cached.file.absolute == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.instructionCache == nil {
		r.instructionCache = map[string]cachedInstruction{}
	}
	if len(r.instructionCache) >= instructionCacheLimit {
		// A cache is an optimisation and must never decide what the model is told,
		// so outgrowing the bound simply means starting over.
		r.instructionCache = map[string]cachedInstruction{}
	}
	r.instructionCache[cached.file.absolute] = cached
}

// forgetInstructionFile drops one candidate's cache entry, so a file that became
// unreadable is not resurrected from a stale read.
func (r *Runner) forgetInstructionFile(absolute string) {
	if r == nil || absolute == "" {
		return
	}
	r.mu.Lock()
	delete(r.instructionCache, absolute)
	r.mu.Unlock()
}

// instructionTouchTools are the calls whose success means "the model looked at
// this path". DSH's set is exactly these three; apply_patch is deliberately not
// among them, because its own paths are not a file_path argument.
var instructionTouchTools = map[string]bool{"read": true, "write": true, "edit": true}

// instructionTouchLimit bounds one session's unconsumed touches.
const instructionTouchLimit = 64

// noteTouch records one successfully touched path for the session's next
// instruction snapshot.
func (r *Runner) noteTouch(sessionID, path string) {
	path = strings.TrimSpace(path)
	if r == nil || sessionID == "" || path == "" {
		return
	}
	r.mu.Lock()
	if r.stepTouches == nil {
		r.stepTouches = map[string][]string{}
	}
	touches := append(r.stepTouches[sessionID], path)
	// One step cannot name more distinct places than this and stay readable; the
	// bound also keeps a session whose producer never runs from growing the set
	// for the life of the process.
	if len(touches) > instructionTouchLimit {
		touches = touches[len(touches)-instructionTouchLimit:]
	}
	r.stepTouches[sessionID] = touches
	r.mu.Unlock()
}

// takeStepTouches returns this step's touches and forgets them: a path is
// evidence about the step that touched it, not a standing fact.
func (r *Runner) takeStepTouches(sessionID string) []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	touches := r.stepTouches[sessionID]
	delete(r.stepTouches, sessionID)
	return touches
}

// instructionExtraDirectories is what the chain probes beyond the working
// directory's own ancestors:
//
//   - the directories of scopes the model already holds, so a nested file that
//     was injected once keeps being watched for changes;
//   - for every file this step's tools touched inside the working directory, the
//     directories between the working directory and that file.
//
// Both are absolute and ordered as DSH orders them: visible scopes first, then
// the touched paths in the order they were touched.
func (r *Runner) instructionExtraDirectories(sess *session.Session, state instructionState) []string {
	if sess == nil {
		return nil
	}
	root := instructionProjectRoot(sess.Cwd())
	extra := make([]string, 0, len(state.files)+len(r.stepTouches[sess.ID()]))
	for _, scope := range state.order {
		directory := instructionScopeDirectory(scope)
		if directory == "" || root == "" {
			continue
		}
		extra = append(extra, filepath.Join(root, directory))
	}
	for _, touch := range r.takeStepTouches(sess.ID()) {
		if !filepath.IsAbs(touch) {
			touch = filepath.Join(sess.Cwd(), touch)
		}
		extra = append(extra, instructionTouchedDirectories(sess.Cwd(), filepath.Dir(touch))...)
	}
	return extra
}

// instructionTouchedDirectories lists the directories between the working
// directory and one touched directory, most specific last, excluding the working
// directory itself. A path outside the working directory contributes nothing:
// DSH expands only touches under the cwd.
func instructionTouchedDirectories(cwd, target string) []string {
	cwd = filepath.Clean(cwd)
	target = filepath.Clean(target)
	relative, err := filepath.Rel(cwd, target)
	if err != nil || relative == "." || strings.HasPrefix(relative, "..") || filepath.IsAbs(relative) {
		return nil
	}
	directories := make([]string, 0, 4)
	for directory := target; directory != cwd; directory = filepath.Dir(directory) {
		directories = append(directories, directory)
		if parent := filepath.Dir(directory); parent == directory {
			break
		}
	}
	// Reverse to broad-to-specific, matching the rest of the chain.
	for left, right := 0, len(directories)-1; left < right; left, right = left+1, right-1 {
		directories[left], directories[right] = directories[right], directories[left]
	}
	return directories
}

// instructionScopeDirectory reads the directory part of a scope key, or "" for
// the root's own files.
func instructionScopeDirectory(scope string) string {
	directory, _, found := strings.Cut(scope, instructionScopeSeparator)
	if !found || directory == "." {
		return ""
	}
	return directory
}

// instructionProjectRoot is the root the chain is displayed and bounded against.
func instructionProjectRoot(cwd string) string {
	root := findInstructionProjectRoot(cwd)
	if root == "" {
		return filepath.Clean(cwd)
	}
	return root
}

// noteTouchedFile records the path one successful call named, when the tool is
// one whose path means "the model looked here".
func (r *Runner) noteTouchedFile(sess *session.Session, name, arguments string) {
	if sess == nil || !instructionTouchTools[name] {
		return
	}
	var args struct {
		FilePath string `json:"file_path"`
	}
	if err := json.Unmarshal([]byte(arguments), &args); err != nil {
		return
	}
	if strings.TrimSpace(args.FilePath) == "" {
		return
	}
	path := args.FilePath
	if !filepath.IsAbs(path) {
		path = filepath.Join(sess.Cwd(), path)
	}
	r.noteTouch(sess.ID(), path)
}
