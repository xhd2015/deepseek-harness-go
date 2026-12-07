package agent

// The model cannot load a skill it has never heard of.
//
// DSH publishes the catalog as its own durable message, not as a section of the
// runtime snapshot (packages/skill/tool-skill/src/index.ts:230). It carries a
// `catalog` form and the entries it rendered, so a reader can show the list
// without re-parsing the text, and it is republished whenever the entries change
// or the previous message is no longer in the model's history.
//
// Republishing is an append, not an edit: a later message says it replaces every
// earlier list. The old row stays in the log and in history, which is what makes
// the transcript explain itself — a reader can see what the model knew at each
// point, and compaction can summarize it like any other content.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/session"
)

const (
	// skillCatalogEventType is the source kind and the marker the projection reads.
	skillCatalogEventType = "skill-catalog"
	skillCatalogForm      = "catalog"
	// catalogDescriptionMaxLength is DSH's DEFAULT_CATALOG_DESCRIPTION_MAX_LENGTH.
	// A longer description is truncated with an ellipsis so one skill's prose
	// cannot dominate the catalog.
	catalogDescriptionMaxLength = 500
)

// skillCatalogEntry is one item as the source records it: the name the model
// passes to the skill tool, and the normalized description it saw.
type skillCatalogEntry struct {
	Name        string `json:"name"`
	Description string `json:"description"`
}

// skillCatalogInjector publishes the catalog.
type skillCatalogInjector struct{ runner *Runner }

func (skillCatalogInjector) name() string { return skillCatalogEventType }

func (i skillCatalogInjector) produce(in injectInput) (injected, bool, error) {
	entries := skillCatalogEntriesFor(i.runner.skillsFor(in.sess))
	// dsh-go resolves skills synchronously and completely, so discovery is never
	// partial. The flag stays in the shape because a reader and DSH both key on
	// it, and a future provider that can fail partway needs it.
	incomplete := false
	digest := skillCatalogDigest(entries, incomplete)
	history := skillCatalogHistory(in.sess)
	if history.visible && history.visibleDigest == digest {
		return injected{}, false, nil
	}
	if !history.published && len(entries) == 0 && !incomplete {
		// Nothing to say, and no earlier list that needs replacing.
		return injected{}, false, nil
	}
	text := renderSkillCatalog(entries, incomplete, history.published)
	source := map[string]any{
		"kind":    skillCatalogEventType,
		"form":    skillCatalogForm,
		"entries": entries,
	}
	if history.published {
		source["update"] = true
	}
	if incomplete {
		source["incomplete"] = true
	}
	return injected{text: text, source: source}, true, nil
}

// skillCatalogHistory reports whether a catalog was ever published and, when the
// newest one is still visible, the digest of what it showed.
//
// Only a visible message answers the digest question: a catalog that compaction
// replaced is still in the log but no longer in the model's history, so the same
// entries must be published again.
func skillCatalogHistory(sess *session.Session) struct {
	published     bool
	visible       bool
	visibleDigest string
} {
	state := newestOnSurfaceWhere(sess, skillCatalogEventType, func(source map[string]any) bool {
		_, ok := catalogEntriesOf(source)
		return ok
	})
	history := struct {
		published     bool
		visible       bool
		visibleDigest string
	}{published: state.found}
	if !state.found || !state.onSurface {
		return history
	}
	entries, ok := catalogEntriesOf(storedSourceOf(state.event))
	if !ok {
		return history
	}
	history.visible = true
	history.visibleDigest = skillCatalogDigest(entries, storedSourceIncomplete(state.event))
	return history
}

// catalogEntriesOf reads the entry list one durable catalog recorded.
func catalogEntriesOf(source map[string]any) ([]skillCatalogEntry, bool) {
	if source == nil {
		return nil, false
	}
	raw, ok := source["entries"]
	if !ok {
		return nil, false
	}
	encoded, err := json.Marshal(raw)
	if err != nil {
		return nil, false
	}
	var entries []skillCatalogEntry
	if json.Unmarshal(encoded, &entries) != nil {
		return nil, false
	}
	for _, entry := range entries {
		if strings.TrimSpace(entry.Name) == "" {
			return nil, false
		}
	}
	return entries, true
}

// storedSourceIncomplete reads the partial-discovery flag off a durable message.
func storedSourceIncomplete(event session.Event) bool {
	source := storedSourceOf(event)
	if source == nil {
		return false
	}
	value, ok := source["incomplete"].(bool)
	return ok && value
}

// skillCatalogEntriesFor normalizes the catalog for both the text and the source.
func skillCatalogEntriesFor(skills []SkillDefinition) []skillCatalogEntry {
	entries := make([]skillCatalogEntry, 0, len(skills))
	for _, skill := range skills {
		if skill.DisableModelInvocation {
			// A user-only skill is not in the model's namespace at all.
			continue
		}
		entries = append(entries, skillCatalogEntry{
			Name:        skill.Name,
			Description: catalogDescription(skill.Description, catalogDescriptionMaxLength),
		})
	}
	return entries
}

// catalogDescription collapses whitespace and bounds the length, the way DSH
// normalizes a skill summary before publishing it.
func catalogDescription(value string, maxLength int) string {
	normalized := strings.Join(strings.Fields(value), " ")
	if len([]rune(normalized)) <= maxLength {
		return normalized
	}
	runes := []rune(normalized)
	return string(runes[:maxLength-3]) + "..."
}

// skillCatalogDigest is the identity of one catalog.
//
// It is built from JSON per entry rather than a separator character, because
// every separator is itself a legal description character and only quoting makes
// the boundary exact (packages/skill/tool-skill/src/index.ts:357).
func skillCatalogDigest(entries []skillCatalogEntry, incomplete bool) string {
	hash := sha256.New()
	if incomplete {
		hash.Write([]byte("incomplete\n"))
	}
	for index, entry := range entries {
		if index > 0 {
			hash.Write([]byte("\n"))
		}
		hash.Write([]byte(jsonPair(entry.Name, entry.Description)))
	}
	return hex.EncodeToString(hash.Sum(nil))
}

// jsonPair encodes two strings as a JSON array without HTML escaping, matching
// the canonical form the digest is defined over.
func jsonPair(left, right string) string {
	var buffer strings.Builder
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode([]string{left, right}); err != nil {
		return `["",""]`
	}
	return strings.TrimSuffix(buffer.String(), "\n")
}

// escapeCatalogText escapes the characters that would end the plugin-owned frame.
// DSH escapes &, <, and > in that order so a description cannot close the
// reminder or open a tag the reader would act on.
func escapeCatalogText(value string) string {
	return strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;").Replace(value)
}

// renderSkillCatalog renders the model-facing catalog.
//
// `update` selects the replacement wording: a catalog published after an earlier
// one says it supersedes every earlier list, because the model may still hold the
// old names.
func renderSkillCatalog(entries []skillCatalogEntry, incomplete, update bool) string {
	lines := []string{"<system-reminder>"}
	switch {
	case update && incomplete:
		lines = append(lines, "Skill discovery is incomplete. This catalog of currently available skills replaces every earlier available-skills list in this session:")
	case update:
		lines = append(lines, "The available skill catalog changed. This complete catalog replaces every earlier available-skills list in this session:")
	case len(entries) == 0:
		lines = append(lines, "No skills could be confirmed in this discovery attempt.")
	default:
		lines = append(lines, "A skill is a reusable set of task-specific instructions. The following skills are available in this session:")
	}
	lines = append(lines, "", "<available_skills>")
	for _, entry := range entries {
		lines = append(lines, "- `"+entry.Name+"`: "+escapeCatalogText(entry.Description))
	}
	lines = append(lines, "</available_skills>", "")
	if incomplete {
		lines = append(lines, incompleteCatalogNotice(), "")
	}
	if update {
		if len(entries) == 0 {
			if incomplete {
				lines = append(lines, "No skills could be confirmed in this discovery attempt. Do not use names from earlier skill catalogs.")
			} else {
				lines = append(lines, "No skills are currently available through the `skill` tool. Do not use names from earlier skill catalogs.")
			}
			lines = append(lines, "A user may still invoke a skill directly; its <skill_content> block then appears in this conversation. Follow it, and do not call the `skill` tool for it.")
		} else {
			lines = append(lines, "Use only names in this replacement catalog. If the user names a listed skill, or the task clearly matches its description, call the `skill` tool with the exact name before acting.")
			lines = append(lines, "A user may also invoke a skill directly; its <skill_content> block then appears in this conversation. Follow it, and do not call the `skill` tool again for that skill.")
		}
	} else if len(entries) == 0 {
		lines = append(lines, "Wait for an updated catalog before calling the `skill` tool. Do not infer skill instructions from an empty catalog.")
	} else {
		lines = append(lines, "If the user names a skill, or the task clearly matches a skill's description, call the `skill` tool with the exact skill name before taking task actions. Load all applicable skills, then follow their full instructions. This catalog contains summaries only; do not infer or follow a skill's instructions until it has been loaded.")
		lines = append(lines, "A user may also invoke a skill directly; its <skill_content> block then appears in this conversation. Follow it, and do not call the `skill` tool again for that skill.")
	}
	lines = append(lines, "</system-reminder>")
	return strings.Join(lines, "\n")
}

// incompleteCatalogNotice explains a partial discovery, so the model does not
// treat a missing name as proof that the skill does not exist.
func incompleteCatalogNotice() string {
	return "Some skills could not be checked. Only confirmed skills are listed; a lower-priority definition of the same name may be selected when a preferred source is unavailable. Discovery will be retried on the next request."
}

// skillsFor reports the catalog for one session, honouring its workspace.
//
// A server started in one directory can host sessions in many; resolving once at
// boot would hand every session the skills of the launch directory.
func (r *Runner) skillsFor(sess *session.Session) []SkillDefinition {
	if r.cfg.ResolveSkills != nil && sess != nil {
		if resolved := r.cfg.ResolveSkills(sess.Cwd()); len(resolved) > 0 {
			return resolved
		}
	}
	return r.cfg.Skills
}
