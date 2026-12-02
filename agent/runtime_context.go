package agent

// The runtime context is one snapshot of facts about the current session, sent as a
// user-role reminder and replaced when it changes.
//
// DSH models it as a message projection
// (packages/core/agent-loop/src/runtime-context.ts): a snapshot carries named
// sections, the first one opens with "The following information describes your
// current session:", every later one says it replaces the earlier versions, and an
// empty snapshot says the earlier ones no longer apply. The message is recorded with
// source {kind: "runtime-context", form: "snapshot", sections}. dsh-go published the
// same facts as its own `skill-catalog` event, so a reader saw a producer name DSH
// has never used and no section list to render.

import (
	"encoding/json"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/session"
)

const (
	runtimeContextKind = "runtime-context"
	runtimeContextForm = "snapshot"

	runtimeContextFirstIntro = "The following information describes your current session:"
	runtimeContextLaterIntro = "The following information describes your current session. " +
		"It replaces earlier versions of this context, including any retained in conversation summaries."
	// runtimeContextCleared is what an empty snapshot says, so a reader learns that
	// what came before is no longer in force instead of being left to assume it.
	runtimeContextCleared = "<system-reminder>\nCurrent runtime context: none. " +
		"Earlier runtime-context snapshots no longer apply.\n</system-reminder>"
)

// runtimeSection is one named contribution to the snapshot.
type runtimeSection struct {
	Name string `json:"name"`
	Text string `json:"text"`
}

// runtimeSectionsFor builds the snapshot for a session. The skill catalog is one
// section; a session without skills contributes none.
func (r *Runner) runtimeSectionsFor(sess *session.Session) []runtimeSection {
	catalog := renderSkillCatalog(r.skillsFor(sess))
	if strings.TrimSpace(catalog) == "" {
		return nil
	}
	return []runtimeSection{{Name: "skills", Text: catalog}}
}

// retainedRuntimeSections returns the sections of the newest snapshot in the log,
// and whether any snapshot was ever recorded.
//
// A session that never had one must not open with the "replaces earlier versions"
// wording: the distinction is exactly what the first/later intros encode.
func retainedRuntimeSections(sess *session.Session) ([]runtimeSection, bool) {
	if sess == nil {
		return nil, false
	}
	surface := sess.Surface()
	for i := len(surface) - 1; i >= 0; i-- {
		event := surface[i]
		if event.Type != session.EventUserMessage {
			continue
		}
		var stored struct {
			Source struct {
				Kind     string           `json:"kind"`
				Sections []runtimeSection `json:"sections"`
			} `json:"source"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		if stored.Source.Kind != runtimeContextKind {
			continue
		}
		return stored.Source.Sections, true
	}
	return nil, false
}

// runtimeContextPayload renders the snapshot that should be sent now, or false when
// the retained one already matches.
func (r *Runner) runtimeContextPayload(sess *session.Session) (string, []runtimeSection, bool) {
	sections := r.runtimeSectionsFor(sess)
	retained, hadOne := retainedRuntimeSections(sess)
	if !hadOne && len(sections) == 0 {
		return "", nil, false
	}
	if hadOne && sameRuntimeSections(retained, sections) {
		return "", nil, false
	}
	if len(sections) == 0 {
		// The facts went away: say so rather than leaving the last snapshot looking
		// current.
		return runtimeContextCleared, nil, true
	}
	intro := runtimeContextLaterIntro
	if !hadOne {
		intro = runtimeContextFirstIntro
	}
	parts := make([]string, 0, len(sections))
	for _, section := range sections {
		parts = append(parts, section.Text)
	}
	body := escapeSystemReminderTag(strings.Join(parts, "\n\n"))
	return "<system-reminder>\n" + intro + "\n\n" + body + "\n</system-reminder>", sections, true
}

// escapeSystemReminderTag keeps a section's own text from closing the reminder
// early, the same escape DSH applies when it renders the body.
func escapeSystemReminderTag(text string) string {
	return strings.ReplaceAll(text, "</system-reminder>", "<\\/system-reminder>")
}

func sameRuntimeSections(left, right []runtimeSection) bool {
	if len(left) != len(right) {
		return false
	}
	for i := range left {
		if left[i].Name != right[i].Name || left[i].Text != right[i].Text {
			return false
		}
	}
	return true
}
