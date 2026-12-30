package agent

// The runtime context is one snapshot of facts about the current session, sent as
// a user-role reminder and replaced when it changes.
//
// DSH models it as a message projection
// (packages/core/agent-loop/src/runtime-context.ts): a snapshot carries named
// sections, the first one opens with "The following information describes your
// current session:", every later one says it replaces the earlier versions, and an
// empty snapshot says the earlier ones no longer apply. The message is recorded with
// source {kind: "runtime-context", form: "snapshot", sections}.
//
// The sections are the facts a model needs to act correctly and cannot read from
// the conversation: where it is working, what the file policy allows, whether
// approval is available, and which checkout and GUI are serving it. They are one
// message rather than one message each, so a change to any of them replaces the
// whole snapshot instead of leaving several half-current reminders in history.

import (
	"encoding/json"
	"regexp"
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

// Section names, in DSH's assembly order.
//
// The first three describe the session's standing policy and are always present.
// The last two describe the deployment the agent runs inside; they are omitted
// when the host was not told them, because a guessed checkout path or GUI URL
// sends the model to a directory or page that may not exist.
const (
	sectionWorkingDirectory = "working-directory:current"
	sectionSandboxPolicy    = "sandbox:policy"
	sectionApprovalPolicy   = "approval:policy"
	sectionHarnessSource    = "harness:source"
	sectionWebSurface       = "app:web-surface"
)

// runtimeSection is one named contribution to the snapshot.
type runtimeSection struct {
	Name string `json:"name"`
	Text string `json:"text"`
}

// runtimeContextInjector publishes the snapshot.
type runtimeContextInjector struct{ runner *Runner }

func (runtimeContextInjector) name() string { return runtimeContextKind }

func (i runtimeContextInjector) produce(in injectInput) ([]injected, error) {
	text, sections, ok, err := i.runner.runtimeContextPayload(in.sess)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, nil
	}
	return []injected{{
		text: text,
		source: map[string]any{
			"kind":     runtimeContextKind,
			"form":     runtimeContextForm,
			"sections": sections,
		},
	}}, nil
}

// runtimeSectionsFor builds the snapshot for a session.
func (r *Runner) runtimeSectionsFor(sess *session.Session) []runtimeSection {
	sections := make([]runtimeSection, 0, 6)
	cwd := ""
	if sess != nil {
		cwd = sess.Cwd()
	}
	if cwd != "" {
		sections = append(sections, runtimeSection{
			Name: sectionWorkingDirectory,
			Text: "Current working directory: " + jsonText(cwd) + ".",
		})
	}
	// A session that recorded its gear is described by that gear; one that has
	// not recorded one yet is described by what its preamble will record, the
	// deployment default, rather than the composed constant a stored default
	// overrides.
	permission := r.DefaultPermission()
	if sess != nil {
		if recorded := session.FoldPermission(sess.Events(session.EventPermissionPreset, session.EventSandboxMode, session.EventApprovalPolicy)); recorded.Recorded {
			permission = recorded
		}
	}
	sections = append(sections,
		runtimeSection{Name: sectionSandboxPolicy, Text: sandboxPolicyText(permission.Sandbox, cwd)},
		runtimeSection{Name: sectionApprovalPolicy, Text: approvalPolicyText(permission.Approval)},
	)
	if !r.cfg.DisableHarnessContext {
		if r.cfg.HarnessSource != "" {
			sections = append(sections, runtimeSection{
				Name: sectionHarnessSource,
				Text: "Current DeepSeek Harness implementation checkout: " + jsonText(r.cfg.HarnessSource) + ".",
			})
		}
		if r.cfg.WebSurfaceURL != "" {
			sections = append(sections, runtimeSection{
				Name: sectionWebSurface,
				Text: "Current DeepSeek Harness Web GUI URL: " + jsonText(r.cfg.WebSurfaceURL) + ".",
			})
		}
	}
	return sections
}

// sandboxPolicyText states what the file policy allows.
//
// The wording is DSH's (packages/sandbox/sandbox-policy/src/index.ts:62): a model
// that reads only "read-only" without the retry guidance refuses work it could
// have done through a tool that reports its own denial.
func sandboxPolicyText(mode, workspaceRoot string) string {
	switch mode {
	case session.SandboxReadOnly:
		return "Current DSH file policy: read-only. Any available operation enforced by the DSH file sandbox " +
			"cannot modify files in the standing mode. Do not refuse a required modification from this policy alone: " +
			"try an available tool normally and follow any denial and escalation guidance it returns."
	case session.SandboxDangerFull:
		return "Current DSH file policy: danger-full-access. " +
			"The DSH file sandbox does not restrict file modifications by available operations."
	default:
		return "Current DSH file policy: workspace-write. Any available operation enforced by the DSH file sandbox " +
			"may modify files under the session workspace: " + jsonText(workspaceRoot) + ". " +
			"Some platform temporary areas may also be writable."
	}
}

// approvalPolicyText states whether approval is available at all.
func approvalPolicyText(policy string) string {
	if policy == session.ApprovalNever {
		return "Approval prompts are disabled in this session: actions that require approval are rejected " +
			"automatically — do not request sandbox escalation (do not set `sandbox_permissions`)."
	}
	return "Approval prompts are enabled in this session: operations that require approval may ask through the " +
		"configured answerers; without an available answerer, the request fails closed."
}

// runtimeContextPayload renders the snapshot that should be sent now, or false when
// the retained one already matches.
func (r *Runner) runtimeContextPayload(sess *session.Session) (string, []runtimeSection, bool, error) {
	state, err := newestOnSurface(sess, runtimeContextKind)
	if err != nil {
		return "", nil, false, err
	}
	text, sections, ok := runtimeContextSnapshot(r.runtimeSectionsFor(sess), state)
	return text, sections, ok, nil
}

// runtimeContextSnapshot is the pure decision: what to send for these sections,
// given the newest snapshot the log already holds.
func runtimeContextSnapshot(sections []runtimeSection, retained retainedState) (string, []runtimeSection, bool) {
	if !retained.found && len(sections) == 0 {
		// Nothing to say and nothing that needs retiring.
		return "", nil, false
	}
	if retained.found && retained.onSurface {
		previous, ok := runtimeSectionsOf(retained.event)
		if ok && sameRuntimeSections(previous, sections) {
			return "", nil, false
		}
	}
	// An empty snapshot is a fact too: the earlier sections no longer apply, and
	// saying nothing would leave the last one looking current. A shadowed snapshot
	// takes the same path, because the model can no longer see what it said.
	if len(sections) == 0 {
		return runtimeContextCleared, []runtimeSection{}, true
	}
	intro := runtimeContextLaterIntro
	if !retained.found {
		intro = runtimeContextFirstIntro
	}
	texts := make([]string, 0, len(sections))
	for _, section := range sections {
		texts = append(texts, section.Text)
	}
	body := escapeSystemReminderTag(strings.Join(texts, "\n\n"))
	return "<system-reminder>\n" + intro + "\n\n" + body + "\n</system-reminder>", sections, true
}

// runtimeSectionsOf reads the section list one durable snapshot recorded.
func runtimeSectionsOf(event session.Event) ([]runtimeSection, bool) {
	source := storedSourceOf(event)
	if source == nil {
		return nil, false
	}
	raw, ok := source["sections"]
	if !ok {
		// A snapshot written before this backend recorded sections: it is a
		// snapshot, but nothing can be compared against it, so the next one is
		// sent as a replacement.
		return nil, false
	}
	encoded, err := json.Marshal(raw)
	if err != nil {
		return nil, false
	}
	var sections []runtimeSection
	if json.Unmarshal(encoded, &sections) != nil {
		return nil, false
	}
	return sections, true
}

// systemReminderClose matches a closing reminder tag in any case and with any
// trailing whitespace, which is what DSH's escape covers
// (packages/core/agent-loop/src/runtime-context.ts:89).
var systemReminderClose = regexp.MustCompile(`(?i)</system-reminder\s*>`)

// escapeSystemReminderTag keeps a section's own text from closing the reminder
// early.
func escapeSystemReminderTag(text string) string {
	return systemReminderClose.ReplaceAllStringFunc(text, func(tag string) string {
		return `<\\` + tag[1:]
	})
}

// jsonText renders a string the way DSH's JSON.stringify does: quoted, with no
// HTML escaping, so a path containing & or < is quoted rather than rewritten.
func jsonText(value string) string {
	var buffer strings.Builder
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(value); err != nil {
		return `""`
	}
	return strings.TrimSuffix(buffer.String(), "\n")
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
