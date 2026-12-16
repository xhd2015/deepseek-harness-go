package agent

// A user can invoke a skill directly, without the model choosing it.
//
// The gesture is a `/name` token in the prompt. DSH recognises it at the pre-step
// boundary, loads that skill and injects its body as durable instructions
// (packages/skill/tool-skill/src/index.ts:198), so the model follows the skill
// without spending a tool call — and without the catalog having to describe it.
//
// Only a direct user message can forge the gesture: no other source's text is
// scanned, which is what keeps a skill's own body from invoking another skill.

import (
	"encoding/json"
	"regexp"

	"github.com/xhd2015/deepseek-harness-go/session"
)

const skillInvocationKind = "skill-invocation"

// skillGesture matches a `/name` token. The shape excludes paths (`/usr/bin`) and
// fractions (`5/8`); the delimiter after the name is checked by the caller,
// because Go's regexp has no lookahead.
var skillGesture = regexp.MustCompile(`(^|\s)/([a-z0-9]+(?:-[a-z0-9]+)*)`)

// skillInvocationInjector publishes user-invoked skill bodies.
type skillInvocationInjector struct{ runner *Runner }

func (skillInvocationInjector) name() string { return skillInvocationKind }

func (i skillInvocationInjector) produce(in injectInput) ([]injected, error) {
	names := invokedSkillNames(in.sess, in.stepStartSeq)
	if len(names) == 0 {
		return nil, nil
	}
	skills := i.runner.skillsFor(in.sess)
	messages := make([]injected, 0, len(names))
	for _, name := range names {
		skill, ok := FindSkill(skills, name)
		if !ok {
			// An unknown name stays plain prose: the gesture was never a claim this
			// boundary recognises.
			continue
		}
		// One message per gesture, each naming its own skill: DSH's listener
		// appends one sourced message per invoked name, and a reader shows the
		// name beside the row it belongs to.
		messages = append(messages, injected{
			text: RenderSkillContent(skill),
			source: map[string]any{
				"kind": skillInvocationKind,
				"name": name,
				"form": "instructions",
			},
		})
	}
	return messages, nil
}

// invokedSkillNames reads the `/name` gestures from this step's direct user input.
func invokedSkillNames(sess *session.Session, stepStartSeq int64) []string {
	if sess == nil {
		return nil
	}
	var names []string
	for _, event := range sess.Events(session.EventUserMessage) {
		if event.Type != session.EventUserMessage || sourceKindOf(event) != "user" {
			continue
		}
		if stepStartSeq > 0 && event.Seq < stepStartSeq {
			continue
		}
		var stored struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		}
		if err := jsonUnmarshalEvent(event, &stored); err != nil {
			continue
		}
		for _, block := range stored.Content {
			if block.Type != "text" {
				continue
			}
			for _, match := range skillGesture.FindAllStringSubmatchIndex(block.Text, -1) {
				if len(match) < 6 {
					continue
				}
				// The token must end at whitespace or the end of the text.
				if match[5] < len(block.Text) {
					next := block.Text[match[5]]
					if next != ' ' && next != '\t' && next != '\n' && next != '\r' {
						continue
					}
				}
				name := block.Text[match[4]:match[5]]
				if name == "" {
					continue
				}
				seen := false
				for _, existing := range names {
					if existing == name {
						seen = true
						break
					}
				}
				if !seen {
					names = append(names, name)
				}
			}
		}
	}
	return names
}

// jsonUnmarshalEvent decodes one event's data.
func jsonUnmarshalEvent(event session.Event, target any) error {
	return json.Unmarshal(event.Data, target)
}
