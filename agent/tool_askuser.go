package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"time"
)

// askUserQuestionToolName is the DSH tool name. The page keys its question card on
// it, so the spelling is part of the wire contract, not a preference.
const askUserQuestionToolName = "ask_user_question"

// askUserQuestionDescription is the DSH wording, verbatim.
//
// It carries the skip semantics and nothing else: no wait, no timeout, no
// "pending". Those belong to the opt-in timed variant DSH keeps in a separate
// package for deployments that want a foreground window, and advertising them
// here would tell the model about a contract this backend does not implement.
const askUserQuestionDescription = "Ask the user a concise question when you need confirmation, a choice, or missing information before proceeding. " +
	"An answer item with empty selected and no custom means the user skipped that question: continue without it, do not ask it again, and do not treat the skip as permission."

// skippedAnswerGuidance is the sentence both schemas share about a skipped answer.
const skippedAnswerGuidance = "An answer item with empty selected and no custom means the user skipped that question: " +
	"continue without it, do not ask it again, and do not treat the skip as permission."

// askUserQuestionTimedDescription is DSH's timed wording, verbatim: it carries the
// pending sentence, which a deployment that can time out must advertise.
const askUserQuestionTimedDescription = "Ask brief, direct, self-contained questions about missing information, preferences, or decisions. " +
	"Use user-facing terms; assume no knowledge of background work or internal names. " +
	"Use distinct stable question IDs. " + skippedAnswerGuidance + " " +
	"A pending result instead means no answer batch arrived before the timeout and the user can still answer."

// questionTimeoutParameter is the model-facing wait, in seconds.
//
// Its presence in the logged request header is what tells the `userQuestions`
// projection that calls can be continued past a timeout, so the name is part of the
// record's meaning, not an implementation detail.
const questionTimeoutParameter = "timeout"

// defaultQuestionTimeout is DSH's default foreground window: 120 seconds.
const defaultQuestionTimeout = 120 * time.Second

// maxQuestionTimeoutSeconds is the largest wait DSH accepts, the platform timer cap.
const maxQuestionTimeoutSeconds = 2_147_483

// askUserQuestionParameters is the DSH schema, field for field.
//
// Every name here is read by the page: `id` pairs an answer with its question,
// `multi_select` decides whether the card allows more than one pick, and an
// option's `description` is the sentence under its label. There is deliberately no
// `timeout`: the standard web schema has none, and a parameter that exists only
// here would make this tool differ from the one the model is calibrated on.
func askUserQuestionParameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"questions": map[string]any{
				"type":        "array",
				"description": "Questions to ask the user before continuing.",
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": true,
					"properties": map[string]any{
						"id": map[string]any{
							"type":        "string",
							"description": "Stable id for this question; echoed in the answer.",
						},
						"question": map[string]any{
							"type":        "string",
							"description": "The specific question to ask the user.",
						},
						"header": map[string]any{
							"type":        "string",
							"description": `Optional short heading for the question, such as "Confirm" or "Choose Mode".`,
						},
						"options": map[string]any{
							"type":        "array",
							"description": `Optional choices to show the user. If you recommend one, put it first and append "(Recommended)" to that label.`,
							"items": map[string]any{
								"type":                 "object",
								"additionalProperties": true,
								"properties": map[string]any{
									"label": map[string]any{
										"type":        "string",
										"description": "Short user-facing option label.",
									},
									"description": map[string]any{
										"type":        "string",
										"description": "One sentence explaining the tradeoff or impact.",
									},
								},
								"required": []string{"label"},
							},
						},
						"multi_select": map[string]any{
							"type":        "boolean",
							"description": "Whether the user may select more than one option. Defaults to false.",
						},
					},
					"required": []string{"id", "question"},
				},
			},
		},
		"required": []string{"questions"},
	}
}

// askUserQuestion asks the page and turns the reply into the tool result.
//
// Which schema is in force is the deployment's choice and DSH keeps both: under the
// blocking schema the call waits for the answer, and the answers ARE the result;
// under the timed schema it waits a foreground window, then returns a pending
// result and lets the turn continue, leaving the questions answerable through
// `userQuestions/answer`. The pending window is what lets a person take minutes
// without holding a turn open, and the blocking form is what a deployment that
// wants a hard stop chooses.
func (e *ToolExecutor) askUserQuestion(ctx context.Context, inv ToolInvocation, args map[string]any) ToolOutcome {
	// ctx is not consulted here, but it is what the wait observes: a graceful
	// shutdown cancels the turn and askQuestion seals the wait as a handoff, which
	// comes back as errQuestionHandoff below. A user cancel still lands as an
	// ordinary cancelled reply.
	items, err := decodeQuestions(args)
	if err != nil {
		return ToolOutcome{Text: err.Error(), IsError: true}
	}
	if inv.SessionID == "" {
		// Without a session there is no card to put the question on and no call to
		// key an answer by.
		return ToolOutcome{Text: "ask_user_question needs an open session", IsError: true}
	}
	callID := strings.TrimSpace(inv.CallID)
	if callID == "" {
		return ToolOutcome{Text: "ask_user_question needs a tool call id", IsError: true}
	}
	if e.askQuestion == nil {
		return ToolOutcome{Text: "ask_user_question needs a page that can show questions", IsError: true}
	}
	timed := e.questionMode == QuestionModeTimed
	timeout := time.Duration(-1)
	if timed {
		timeout = e.questionTimeout
		if timeout <= 0 {
			timeout = defaultQuestionTimeout
		}
		if raw, ok := args[questionTimeoutParameter]; ok {
			parsed, parseErr := questionTimeoutOf(raw)
			if parseErr != nil {
				return ToolOutcome{Text: parseErr.Error(), IsError: true}
			}
			if parsed < 0 {
				// -1 asks for an answer, with no window at all.
				timeout = -1
			} else {
				timeout = time.Duration(parsed) * time.Second
			}
		}
	}
	reply, askErr := e.askQuestion(inv, items, timed, timeout)
	if askErr != nil {
		if errors.Is(askErr, errQuestionHandoff) {
			// A handoff is not a failure. Recording an error result here would end
			// the question on disk, and the next process could never restore the
			// wait it was supposed to inherit.
			return ToolOutcome{Handoff: true}
		}
		return ToolOutcome{Text: askErr.Error(), IsError: true}
	}
	switch reply.Kind {
	case QuestionAnswered:
		return ToolOutcome{Text: QuestionAnswerText(reply)}
	case QuestionTimedOut:
		return ToolOutcome{Text: PendingQuestionText(callID)}
	case QuestionInterrupted:
		// Not an error: the question ended because the person said something else,
		// and the model should read the message rather than treat this as a refusal.
		return ToolOutcome{Text: YieldNotice(yieldSettled, "")}
	case QuestionCancelled:
		return ToolOutcome{Text: "the user cancelled ask_user_question", IsError: true}
	case QuestionAborted:
		return ToolOutcome{Text: "ask_user_question was aborted before the user answered", IsError: true}
	default:
		return ToolOutcome{Text: "ask_user_question ended without an answer", IsError: true}
	}
}

// questionTimeoutOf reads the timed schema's wait, in whole seconds.
//
// The value is validated the way DSH validates it: -1 or a positive integer that
// fits a platform timer. A fractional or negative-other value is a model error, not
// a reason to guess a window.
func questionTimeoutOf(raw any) (int, error) {
	switch value := raw.(type) {
	case float64:
		if value != math.Trunc(value) {
			return 0, fmt.Errorf("timeout must be a whole number of seconds")
		}
		seconds := int(value)
		if seconds != -1 && (seconds < 1 || seconds > maxQuestionTimeoutSeconds) {
			return 0, fmt.Errorf("timeout must be -1 or a positive integer up to %d seconds", maxQuestionTimeoutSeconds)
		}
		return seconds, nil
	case int:
		if value != -1 && (value < 1 || value > maxQuestionTimeoutSeconds) {
			return 0, fmt.Errorf("timeout must be -1 or a positive integer up to %d seconds", maxQuestionTimeoutSeconds)
		}
		return value, nil
	default:
		return 0, fmt.Errorf("timeout must be a whole number of seconds")
	}
}

// decodeQuestions reads the model's questions into the shape the card renders.
//
// A question without options is still a question: the user answers it in the
// free-text field. A deployment that must not ask at all disables the tool
// instead of making it reject calls.
func decodeQuestions(args map[string]any) ([]QuestionItem, error) {
	raw, ok := args["questions"]
	if !ok {
		return nil, fmt.Errorf("questions is required")
	}
	encoded, err := json.Marshal(raw)
	if err != nil {
		return nil, fmt.Errorf("questions: %w", err)
	}
	var items []QuestionItem
	if err := json.Unmarshal(encoded, &items); err != nil {
		return nil, fmt.Errorf("questions: %w", err)
	}
	if len(items) == 0 {
		return nil, fmt.Errorf("at least one question is required")
	}
	seen := make(map[string]bool, len(items))
	for i := range items {
		items[i].ID = strings.TrimSpace(items[i].ID)
		items[i].Question = strings.TrimSpace(items[i].Question)
		if items[i].ID == "" {
			return nil, fmt.Errorf("questions[%d] has no id", i)
		}
		if items[i].Question == "" {
			return nil, fmt.Errorf("questions[%d] has no question text", i)
		}
		if seen[items[i].ID] {
			// Duplicate ids would make the answer ambiguous: the model could not
			// tell which answer belongs to which question.
			return nil, fmt.Errorf("questions[%d] repeats the id %q", i, items[i].ID)
		}
		seen[items[i].ID] = true
	}
	return items, nil
}

// askUserQuestionDescription picks the wording of the schema in force.
//
// Only the timed schema advertises the pending form: telling the model about a
// result a blocking deployment can never return would train it to expect one.
func (e *ToolExecutor) askUserQuestionDescription() string {
	if e != nil && e.questionMode == QuestionModeTimed {
		return askUserQuestionTimedDescription
	}
	return askUserQuestionDescription
}

// askUserQuestionParameters is the schema in force, field for field from DSH.
//
// The timed schema adds `timeout` and nothing else, which is why the projection can
// tell the two apart from the logged header alone.
func (e *ToolExecutor) askUserQuestionParameters() map[string]any {
	parameters := askUserQuestionParameters()
	if e == nil || e.questionMode != QuestionModeTimed {
		return parameters
	}
	timeout := e.questionTimeout
	if timeout <= 0 {
		timeout = defaultQuestionTimeout
	}
	properties := parameters["properties"].(map[string]any)
	properties[questionTimeoutParameter] = map[string]any{
		"type": "integer",
		"description": fmt.Sprintf("Wait seconds for the entire batch (default %d); omit unless the user specifies a duration. "+
			"Use -1 only when an answer is required before proceeding.", int(timeout.Seconds())),
	}
	return parameters
}

// SetQuestionMode selects the model-facing schema and the timed default window.
//
// An empty mode keeps DSH's default, the blocking schema, so a deployment that
// configures nothing behaves like DSH configured with nothing.
func (e *ToolExecutor) SetQuestionMode(mode string, timeout time.Duration) {
	if e == nil {
		return
	}
	e.questionMode = NormalizeQuestionMode(string(mode))
	e.questionTimeout = timeout
	if e.questionTimeout <= 0 {
		e.questionTimeout = defaultQuestionTimeout
	}
}
