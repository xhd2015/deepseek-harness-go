package session

import (
	"encoding/json"
	"strings"
)

// The userQuestions projection is what makes an answered-later question visible.
//
// The session page renders its question card from this projection once a call has
// returned, not from the tool call: a call whose ask has already returned is only
// answerable because the projection still lists it as active. A backend that
// records the call and skips this fold therefore looks like it never asked
// anything — the model has stopped, the log holds the question, and the page shows
// no way to answer it.
//
// The fold follows DSH event for event, because a question's *state* is what the
// page keys its behavior on:
//
//   - A call under the timed schema is `open` while nothing has returned for it,
//     `continued` once its result records that the foreground wait expired (the
//     call returned, the questions are still answerable), and leaves the set when
//     an answer batch settles it.
//   - A call under the blocking schema never enters the set. That call does not
//     return before the answer, so there is no answerable state to publish: its
//     card is the live waterfall, and `userQuestions/answer` has nothing to
//     authorize — which is why DSH answers false there.
//
// The schema is read from the logged request header rather than from this
// process's configuration: a session recorded by another build keeps the meaning
// it was recorded under.

// QuestionProjectionKey is the projection name the page reads.
const QuestionProjectionKey = "userQuestions"

// askUserQuestionName is the tool whose calls this projection tracks.
const askUserQuestionName = "ask_user_question"

// timedWaitParameter is the model-facing parameter only the timed schema
// declares. Its presence in the logged header is what tells the fold that the
// calls which follow can be continued past a timeout.
const timedWaitParameter = "timeout"

// toolOutcomeUnknown is DSH's error code for a call the process never finished.
// Such a call stays answerable for the same reason a timed-out one does: the
// question was asked and no answer batch was ever recorded for it.
const toolOutcomeUnknown = "TOOL_OUTCOME_UNKNOWN"

// userQuestionsProjection folds the session's events into the page's view.
//
// A timed question becomes active the moment its call is recorded, moves to
// "continued" when its result says the foreground wait expired, and settles on the
// answer batch. A refused or cancelled call is dropped instead: a question the
// tool never asked is not answerable.
type questionsFold struct {
	order   []string
	pending map[string]map[string]any
	settled []any
	timed   bool
}

func newQuestionsFold() questionsFold {
	return questionsFold{pending: make(map[string]map[string]any), settled: make([]any, 0, 2)}
}

func userQuestionsProjection(events []Event) map[string]any {
	fold := newQuestionsFold()
	for _, event := range events {
		fold.apply(event)
	}
	return fold.value()
}

func (q *questionsFold) apply(event Event) {
	switch event.Type {
	case EventRequestHeader:
		// The header records the exact schema list the model saw, so a header
		// without the timed parameter describes calls that block instead.
		q.timed = headerDeclaresTimedAsk(event.Data)
	case EventToolCall:
		if !q.timed {
			// The blocking call does not return before the answer, so there is
			// no answerable projection state to publish for it.
			return
		}
		var call struct {
			CallID    string `json:"callId"`
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		}
		if json.Unmarshal(event.Data, &call) != nil || call.Name != askUserQuestionName || call.CallID == "" {
			return
		}
		questions := questionItemsOf(call.Arguments)
		if len(questions) == 0 {
			// Unreadable arguments never reached the tool; there is no card.
			return
		}
		if _, exists := q.pending[call.CallID]; !exists {
			q.order = append(q.order, call.CallID)
		}
		q.pending[call.CallID] = map[string]any{
			"callId":    call.CallID,
			"questions": questions,
			// The call is in flight: an answer submitted now still reaches it.
			"state": "open",
		}
	case EventToolResult:
		var result struct {
			Message struct {
				ToolCallID string      `json:"toolCallId"`
				IsError    bool        `json:"isError"`
				Content    []textBlock `json:"content"`
			} `json:"message"`
			Error *struct {
				Code string `json:"code"`
			} `json:"error"`
		}
		if json.Unmarshal(event.Data, &result) != nil {
			return
		}
		callID := result.Message.ToolCallID
		item, tracked := q.pending[callID]
		if !tracked {
			return
		}
		code := ""
		if result.Error != nil {
			code = result.Error.Code
		}
		// A pending result is not an answer: the foreground wait expired (or the
		// process died before finishing the call), and the questions stay
		// answerable through `userQuestions/answer`.
		if declaresPendingResult(result.Message.Content) || code == toolOutcomeUnknown {
			item["state"] = "continued"
			return
		}
		// A refused or cancelled question disappears: no answer batch was ever
		// recorded, so there is nothing to settle and nothing to answer.
		if result.Message.IsError || result.Error != nil {
			delete(q.pending, callID)
			q.order = removeID(q.order, callID)
			return
		}
		answers, ok := answerBatchOf(result.Message.Content)
		if !ok {
			// A successful result that carries no batch (the tool reported text
			// instead) leaves nothing to settle.
			delete(q.pending, callID)
			q.order = removeID(q.order, callID)
			return
		}
		q.settled = append(q.settled, map[string]any{"callId": callID, "answers": answers})
		delete(q.pending, callID)
		q.order = removeID(q.order, callID)
	case EventUserMessage:
		var message struct {
			Source struct {
				Kind   string `json:"kind"`
				CallID string `json:"callId"`
			} `json:"source"`
			Content []textBlock `json:"content"`
		}
		if json.Unmarshal(event.Data, &message) != nil ||
			message.Source.Kind != "user-question-reply" || message.Source.CallID == "" {
			return
		}
		callID := message.Source.CallID
		if _, tracked := q.pending[callID]; !tracked {
			// A reply to a question this session no longer holds changes
			// nothing, which is what keeps a duplicated reply harmless.
			return
		}
		q.settled = append(q.settled, map[string]any{
			"callId":  callID,
			"answers": answersOf(message.Content),
		})
		delete(q.pending, callID)
		q.order = removeID(q.order, callID)
	}
}

func (q *questionsFold) value() map[string]any {
	active := make([]any, 0, 2)
	for _, callID := range q.order {
		if item, ok := q.pending[callID]; ok {
			active = append(active, item)
		}
	}
	return map[string]any{"active": active, "settled": q.settled}
}

// textBlock is one content block of a recorded message.
type textBlock struct {
	Text string `json:"text"`
}

// headerDeclaresTimedAsk reports whether one logged request header listed the
// timed `ask_user_question` schema.
//
// The parameter list is the signal because the tool name is the same in both
// schemas: only the timed one declares a wait duration.
func headerDeclaresTimedAsk(data json.RawMessage) bool {
	var record struct {
		Header struct {
			Tools []struct {
				Name       string `json:"name"`
				Parameters struct {
					Properties map[string]json.RawMessage `json:"properties"`
				} `json:"parameters"`
			} `json:"tools"`
		} `json:"header"`
	}
	if json.Unmarshal(data, &record) != nil {
		return false
	}
	for _, tool := range record.Header.Tools {
		if tool.Name != askUserQuestionName {
			continue
		}
		if _, ok := tool.Parameters.Properties[timedWaitParameter]; ok {
			return true
		}
	}
	return false
}

// declaresPendingResult reports whether one tool result carries the pending marker
// the timed schema returns when its foreground wait expired.
func declaresPendingResult(content []textBlock) bool {
	for _, block := range content {
		var payload struct {
			Pending bool `json:"pending"`
		}
		if json.Unmarshal([]byte(block.Text), &payload) == nil && payload.Pending {
			return true
		}
	}
	return false
}

// answerBatchOf reads one tool result's answer batch, reporting whether the result
// carried one at all.
//
// The distinction matters: an empty batch is a real answer (every question
// skipped), while no batch means the result was not an answer.
func answerBatchOf(content []textBlock) ([]any, bool) {
	for _, block := range content {
		var payload struct {
			Answers []struct {
				ID       string   `json:"id"`
				Selected []string `json:"selected"`
				Custom   string   `json:"custom"`
			} `json:"answers"`
		}
		if json.Unmarshal([]byte(block.Text), &payload) != nil || payload.Answers == nil {
			continue
		}
		return answerEntries(payload.Answers), true
	}
	return nil, false
}

// questionItemsOf reads the questions out of a call's arguments in the page's
// vocabulary, which spells the multi-select flag differently from the model.
func questionItemsOf(arguments string) []any {
	var args struct {
		Questions []struct {
			ID       string `json:"id"`
			Question string `json:"question"`
			Header   string `json:"header"`
			Options  []struct {
				Label       string `json:"label"`
				Description string `json:"description"`
			} `json:"options"`
			MultiSelect bool `json:"multi_select"`
		} `json:"questions"`
	}
	if json.Unmarshal([]byte(arguments), &args) != nil {
		return nil
	}
	items := make([]any, 0, len(args.Questions))
	for _, question := range args.Questions {
		if strings.TrimSpace(question.ID) == "" || strings.TrimSpace(question.Question) == "" {
			continue
		}
		item := map[string]any{
			"id":       question.ID,
			"question": question.Question,
		}
		if question.Header != "" {
			item["header"] = question.Header
		}
		if len(question.Options) > 0 {
			options := make([]any, 0, len(question.Options))
			for _, option := range question.Options {
				entry := map[string]any{"label": option.Label}
				if option.Description != "" {
					entry["description"] = option.Description
				}
				options = append(options, entry)
			}
			item["options"] = options
		}
		if question.MultiSelect {
			item["multiSelect"] = true
		}
		items = append(items, item)
	}
	return items
}

// answersOf reads the answer batch out of a recorded reply.
func answersOf(content []textBlock) []any {
	for _, block := range content {
		var payload struct {
			Answers []struct {
				ID       string   `json:"id"`
				Selected []string `json:"selected"`
				Custom   string   `json:"custom"`
			} `json:"answers"`
		}
		if json.Unmarshal([]byte(block.Text), &payload) != nil {
			continue
		}
		return answerEntries(payload.Answers)
	}
	return []any{}
}

// answerEntries renders one answer batch in the page's vocabulary.
func answerEntries(answers []struct {
	ID       string   `json:"id"`
	Selected []string `json:"selected"`
	Custom   string   `json:"custom"`
}) []any {
	entries := make([]any, 0, len(answers))
	for _, answer := range answers {
		entry := map[string]any{"id": answer.ID, "selected": answer.Selected}
		if entry["selected"] == nil {
			entry["selected"] = []string{}
		}
		if answer.Custom != "" {
			entry["custom"] = answer.Custom
		}
		entries = append(entries, entry)
	}
	return entries
}

// removeID drops one id from a slice, preserving the rest.
func removeID(ids []string, target string) []string {
	for i, id := range ids {
		if id != target {
			continue
		}
		return append(ids[:i:i], ids[i+1:]...)
	}
	return ids
}
