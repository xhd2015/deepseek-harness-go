package session

import (
	"encoding/json"
	"testing"
)

// appendTimedHeader appends the request header the timed schema is logged under.
//
// The projection decides from this row whether a call can be continued past a
// timeout, so a test that wants the answerable state must record it — exactly as a
// real turn does before the model is asked.
func appendTimedHeader(t *testing.T, opened *Session) {
	t.Helper()
	appendHeaderWithTimedAsk(t, opened, true)
}

// appendBlockingHeader appends the header of the blocking (legacy) schema.
func appendBlockingHeader(t *testing.T, opened *Session) {
	t.Helper()
	appendHeaderWithTimedAsk(t, opened, false)
}

func appendHeaderWithTimedAsk(t *testing.T, opened *Session, timed bool) {
	t.Helper()
	properties := map[string]any{
		"questions": map[string]any{"type": "array"},
	}
	if timed {
		properties["timeout"] = map[string]any{"type": "integer"}
	}
	if _, err := opened.Append(EventRequestHeader, map[string]any{
		"header": map[string]any{
			"config": map[string]any{"provider": "p", "model": "m"},
			"tools": []any{map[string]any{
				"name":        askUserQuestionName,
				"description": "ask",
				"parameters":  map[string]any{"type": "object", "properties": properties},
			}},
		},
		"reason": "initial",
	}); err != nil {
		t.Fatalf("append request header: %v", err)
	}
}

// appendQuestionCall appends one ask_user_question call and returns its event.
func appendQuestionCall(t *testing.T, opened *Session, callID, arguments string) Event {
	t.Helper()
	event, err := opened.Append(EventToolCall, map[string]any{
		"turn": 1, "step": 1, "callId": callID, "name": askUserQuestionName, "arguments": arguments,
	})
	if err != nil {
		t.Fatalf("append tool call: %v", err)
	}
	return event
}

// appendQuestionResult appends one result carrying the given text payload.
func appendQuestionResult(t *testing.T, opened *Session, callID, text string, isError bool) {
	t.Helper()
	if _, err := opened.Append(EventToolResult, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"id": NewID(), "role": "tool", "toolCallId": callID,
			"content": []any{map[string]any{"type": "text", "text": text}},
			"isError": isError,
		},
	}); err != nil {
		t.Fatalf("append tool result: %v", err)
	}
}

// userQuestionsOf reads the projection face out of a baseline.
func userQuestionsOf(t *testing.T, values map[string]any) (active, settled []any) {
	t.Helper()
	raw, ok := values[QuestionProjectionKey]
	if !ok {
		t.Fatal("the baseline has no userQuestions projection")
	}
	face, ok := raw.(map[string]any)
	if !ok {
		t.Fatalf("projection is %T, want an object", raw)
	}
	active, _ = face["active"].([]any)
	settled, _ = face["settled"].([]any)
	return active, settled
}

// TestTimedQuestionIsOpenWhileItsCallIsInFlight pins the state an answer can still
// reach the call under: the card is answerable, and the call has not returned yet.
func TestTimedQuestionIsOpenWhileItsCallIsInFlight(t *testing.T) {
	opened := newProjectionSession(t)
	appendTimedHeader(t, opened)
	arguments := `{"questions":[{"id":"color","question":"Which color?","header":"Pick one",` +
		`"options":[{"label":"Blue","description":"calm"},{"label":"Green"}],"multi_select":true}]}`
	appendQuestionCall(t, opened, "call-1", arguments)

	active, settled := userQuestionsOf(t, Baseline(opened.Header(), opened.Events()).Values)
	if len(settled) != 0 {
		t.Fatalf("nothing was answered, yet %d questions are settled", len(settled))
	}
	if len(active) != 1 {
		t.Fatalf("active = %v, want the one open question", active)
	}
	item := active[0].(map[string]any)
	if item["callId"] != "call-1" {
		t.Fatalf("callId = %v", item["callId"])
	}
	if item["state"] != "open" {
		t.Fatalf("state = %v, want open", item["state"])
	}
	questions := item["questions"].([]any)
	if len(questions) != 1 {
		t.Fatalf("questions = %v", questions)
	}
	question := questions[0].(map[string]any)
	if question["id"] != "color" || question["question"] != "Which color?" || question["header"] != "Pick one" {
		t.Fatalf("question = %v", question)
	}
	if question["multiSelect"] != true {
		t.Fatalf("multiSelect was not carried over: %v", question)
	}
	options := question["options"].([]any)
	if len(options) != 2 {
		t.Fatalf("options = %v", options)
	}
	if first := options[0].(map[string]any); first["label"] != "Blue" || first["description"] != "calm" {
		t.Fatalf("first option = %v", first)
	}
}

// TestTimedOutQuestionStaysAnswerable is why the card exists at all.
//
// The page renders the question from this projection once the call has returned, so
// a timeout that drops the question would leave the user nothing to answer — the
// model has been told the questions are pending and the page looks empty.
func TestTimedOutQuestionStaysAnswerable(t *testing.T) {
	opened := newProjectionSession(t)
	appendTimedHeader(t, opened)
	appendQuestionCall(t, opened, "call-1", `{"questions":[{"id":"color","question":"Which color?"}]}`)
	appendQuestionResult(t, opened, "call-1",
		`{"pending":true,"callId":"call-1","message":"No answer batch arrived before the timeout."}`, false)

	active, settled := userQuestionsOf(t, Baseline(opened.Header(), opened.Events()).Values)
	if len(settled) != 0 {
		t.Fatalf("a pending result settled a question: %v", settled)
	}
	if len(active) != 1 {
		t.Fatalf("active = %v, want the timed-out question still answerable", active)
	}
	if state := active[0].(map[string]any)["state"]; state != "continued" {
		t.Fatalf("state = %v, want continued", state)
	}
}

// TestQuestionReplySettlesIt proves the answer moves the question out of the
// answerable set and keeps what the user chose.
func TestQuestionReplySettlesIt(t *testing.T) {
	opened := newProjectionSession(t)
	appendTimedHeader(t, opened)
	appendQuestionCall(t, opened, "call-1", `{"questions":[{"id":"color","question":"Which color?"}]}`)
	appendQuestionResult(t, opened, "call-1", `{"pending":true,"callId":"call-1"}`, false)

	payload, _ := json.Marshal(map[string]any{
		"answers": []map[string]any{{"id": "color", "selected": []string{"Blue"}, "custom": "and notes"}},
	})
	if _, err := opened.AppendSurface(EventUserMessage, map[string]any{
		"role":    "user",
		"id":      NewID(),
		"content": []any{map[string]any{"type": "text", "text": string(payload)}},
		"source":  map[string]any{"kind": "user-question-reply", "callId": "call-1", "outcome": "answered"},
	}); err != nil {
		t.Fatalf("append reply: %v", err)
	}

	active, settled := userQuestionsOf(t, Baseline(opened.Header(), opened.Events()).Values)
	if len(active) != 0 {
		t.Fatalf("the answered question is still active: %v", active)
	}
	if len(settled) != 1 {
		t.Fatalf("settled = %v, want one", settled)
	}
	entry := settled[0].(map[string]any)
	if entry["callId"] != "call-1" {
		t.Fatalf("settled callId = %v", entry["callId"])
	}
	answers := entry["answers"].([]any)
	if len(answers) != 1 {
		t.Fatalf("answers = %v", answers)
	}
	answer := answers[0].(map[string]any)
	if answer["id"] != "color" || answer["custom"] != "and notes" {
		t.Fatalf("answer = %v", answer)
	}
}

// TestAnsweredInWindowSettlesFromTheResult covers the other settlement path: an
// answer that arrived inside the window comes back as the call's own result.
func TestAnsweredInWindowSettlesFromTheResult(t *testing.T) {
	opened := newProjectionSession(t)
	appendTimedHeader(t, opened)
	appendQuestionCall(t, opened, "call-1", `{"questions":[{"id":"color","question":"Which color?"}]}`)
	appendQuestionResult(t, opened, "call-1", `{"answers":[{"id":"color","selected":["Green"]}]}`, false)

	active, settled := userQuestionsOf(t, Baseline(opened.Header(), opened.Events()).Values)
	if len(active) != 0 {
		t.Fatalf("an answered question is still active: %v", active)
	}
	if len(settled) != 1 {
		t.Fatalf("settled = %v, want one", settled)
	}
	entry := settled[0].(map[string]any)
	answers := entry["answers"].([]any)
	if len(answers) != 1 || answers[0].(map[string]any)["id"] != "color" {
		t.Fatalf("answers = %v", answers)
	}
}

// TestBlockingQuestionPublishesNothing keeps the blocking schema's card out of the
// projection: its call does not return before the answer, so there is no answerable
// state to publish and `userQuestions/answer` must have nothing to authorize.
func TestBlockingQuestionPublishesNothing(t *testing.T) {
	opened := newProjectionSession(t)
	appendBlockingHeader(t, opened)
	appendQuestionCall(t, opened, "call-1", `{"questions":[{"id":"color","question":"Which color?"}]}`)
	appendQuestionResult(t, opened, "call-1", `{"asked":true,"callId":"call-1"}`, false)

	active, settled := userQuestionsOf(t, Baseline(opened.Header(), opened.Events()).Values)
	if len(active) != 0 || len(settled) != 0 {
		t.Fatalf("the blocking schema published question state: active=%v settled=%v", active, settled)
	}
}

// TestFailedQuestionIsNotAnswerable keeps a refusal from leaving a card behind.
func TestFailedQuestionIsNotAnswerable(t *testing.T) {
	opened := newProjectionSession(t)
	appendTimedHeader(t, opened)
	appendQuestionCall(t, opened, "call-1", `{"questions":[{"id":"color","question":"Which color?"}]}`)
	appendQuestionResult(t, opened, "call-1", "ask_user_question needs an open session", true)

	active, settled := userQuestionsOf(t, Baseline(opened.Header(), opened.Events()).Values)
	if len(active) != 0 || len(settled) != 0 {
		t.Fatalf("a refused question left state behind: active=%v settled=%v", active, settled)
	}
}

// TestNoQuestionFoldsToAnEmptyView keeps the face present and empty.
func TestNoQuestionFoldsToAnEmptyView(t *testing.T) {
	opened := newProjectionSession(t)
	active, settled := userQuestionsOf(t, Baseline(opened.Header(), opened.Events()).Values)
	if len(active) != 0 || len(settled) != 0 {
		t.Fatalf("active=%v settled=%v, want empty", active, settled)
	}
}

// newProjectionSession creates an empty session whose projections a test can fold.
func newProjectionSession(t *testing.T) *Session {
	t.Helper()
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	return opened
}
