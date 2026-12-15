package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

// timeoutSecond is one second, named so the deadline assertions read as budgets
// rather than magic numbers.
const timeoutSecond = time.Second

// askQuestionExecutor builds an executor whose ask hook answers with reply.
func askQuestionExecutor(t *testing.T, mode string, reply QuestionReply) *ToolExecutor {
	t.Helper()
	executor := NewToolExecutor(t.TempDir())
	executor.SetQuestionMode(mode, 0)
	executor.askQuestion = func(inv ToolInvocation, items []QuestionItem, timed bool, timeout time.Duration) (QuestionReply, error) {
		return reply, nil
	}
	return executor
}

// TestBlockingAskReturnsTheAnswersAsTheResult is DSH's default contract: the call
// waits, and the batch it returns IS the tool result — not a "recorded" notice.
func TestBlockingAskReturnsTheAnswersAsTheResult(t *testing.T) {
	executor := askQuestionExecutor(t, "", QuestionReply{
		Kind:    QuestionAnswered,
		Answers: []QuestionAnswer{{ID: "q1", Selected: []string{"embed"}}, {ID: "q2", Custom: "typed"}},
	})
	outcome := executor.ExecuteOutcome(context.Background(), ToolInvocation{
		SessionID: "session-blocking",
		CallID:    "call-blocking",
		Name:      askUserQuestionToolName,
		Arguments: `{"questions":[{"id":"q1","question":"Which mode?"},{"id":"q2","question":"Anything else?"}]}`,
	})
	if outcome.IsError {
		t.Fatalf("asking failed: %s", outcome.Text)
	}
	var answered struct {
		Answers []struct {
			ID       string   `json:"id"`
			Selected []string `json:"selected"`
			Custom   string   `json:"custom"`
		} `json:"answers"`
	}
	if err := json.Unmarshal([]byte(outcome.Text), &answered); err != nil {
		t.Fatalf("decode %q: %v", outcome.Text, err)
	}
	if len(answered.Answers) != 2 || answered.Answers[0].ID != "q1" {
		t.Fatalf("answers = %+v", answered.Answers)
	}
	// A skipped question keeps an empty array rather than a missing field.
	if answered.Answers[0].Selected == nil {
		t.Fatalf("selected = nil, want an empty array: %s", outcome.Text)
	}
	if answered.Answers[1].Custom != "typed" {
		t.Fatalf("custom = %q", answered.Answers[1].Custom)
	}
}

// TestTimedAskReturnsThePendingResult is the timed schema's other ending: the window
// closed, so the model is told the questions are pending rather than answered.
func TestTimedAskReturnsThePendingResult(t *testing.T) {
	executor := askQuestionExecutor(t, "timed", QuestionReply{Kind: QuestionTimedOut})
	outcome := executor.ExecuteOutcome(context.Background(), ToolInvocation{
		SessionID: "session-timed",
		CallID:    "call-timed",
		Name:      askUserQuestionToolName,
		Arguments: `{"questions":[{"id":"q1","question":"Which mode?"}]}`,
	})
	if outcome.IsError {
		t.Fatalf("a timed-out ask was reported as a failure: %s", outcome.Text)
	}
	var pending struct {
		Pending bool   `json:"pending"`
		CallID  string `json:"callId"`
		Message string `json:"message"`
	}
	if err := json.Unmarshal([]byte(outcome.Text), &pending); err != nil {
		t.Fatalf("decode %q: %v", outcome.Text, err)
	}
	if !pending.Pending || pending.CallID != "call-timed" {
		t.Fatalf("pending = %+v", pending)
	}
	if !strings.Contains(pending.Message, "pending, not a skipped answer") {
		t.Fatalf("message = %q", pending.Message)
	}
}

// TestAskWithoutAPageFailsClosed keeps a deployment that cannot show questions from
// waiting out a window nobody is watching.
func TestAskWithoutAPageFailsClosed(t *testing.T) {
	executor := NewToolExecutor(t.TempDir())
	executor.SetQuestionMode("", 0)
	outcome := executor.ExecuteOutcome(context.Background(), ToolInvocation{
		SessionID: "session-nopage",
		CallID:    "call-nopage",
		Name:      askUserQuestionToolName,
		Arguments: `{"questions":[{"id":"q1","question":"Which mode?"}]}`,
	})
	if !outcome.IsError {
		t.Fatalf("a deployment with no page accepted an ask: %s", outcome.Text)
	}
}

// TestQuestionSchemasDifferOnlyByTheWait pins the two model-facing schemas.
//
// The projection reads `timeout` out of the logged header to tell a timed call from
// a blocking one, so the parameter's presence is part of the record's meaning.
func TestQuestionSchemasDifferOnlyByTheWait(t *testing.T) {
	blocking := NewToolExecutor(t.TempDir())
	timed := NewToolExecutor(t.TempDir())
	timed.SetQuestionMode("timed", 90*time.Second)

	blockingDef := findToolDef(t, blocking, askUserQuestionToolName)
	timedDef := findToolDef(t, timed, askUserQuestionToolName)
	if strings.Contains(blockingDef.Description, "pending result") {
		t.Fatalf("the blocking schema advertises a pending result: %s", blockingDef.Description)
	}
	if !strings.Contains(timedDef.Description, "pending result") {
		t.Fatalf("the timed schema does not advertise its pending result: %s", timedDef.Description)
	}
	if _, ok := blockingProperties(t, blockingDef)["timeout"]; ok {
		t.Fatal("the blocking schema declares a wait")
	}
	timeout, ok := blockingProperties(t, timedDef)["timeout"].(map[string]any)
	if !ok {
		t.Fatal("the timed schema declares no wait")
	}
	if !strings.Contains(timeout["description"].(string), "default 90") {
		t.Fatalf("the wait description does not name the configured default: %v", timeout)
	}
	// Every other parameter is shared: the wait is the only difference.
	blockingQuestions := blockingProperties(t, blockingDef)["questions"]
	timedQuestions := blockingProperties(t, timedDef)["questions"]
	blockingJSON, _ := json.Marshal(blockingQuestions)
	timedJSON, _ := json.Marshal(timedQuestions)
	if string(blockingJSON) != string(timedJSON) {
		t.Fatalf("the question schema drifted between modes\n blocking: %s\n timed: %s", blockingJSON, timedJSON)
	}
}

// findToolDef returns one tool definition from an executor's catalog.
func findToolDef(t *testing.T, executor *ToolExecutor, name string) struct {
	Name        string
	Description string
	Parameters  map[string]any
} {
	t.Helper()
	for _, def := range executor.Definitions() {
		if def.Name != name {
			continue
		}
		return struct {
			Name        string
			Description string
			Parameters  map[string]any
		}{Name: def.Name, Description: def.Description, Parameters: def.Parameters}
	}
	t.Fatalf("%s is not offered to the model", name)
	return struct {
		Name        string
		Description string
		Parameters  map[string]any
	}{}
}

// blockingProperties reads a definition's declared parameters.
func blockingProperties(t *testing.T, def struct {
	Name        string
	Description string
	Parameters  map[string]any
}) map[string]any {
	t.Helper()
	properties, ok := def.Parameters["properties"].(map[string]any)
	if !ok {
		t.Fatalf("%s declares no properties: %v", def.Name, def.Parameters)
	}
	return properties
}

// TestAskUserQuestionRejectsBadQuestions reports the model's mistake instead of
// showing the user a card that cannot be answered.
func TestAskUserQuestionRejectsBadQuestions(t *testing.T) {
	executor := NewToolExecutor(t.TempDir())
	cases := map[string]string{
		"no questions":  `{}`,
		"empty list":    `{"questions":[]}`,
		"missing id":    `{"questions":[{"question":"Q"}]}`,
		"missing text":  `{"questions":[{"id":"a"}]}`,
		"duplicate ids": `{"questions":[{"id":"a","question":"A"},{"id":"a","question":"B"}]}`,
	}
	for name, arguments := range cases {
		t.Run(name, func(t *testing.T) {
			outcome := executor.ExecuteOutcome(context.Background(), ToolInvocation{
				SessionID: "session-bad", CallID: "call-bad", Name: askUserQuestionToolName, Arguments: arguments,
			})
			if !outcome.IsError {
				t.Fatalf("accepted %s: %s", arguments, outcome.Text)
			}
		})
	}
}

// TestValidateQuestionAnswerBatch keeps a malformed reply from reaching the model,
// where it would be indistinguishable from a real answer.
func TestValidateQuestionAnswerBatch(t *testing.T) {
	ids := []string{"a", "b"}
	if err := ValidateQuestionAnswerBatch(ids, QuestionAnswerBatch{
		Answers: []QuestionAnswer{{ID: "a"}},
	}); err != ErrIncompleteAnswers {
		t.Fatalf("partial batch err = %v", err)
	}
	if err := ValidateQuestionAnswerBatch(ids, QuestionAnswerBatch{
		Answers: []QuestionAnswer{{ID: "a"}, {ID: "a"}},
	}); err != ErrIncompleteAnswers {
		t.Fatalf("duplicate err = %v", err)
	}
	if err := ValidateQuestionAnswerBatch(ids, QuestionAnswerBatch{
		Answers: []QuestionAnswer{{ID: "a"}, {ID: "b"}},
	}); err != nil {
		t.Fatalf("valid batch: %v", err)
	}
}

// TestQuestionGateTimesOutAndKeepsTheAnswerableState covers the gate's own clock: a
// wait with a window ends as timed-out, and the reply carries no answers.
func TestQuestionGateTimesOutAndKeepsTheAnswerableState(t *testing.T) {
	gate := newQuestionGate()
	wait := gate.ask("session-gate", "call-gate", 20*time.Millisecond)
	select {
	case <-wait.done:
		// The fate is sealed before done closes, so it is readable here without a lock.
		if wait.reply.Kind != QuestionTimedOut {
			t.Fatalf("kind = %q, want %q", wait.reply.Kind, QuestionTimedOut)
		}
	case <-time.After(2 * timeoutSecond):
		t.Fatal("the gate never timed out")
	}
	if _, pending := gate.pendingQuestionFor("session-gate", "call-gate"); pending {
		t.Fatal("a timed-out wait stayed registered")
	}
}

// TestQuestionGateAttachPausesTheClock pins the attachment rule: while an answer UI
// holds the wait, the host does not expire it, and releasing the claim restarts what
// was left of the window.
func TestQuestionGateAttachPausesTheClock(t *testing.T) {
	gate := newQuestionGate()
	wait := gate.ask("session-attach", "call-attach", 60*time.Millisecond)
	remaining, done, release, ok := gate.attach(questionKey("session-attach", "call-attach"))
	if !ok || remaining <= 0 {
		t.Fatalf("attach = %v %v", remaining, ok)
	}
	time.Sleep(120 * time.Millisecond)
	select {
	case <-wait.done:
		t.Fatalf("the host expired an attached wait: %+v", wait.reply)
	default:
	}
	release()
	select {
	case <-wait.done:
		if wait.reply.Kind != QuestionTimedOut && wait.fate != qFateAnswered {
			t.Fatalf("kind = %q", wait.reply.Kind)
		}
	case <-done:
	case <-time.After(2 * timeoutSecond):
		t.Fatal("the clock did not restart after the claim was released")
	}
}
