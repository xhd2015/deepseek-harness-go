package api

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// A graceful handoff must leave the log exactly as a crash does: the question is
// still an open tool call with no result.
//
// Writing a result there -- a cancel, an error, or an outcome-unknown closer -- would
// end the call on disk, and the next process would skip right past the wait it was
// supposed to inherit. These tests pin that the paths which could do so stay silent.

const handoffQuestion = `{"questions":[{"id":"mode","header":"Choose Mode",` +
	`"question":"Which mode?","options":[{"label":"embed"},{"label":"standalone"}]}]}`

// startWaitingAsk runs one blocking ask and returns the session with its question
// frame, still waiting.
func startWaitingAsk(t *testing.T) (*askFixture, *session.Session, questionWaterfall) {
	t.Helper()
	f := newAskFixture(t, handoffQuestion, "", 0)
	opened := f.createSession(t)
	promptTurn(t, f, opened, "set up the service")
	frame := waitForQuestionWaterfall(t, f.feed, 10*time.Second)
	if _, pending := f.runner.PendingQuestionWait(opened.ID(), "call-ask"); !pending {
		t.Fatal("the ask never reached the gate")
	}
	return f, opened, frame
}

// resultFor returns the tool result that answers one call, if the log has one.
func resultFor(t *testing.T, opened *session.Session, callID string) (session.Event, bool) {
	t.Helper()
	for _, event := range opened.Events() {
		if event.Type != session.EventToolResult {
			continue
		}
		var result struct {
			Message struct {
				ToolCallID string `json:"toolCallId"`
			} `json:"message"`
		}
		if json.Unmarshal(event.Data, &result) == nil && result.Message.ToolCallID == callID {
			return event, true
		}
	}
	return session.Event{}, false
}

// turnStillOpen reports whether the session has no turn end after its last start.
func turnStillOpen(opened *session.Session) bool {
	starts, ends := 0, 0
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventTurnStart:
			starts++
		case session.EventTurnEnd:
			ends++
		}
	}
	return starts > ends
}

// The core guarantee: nothing is recorded for the handed-off question, and the turn
// stays open for the next process.
func TestHandoffLeavesTheQuestionOpenAndUnanswered(t *testing.T) {
	f, opened, _ := startWaitingAsk(t)
	defer f.runner.EndQuestionHandoff()

	accepted, waiting := f.runner.BeginQuestionHandoff()
	if len(waiting) != 1 || len(accepted) != 0 {
		t.Fatalf("handoff split = %d accepted / %d waiting, want 0/1", len(accepted), len(waiting))
	}
	if waiting[0].CallID != "call-ask" {
		t.Fatalf("handed-off call = %q, want call-ask", waiting[0].CallID)
	}

	// The turn must have stopped, and the question must have no result. A small wait
	// gives any accidental bookkeeping the chance to show up.
	time.Sleep(300 * time.Millisecond)
	if _, found := resultFor(t, opened, "call-ask"); found {
		t.Fatal("the handoff recorded a result for the question it was supposed to keep open")
	}
	if !turnStillOpen(opened) {
		t.Fatal("the handoff closed the turn; the next process has nothing to resume")
	}
}

// The engine keeps a handoff out of the step's backfill: that path would otherwise
// write an outcome-unknown result for the open call.
func TestHandoffSkipsMissingResultBackfill(t *testing.T) {
	f, opened, _ := startWaitingAsk(t)
	f.runner.BeginQuestionHandoff()
	defer f.runner.EndQuestionHandoff()

	time.Sleep(300 * time.Millisecond)
	for _, event := range opened.Events() {
		if event.Type != session.EventToolResult {
			continue
		}
		var result struct {
			Error struct {
				Code string `json:"code"`
			} `json:"error"`
		}
		if json.Unmarshal(event.Data, &result) == nil && result.Error.Code == "TOOL_OUTCOME_UNKNOWN" {
			t.Fatal("the backfill recorded an outcome-unknown result for a handed-off question")
		}
	}
}

// A handoff that cannot complete gives the question back: the same call is
// answerable again and the answer lands as a normal result.
func TestHandoffFailureReopensTheSameQuestion(t *testing.T) {
	f, opened, frame := startWaitingAsk(t)

	f.runner.BeginQuestionHandoff()
	f.runner.EndQuestionHandoff()

	// The rebuild is a new wait for the same call, which is what the restore path does.
	if err := f.runner.RestoreWaitingQuestions(opened, []string{"call-ask"}); err != nil {
		t.Fatalf("restore questions: %v", err)
	}
	if _, pending := f.runner.PendingQuestionWait(opened.ID(), "call-ask"); !pending {
		t.Fatal("the rebuilt wait is not registered")
	}

	answerThroughWaterfall(t, f, frame.EventID, []map[string]any{{
		"id":       "mode",
		"selected": []string{"standalone"},
	}})
	waitForTurnEnd(t, opened, 10*time.Second)

	result, found := resultFor(t, opened, "call-ask")
	if !found {
		t.Fatal("the answer recorded no result after the wait was rebuilt")
	}
	text, failed := toolResultText(t, result)
	if failed {
		t.Fatalf("the answer was recorded as a failure: %s", text)
	}
}

// A handoff is not a user cancel: the person did not decline, so nothing may record
// the question as cancelled.
func TestHandoffIsNotRecordedAsCancelled(t *testing.T) {
	f, opened, _ := startWaitingAsk(t)
	f.runner.BeginQuestionHandoff()
	defer f.runner.EndQuestionHandoff()

	time.Sleep(300 * time.Millisecond)
	// A cancel would leave a result whose text says so; the handoff leaves none.
	if _, found := resultFor(t, opened, "call-ask"); found {
		t.Fatal("the handoff wrote a result, which would read as an answer or a cancel")
	}
}
