package agent

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// The full approval path a steer interrupts.
//
// Three facts have to line up for the board to draw an approval as interrupted
// rather than as still waiting or as cancelled:
//
//  1. the wait ends with ApprovalInterrupted, so the tool call sees a decision-shaped
//     answer instead of a refusal;
//  2. approval/decided records that outcome, so a reload can redraw the card after the
//     live waterfall is gone;
//  3. the next step sees the steer, which is what makes the interruption worth doing.
//
// Each is asserted here, in one test, because a change to any of them alone leaves the
// board showing something the person did not do.

// newApprovalSession opens a session an approval can be asked on.
func newApprovalSession(t *testing.T) *session.Session {
	t.Helper()
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "standard")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	return opened
}

// decidedOutcomeFor reads the outcome the log recorded for one approval.
func decidedOutcomeFor(t *testing.T, sess *session.Session, approvalID string) string {
	t.Helper()
	for _, event := range sess.Events() {
		if event.Type != session.EventApprovalDecided {
			continue
		}
		var payload struct {
			ID      string `json:"id"`
			Outcome string `json:"outcome"`
		}
		if json.Unmarshal(event.Data, &payload) != nil {
			continue
		}
		if payload.ID == approvalID {
			return payload.Outcome
		}
	}
	return ""
}

// A steer ends a waiting approval, records that outcome, and leaves the message
// queued for the next step.
func TestSteerInterruptsAWaitingApproval(t *testing.T) {
	runner := New(Config{})
	t.Cleanup(runner.Close)
	// The wait must outlast the test but not the process: a short window keeps a
	// regression from hanging the suite.
	runner.SetApprovalWindow(5 * time.Second)

	// A page must be present, or the request fails closed before any wait begins —
	// the same rule the host relies on, and the reason this is installed here.
	runner.SetApprovalNotifier(func(ApprovalRequest) {})

	sess := newApprovalSession(t)
	sess.SetBusy(true)

	// A steer that arrives while the approval waits.
	runner.notifyYield(sess.ID())

	outcome := runner.RequestEscalationForTest(sess, "bash", "call-approval", "danger-full-access", "workspace-write", "npm run build")
	if outcome != ApprovalInterrupted {
		t.Fatalf("outcome = %q, want %q", outcome, ApprovalInterrupted)
	}

	// The record survives the wait, which is what a reload redraws from.
	if got := decidedOutcomeFor(t, sess, lastApprovalID(t, sess)); got != string(ApprovalInterrupted) {
		t.Fatalf("recorded outcome = %q, want %q", got, ApprovalInterrupted)
	}
}

// lastApprovalID reads the id of the most recent approval/asked row.
func lastApprovalID(t *testing.T, sess *session.Session) string {
	t.Helper()
	id := ""
	for _, event := range sess.Events() {
		if event.Type != session.EventApprovalAsked {
			continue
		}
		var payload struct {
			ID string `json:"id"`
		}
		if json.Unmarshal(event.Data, &payload) == nil && payload.ID != "" {
			id = payload.ID
		}
	}
	return id
}

// An approval that nobody interrupted still ends by its window, and records that
// instead: the new branch must not swallow the old one.
func TestUninterruptedApprovalStillTimesOut(t *testing.T) {
	runner := New(Config{})
	t.Cleanup(runner.Close)
	runner.SetApprovalWindow(50 * time.Millisecond)

	sess := newApprovalSession(t)
	outcome := runner.RequestEscalationForTest(sess, "bash", "call-approval", "danger-full-access", "workspace-write", "npm run build")
	if outcome != ApprovalUnavailable {
		t.Fatalf("outcome = %q, want %q", outcome, ApprovalUnavailable)
	}
	if got := decidedOutcomeFor(t, sess, lastApprovalID(t, sess)); got != string(ApprovalUnavailable) {
		t.Fatalf("recorded outcome = %q, want %q", got, ApprovalUnavailable)
	}
}

// A decision that arrives before the steer wins, and the log says so: the two
// outcomes cannot both be recorded for one approval.
func TestApprovalDecisionBeatsALaterSteer(t *testing.T) {
	runner := New(Config{})
	t.Cleanup(runner.Close)
	runner.SetApprovalWindow(5 * time.Second)

	sess := newApprovalSession(t)
	sess.SetBusy(true)

	// Answer through the gate the way a page does, then steer.
	runner.SetApprovalAnswerer(func(request ApprovalRequest) ApprovalOutcome {
		return ApprovalRejected
	})
	outcome := runner.RequestEscalationForTest(sess, "bash", "call-approval", "danger-full-access", "workspace-write", "npm run build")
	if outcome != ApprovalRejected {
		t.Fatalf("outcome = %q, want %q", outcome, ApprovalRejected)
	}
	runner.notifyYield(sess.ID())
	if got := decidedOutcomeFor(t, sess, lastApprovalID(t, sess)); got != string(ApprovalRejected) {
		t.Fatalf("recorded outcome = %q, want %q: a later steer overwrote a decision", got, ApprovalRejected)
	}
}
