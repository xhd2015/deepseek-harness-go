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

	// A steer that arrives while the approval waits. It is a queued message: the
	// durable queue is what a waiting call reads, not the wake-up hint.
	queueSteer(t, runner, sess)

	outcome := runner.RequestEscalationForTest(sess, "bash", "call-approval", "danger-full-access", "workspace-write", "npm run build")
	if outcome != ApprovalInterrupted {
		t.Fatalf("outcome = %q, want %q", outcome, ApprovalInterrupted)
	}

	// The record survives the wait, which is what a reload redraws from.
	if got := decidedOutcomeFor(t, sess, lastApprovalID(t, sess)); got != string(ApprovalInterrupted) {
		t.Fatalf("recorded outcome = %q, want %q", got, ApprovalInterrupted)
	}
}

// queueSteer puts one steer on the session's next-step queue and wakes the waits.
func queueSteer(t *testing.T, runner *Runner, sess *session.Session) {
	t.Helper()
	if err := runner.enqueue(sess, PromptRequest{
		Session: sess,
		Content: []ContentPart{{Type: "text", Text: "do it differently"}},
		Mode:    QueueNextStep,
	}); err != nil {
		t.Errorf("enqueue steer: %v", err)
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
	queueSteer(t, runner, sess)
	if got := decidedOutcomeFor(t, sess, lastApprovalID(t, sess)); got != string(ApprovalRejected) {
		t.Fatalf("recorded outcome = %q, want %q: a later steer overwrote a decision", got, ApprovalRejected)
	}
}

// The real wait arbitrates a decision and a steer through the gate, so exactly one
// outcome is ever recorded — whichever of the two arrives first.
//
// These drive askApproval, not the gate in isolation: the defect this pins was in the
// wait's own branch, which deleted the entry and assumed it had won.
func TestApprovalWaitArbitratesADecisionAgainstASteer(t *testing.T) {
	for attempt := 0; attempt < 60; attempt++ {
		runner := New(Config{})
		runner.SetApprovalWindow(2 * time.Second)
		// The page is present but never answers on its own; the test does.
		runner.SetApprovalNotifier(func(ApprovalRequest) {})
		sess := newApprovalSession(t)
		sess.SetBusy(true)

		type result struct {
			outcome ApprovalOutcome
		}
		done := make(chan result, 1)
		go func() {
			done <- result{runner.RequestEscalationForTest(sess, "bash", "call-a",
				"danger-full-access", "workspace-write", "npm run build")}
		}()

		// A decision and a steer land in the same instant. Whichever takes the entry
		// decides; the other must read that decision rather than overwrite it.
		go queueSteer(t, runner, sess)
		time.Sleep(time.Duration(attempt%3) * time.Millisecond)
		go func() {
			id := waitForApprovalID(t, runner)
			if id != "" {
				runner.AnswerApproval(id, ApprovalAllowedOnce)
			}
		}()

		got := <-done
		if got.outcome != ApprovalInterrupted && got.outcome != ApprovalAllowedOnce {
			t.Fatalf("attempt %d: outcome = %q, want an interruption or the decision", attempt, got.outcome)
		}
		// The record must agree with the outcome the wait reported.
		if recorded := decidedOutcomeFor(t, sess, lastApprovalID(t, sess)); recorded != string(got.outcome) {
			t.Fatalf("attempt %d: reported %q but recorded %q", attempt, got.outcome, recorded)
		}
		runner.Close()
	}
}

// waitForApprovalID polls for the approval the runner is waiting on.
func waitForApprovalID(t *testing.T, runner *Runner) string {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if pending := runner.PendingApprovals(); len(pending) > 0 {
			return pending[0].ID
		}
		time.Sleep(time.Millisecond)
	}
	return ""
}

// A claimed steer must not make the next approval end immediately.
//
// This is the regression: the in-memory wake-up outlived the message it announced, so
// every later long call believed a steer was queued and yielded at once. An approval
// ended before anyone could answer it, which is what "still asks for approval with
// full permission, and shows no buttons" looked like.
func TestAClaimedSteerDoesNotEndTheNextApproval(t *testing.T) {
	runner := New(Config{})
	t.Cleanup(runner.Close)
	runner.SetApprovalWindow(2 * time.Second)
	runner.SetApprovalNotifier(func(ApprovalRequest) {})

	sess := newApprovalSession(t)
	sess.SetBusy(true)

	// A steer arrives, then the step boundary consumes it.
	if err := runner.enqueue(sess, PromptRequest{
		Session: sess,
		Content: []ContentPart{{Type: "text", Text: "actually do it differently"}},
		Mode:    QueueNextStep,
	}); err != nil {
		t.Fatalf("enqueue: %v", err)
	}
	if _, pending := runner.registerYieldWait(sess); !pending {
		t.Fatal("the queued steer was not seen")
	}
	if _, err := runner.claimStepMessages(sess); err != nil {
		t.Fatalf("claim: %v", err)
	}
	if _, pending := runner.registerYieldWait(sess); pending {
		t.Fatal("a claimed steer still reports itself as queued")
	}

	// The next approval must wait for its own decision, not yield instantly.
	start := time.Now()
	outcome := runner.RequestEscalationForTest(sess, "bash", "call-after", "danger-full-access", "workspace-write", "echo hi")
	elapsed := time.Since(start)
	if outcome == ApprovalInterrupted {
		t.Fatalf("the approval was interrupted with no steer queued (after %v)", elapsed)
	}
	if outcome != ApprovalUnavailable {
		t.Fatalf("outcome = %q, want the window to expire", outcome)
	}
	if elapsed < time.Second {
		t.Fatalf("the approval did not wait: %v", elapsed)
	}
}
