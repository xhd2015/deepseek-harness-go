package agent

import (
	"context"
	"testing"
	"time"
)

// An unanswered approval waits for the person by default.
//
// This is DSH's behaviour and the shipped default: a question asked at 22:54 is
// still answerable when the reader comes back to the page. The only ends are an
// answer, a steer and a cancelled turn; an internal clock must not end it.
func TestApprovalWaitsIndefinitelyByDefault(t *testing.T) {
	runner := New(Config{})
	t.Cleanup(runner.Close)
	if got := runner.ApprovalTimeout(); got.Default != 0 || len(got.Sessions) != 0 {
		t.Fatalf("default approval policy = %+v, want no window", got)
	}
	runner.SetApprovalNotifier(func(ApprovalRequest) {})

	sess := newApprovalSession(t)
	sess.SetBusy(true)

	type result struct{ outcome ApprovalOutcome }
	done := make(chan result, 1)
	go func() {
		done <- result{runner.RequestEscalationForTest(sess, "bash", "call-wait",
			"danger-full-access", "workspace-write", "rm -rf /tmp/x")}
	}()
	id := waitForApprovalID(t, runner)
	if id == "" {
		t.Fatal("the approval was never asked")
	}
	select {
	case got := <-done:
		t.Fatalf("an unanswered approval settled by itself: %q", got.outcome)
	case <-time.After(150 * time.Millisecond):
	}
	if !runner.AnswerApproval(id, ApprovalAllowedOnce) {
		t.Fatal("the waiting approval could not be answered")
	}
	select {
	case got := <-done:
		if got.outcome != ApprovalAllowedOnce {
			t.Fatalf("outcome = %q, want allowed-once", got.outcome)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("the answered approval did not return")
	}
	if got := decidedOutcomeFor(t, sess, id); got != string(ApprovalAllowedOnce) {
		t.Fatalf("recorded outcome = %q, want allowed-once", got)
	}
}

// A configured window still ends an unanswered ask as `unavailable`, and says so
// once: the opt-in behaviour is the branch the default used to be.
func TestConfiguredApprovalWindowExpiresUnavailable(t *testing.T) {
	runner := New(Config{})
	t.Cleanup(runner.Close)
	runner.SetApprovalWindow(60 * time.Millisecond)
	runner.SetApprovalNotifier(func(ApprovalRequest) {})

	sess := newApprovalSession(t)
	outcome := runner.RequestEscalationForTest(sess, "bash", "call-expire",
		"danger-full-access", "workspace-write", "npm run build")
	if outcome != ApprovalUnavailable {
		t.Fatalf("outcome = %q, want unavailable", outcome)
	}
	if got := decidedOutcomeFor(t, sess, lastApprovalID(t, sess)); got != string(ApprovalUnavailable) {
		t.Fatalf("recorded outcome = %q, want unavailable", got)
	}
}

// A cancelled turn ends the wait as `cancelled` instead of leaving the call
// blocked on a question nobody will answer any more.
func TestCancelledTurnEndsTheApprovalWait(t *testing.T) {
	runner := New(Config{})
	t.Cleanup(runner.Close)
	runner.SetApprovalNotifier(func(ApprovalRequest) {})
	var withdrew ApprovalOutcome
	runner.SetApprovalWithdrawer(func(_ ApprovalRequest, outcome ApprovalOutcome) {
		withdrew = outcome
	})

	sess := newApprovalSession(t)
	sess.SetBusy(true)
	ctx, cancel := context.WithCancel(context.Background())

	type result struct{ outcome ApprovalOutcome }
	done := make(chan result, 1)
	go func() {
		done <- result{runner.requestApproval(ctx, sess, "danger-full-access", "workspace-write",
			ToolInvocation{Name: "bash", CallID: "call-cancel"}, "npm run build")}
	}()
	id := waitForApprovalID(t, runner)
	if id == "" {
		t.Fatal("the approval was never asked")
	}
	cancel()
	select {
	case got := <-done:
		if got.outcome != ApprovalCancelled {
			t.Fatalf("outcome = %q, want cancelled", got.outcome)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("a cancelled turn did not end the approval wait")
	}
	if got := decidedOutcomeFor(t, sess, id); got != string(ApprovalCancelled) {
		t.Fatalf("recorded outcome = %q, want cancelled", got)
	}
	if withdrew != ApprovalCancelled {
		t.Fatalf("withdrew = %q, want cancelled", withdrew)
	}
}

// A session override takes its own window while the source default applies to
// every other session.
func TestSessionApprovalWindowOverridesTheSourceDefault(t *testing.T) {
	runner := New(Config{})
	t.Cleanup(runner.Close)
	runner.SetApprovalNotifier(func(ApprovalRequest) {})

	short := newApprovalSession(t)
	policy := ApprovalTimeout{
		Default:  5 * time.Second,
		Sessions: map[string]time.Duration{short.ID(): 60 * time.Millisecond},
	}
	if err := ValidateApprovalTimeout(policy); err != nil {
		t.Fatalf("ValidateApprovalTimeout: %v", err)
	}
	runner.ApplyApprovalTimeout(policy)
	if got := runner.ApprovalTimeout().Effective(short.ID()); got != 60*time.Millisecond {
		t.Fatalf("session window = %s, want 60ms", got)
	}
	if got := runner.ApprovalTimeout().Effective("another-session"); got != 5*time.Second {
		t.Fatalf("default window = %s, want 5s", got)
	}

	if outcome := runner.RequestEscalationForTest(short, "bash", "call-short",
		"danger-full-access", "workspace-write", "npm run build"); outcome != ApprovalUnavailable {
		t.Fatalf("short-window outcome = %q, want unavailable", outcome)
	}

	long := newApprovalSession(t)
	long.SetBusy(true)
	done := make(chan ApprovalOutcome, 1)
	go func() {
		done <- runner.RequestEscalationForTest(long, "bash", "call-long",
			"danger-full-access", "workspace-write", "npm run build")
	}()
	id := waitForApprovalID(t, runner)
	if id == "" {
		t.Fatal("the long-window approval was never asked")
	}
	select {
	case got := <-done:
		t.Fatalf("a session with no override settled by the short override: %q", got)
	case <-time.After(150 * time.Millisecond):
	}
	if !runner.AnswerApproval(id, ApprovalRejected) {
		t.Fatal("the long-window approval could not be answered")
	}
	select {
	case got := <-done:
		if got != ApprovalRejected {
			t.Fatalf("long-window outcome = %q, want rejected", got)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("the long-window approval did not return after its answer")
	}
}

// A policy with a negative window or an empty session key is refused rather than
// silently treated as "no window".
func TestApprovalTimeoutPolicyValidates(t *testing.T) {
	if err := ValidateApprovalTimeout(ApprovalTimeout{}); err != nil {
		t.Fatalf("empty policy = %v, want nil", err)
	}
	if err := ValidateApprovalTimeout(ApprovalTimeout{Default: -time.Second}); err == nil {
		t.Fatal("a negative default window was accepted")
	}
	if err := ValidateApprovalTimeout(ApprovalTimeout{Sessions: map[string]time.Duration{" ": time.Second}}); err == nil {
		t.Fatal("an empty session key was accepted")
	}
	if err := ValidateApprovalTimeout(ApprovalTimeout{Sessions: map[string]time.Duration{"s1": -time.Second}}); err == nil {
		t.Fatal("a negative session window was accepted")
	}
}
