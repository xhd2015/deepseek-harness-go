package agent

import (
	"context"
	"testing"
	"time"
)

// Yielding to a user message.
//
// The mechanism has one property that matters more than the rest: a call is either
// answered, cancelled or yielded — never two of them. These tests pin the arbitration
// and the one failure mode that would otherwise be silent, a recorded interruption
// whose wait never actually ended.

// A queued steer makes a starting wait yield at once instead of blocking.
func TestYieldSignalReportsAnAlreadyQueuedSteer(t *testing.T) {
	signals := newYieldSignals()
	if _, pending := signals.register("s1"); pending {
		t.Fatal("a fresh session reported a queued steer")
	}
	signals.notify("s1")
	// A wait that registers after the message must not miss it.
	if _, pending := signals.register("s1"); !pending {
		t.Fatal("a wait registered after the steer did not see it")
	}
}

// A wait registered before the message is woken by it, and its successor is armed
// for the next one.
func TestYieldSignalWakesEveryWaitAndRearms(t *testing.T) {
	signals := newYieldSignals()
	first, _ := signals.register("s1")
	signals.notify("s1")
	select {
	case <-first:
	case <-time.After(time.Second):
		t.Fatal("the registered wait was not woken")
	}
	second, pending := signals.register("s1")
	if !pending {
		t.Fatal("the next wait did not see the steer")
	}
	select {
	case <-second:
		t.Fatal("the successor wait was already closed before its own steer")
	default:
	}
	signals.clear("s1")
	if _, pending := signals.register("s1"); pending {
		t.Fatal("clearing the queue left a pending flag behind")
	}
}

// The arbitration is the gate's own lock, so an answer and a steer cannot both win.
func TestQuestionInterruptLosesToAnAnswer(t *testing.T) {
	gate := newQuestionGate()
	gate.ask("s1", "c1", -1)

	if !gate.settle(questionKey("s1", "c1"), QuestionReply{Kind: QuestionAnswered}) {
		t.Fatal("the answer was refused")
	}
	if _, won := gate.interrupt(questionKey("s1", "c1")); won {
		t.Fatal("the interrupt won a call the person already answered")
	}
}

// A steer that wins leaves the answer nowhere to land, which is why the card must
// say it was interrupted rather than offer an answer no wait reads.
func TestQuestionInterruptWinsAndRefusesTheLateAnswer(t *testing.T) {
	gate := newQuestionGate()
	wait := gate.ask("s1", "c2", -1)

	q, won := gate.interrupt(questionKey("s1", "c2"))
	if !won || q == nil {
		t.Fatal("the interrupt lost an unanswered call")
	}
	<-wait.done
	if wait.fate != qFateInterrupted {
		t.Fatalf("fate = %v, want interrupted", wait.fate)
	}
	if gate.settle(questionKey("s1", "c2"), QuestionReply{Kind: QuestionAnswered}) {
		t.Fatal("an answer landed on a call the steer already ended")
	}
}

// Only one of the three outcomes can ever be sealed, whichever arrives first.
func TestQuestionInterruptRacesCancelAndAnswerDeterministically(t *testing.T) {
	for attempt := 0; attempt < 100; attempt++ {
		gate := newQuestionGate()
		gate.ask("s1", "c3", -1)
		key := questionKey("s1", "c3")

		done := make(chan struct{})
		var answered, interrupted bool
		go func() {
			defer close(done)
			answered = gate.settle(key, QuestionReply{Kind: QuestionAnswered})
		}()
		_, interrupted = gate.interrupt(key)
		<-done

		if answered && interrupted {
			t.Fatalf("attempt %d: both an answer and an interrupt won", attempt)
		}
		if !answered && !interrupted {
			t.Fatalf("attempt %d: neither won an unanswered call", attempt)
		}
	}
}

// A wait that is not in the gate at all cannot be interrupted, which is how a call
// whose tool already returned stays untouched.
func TestQuestionInterruptIgnoresAnUnknownCall(t *testing.T) {
	gate := newQuestionGate()
	if _, won := gate.interrupt(questionKey("s1", "missing")); won {
		t.Fatal("an interrupt won a call the gate never held")
	}
}

// A steer chooses the background policy only for tools that can survive losing their
// foreground; the rest keep their old behaviour.
func TestYieldPolicyNamesOnlyInterruptibleTools(t *testing.T) {
	for _, name := range []string{"bash", "pwsh", "grep", "glob", "web_search", "web_fetch"} {
		if got := yieldPolicyFor(name); got != yieldToBackground {
			t.Fatalf("%s policy = %v, want background", name, got)
		}
	}
	if got := yieldPolicyFor("job_output"); got != yieldToAnswer {
		t.Fatalf("job_output policy = %v, want answer", got)
	}
	if got := yieldPolicyFor(askUserQuestionToolName); got != yieldToCancel {
		t.Fatalf("ask policy = %v, want cancel", got)
	}
	for _, name := range []string{"write", "edit", applyPatchToolName, "read", "read_image", "todo_write", "job_kill", "skill"} {
		if got := yieldPolicyFor(name); got != yieldNotAllowed {
			t.Fatalf("%s policy = %v, want not allowed", name, got)
		}
	}
}

// The original behaviour is untouched when nothing yields: a call with no queued
// steer runs to completion.
func TestNoSteerLeavesTheCallAlone(t *testing.T) {
	executor := &ToolExecutor{}
	if _, yielded := executor.yieldToJob(context.Background(), ToolInvocation{Name: "grep"}, map[string]any{}); yielded {
		t.Fatal("a call yielded with no steer and no session")
	}
}

// A steer ends an approval, and the log records the outcome that says so.
func TestApprovalInterruptWinsAndRecordsTheOutcome(t *testing.T) {
	gate := newApprovalGate()
	answer := gate.ask(ApprovalRequest{ID: "approval-1", Session: "s1", ToolName: "bash"})

	if !gate.interrupt("approval-1") {
		t.Fatal("the steer lost an unanswered approval")
	}
	select {
	case outcome := <-answer:
		if outcome != ApprovalInterrupted {
			t.Fatalf("outcome = %q, want %q", outcome, ApprovalInterrupted)
		}
	case <-time.After(time.Second):
		t.Fatal("the wait was never released")
	}
	// The entry is gone, so a decision arriving afterwards cannot win it.
	if gate.settle("approval-1", ApprovalAllowedOnce) {
		t.Fatal("a decision landed on an approval the steer already ended")
	}
}

// Whichever arrives first owns the approval; both cannot win.
func TestApprovalInterruptRacesADecisionDeterministically(t *testing.T) {
	for attempt := 0; attempt < 100; attempt++ {
		gate := newApprovalGate()
		gate.ask(ApprovalRequest{ID: "approval-r", Session: "s1", ToolName: "bash"})

		done := make(chan struct{})
		var decided, interrupted bool
		go func() {
			defer close(done)
			decided = gate.settle("approval-r", ApprovalAllowedOnce)
		}()
		interrupted = gate.interrupt("approval-r")
		<-done

		if decided && interrupted {
			t.Fatalf("attempt %d: a decision and a steer both won", attempt)
		}
		if !decided && !interrupted {
			t.Fatalf("attempt %d: neither won an unanswered approval", attempt)
		}
	}
}

// An interrupt for an approval that already ended changes nothing.
func TestApprovalInterruptIgnoresASettledApproval(t *testing.T) {
	gate := newApprovalGate()
	gate.ask(ApprovalRequest{ID: "approval-2", Session: "s1", ToolName: "bash"})
	if !gate.settle("approval-2", ApprovalRejected) {
		t.Fatal("the decision was refused")
	}
	if gate.interrupt("approval-2") {
		t.Fatal("a steer won an approval the person already decided")
	}
}
