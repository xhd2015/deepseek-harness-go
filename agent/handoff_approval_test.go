package agent

import (
	"testing"
)

// A graceful handoff claims user questions only.
//
// The boundary is structural, not a filter: approvals live in their own gate, keyed
// by an approval id rather than a tool call id, and nothing in the question gate ever
// sees one. These tests pin that separation, because a handoff that swept approvals
// into its snapshot would offer a page a decision it must never be able to make on
// someone else's behalf.

// An approval in flight is invisible to the question handoff.
func TestHandoffDoesNotClaimApprovals(t *testing.T) {
	runner := New(Config{})
	defer runner.Close()

	// An approval waits on its own gate, keyed by its own id.
	wait := runner.approvals.ask(ApprovalRequest{ID: "approval-1", Session: "s1", ToolName: "bash"})
	if wait == nil {
		t.Fatal("the approval gate did not register the request")
	}

	accepted, waiting := runner.BeginQuestionHandoff()
	defer runner.EndQuestionHandoff()
	if len(accepted) != 0 || len(waiting) != 0 {
		t.Fatalf("the question handoff claimed %d accepted / %d waiting from an approval",
			len(accepted), len(waiting))
	}

	// The approval is still answerable through its own gate: the handoff did not
	// touch it.
	if !runner.approvals.settle("approval-1", ApprovalAllowedOnce) {
		t.Fatal("the handoff ended an approval it never claimed")
	}
}

// A question and an approval in flight at once are kept apart: the handoff claims the
// question and leaves the approval alone.
func TestHandoffSeparatesQuestionsFromApprovals(t *testing.T) {
	runner := New(Config{})
	defer runner.Close()

	approval := runner.approvals.ask(ApprovalRequest{ID: "approval-2", Session: "s1", ToolName: "bash"})
	question := runner.questions.ask("s1", "call-ask", -1)

	accepted, waiting := runner.BeginQuestionHandoff()
	defer runner.EndQuestionHandoff()
	if len(waiting) != 1 || waiting[0].CallID != "call-ask" {
		t.Fatalf("waiting = %+v, want only the question", waiting)
	}
	if len(accepted) != 0 {
		t.Fatalf("accepted = %+v, want none", accepted)
	}
	<-question.done
	if question.fate != qFateHandoff {
		t.Fatalf("question fate = %v, want handoff", question.fate)
	}
	select {
	case <-approval:
		t.Fatal("the handoff settled an approval it must leave to a person")
	default:
	}
	if !runner.approvals.settle("approval-2", ApprovalRejected) {
		t.Fatal("the approval was lost by the handoff")
	}
}
