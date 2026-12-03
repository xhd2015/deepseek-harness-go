package session

import (
	"strings"
	"testing"
)

func inboxEvent(t *testing.T, seq int64, typ string, data any) Event {
	t.Helper()
	raw, err := EncodeData(data)
	if err != nil {
		t.Fatalf("encode %s: %v", typ, err)
	}
	return Event{Type: typ, Seq: seq, Data: raw}
}

func inboxMessage(id string) InboxMessage {
	return InboxMessage{
		ID:      id,
		Role:    "user",
		Content: []any{map[string]any{"type": "text", "text": id}},
		Source:  map[string]any{"kind": "user"},
	}
}

func appendSplice(t *testing.T, seq int64, target string, messages ...InboxMessage) Event {
	t.Helper()
	return inboxEvent(t, seq, EventAgentInboxSpliced, InboxSplice{Target: target, Start: 0, Inserted: messages})
}

func foldOf(t *testing.T, events ...Event) InboxState {
	t.Helper()
	state, err := FoldInbox(events)
	if err != nil {
		t.Fatalf("FoldInbox: %v", err)
	}
	return state
}

// TestInboxAppendAndClaim pins the two halves of the log contract: appending grows
// a queue, and removing without an outcome is a claim rather than a cancellation.
func TestInboxAppendAndClaim(t *testing.T) {
	state := foldOf(t,
		appendSplice(t, 1, InboxNextTurn, inboxMessage("a"), inboxMessage("b")),
	)
	if len(state.NextTurn) != 2 || len(state.NextStep) != 0 {
		t.Fatalf("queues = %d/%d, want 2/0", len(state.NextTurn), len(state.NextStep))
	}
	if len(state.Pending) != 0 {
		t.Fatalf("an append is not a claim: %v", state.Pending)
	}

	state = foldOf(t,
		appendSplice(t, 1, InboxNextTurn, inboxMessage("a"), inboxMessage("b")),
		inboxEvent(t, 2, EventAgentInboxSpliced, NextTurnClaimSplice(state)),
	)
	if len(state.NextTurn) != 1 || len(state.Pending) != 1 || state.Pending[0].ID != "a" {
		t.Fatalf("claim = queue %d, pending %v", len(state.NextTurn), state.Pending)
	}
}

// TestInboxStepStartClearsTheClaim: once the step opens, the batch is running and
// is no longer "waiting".
func TestInboxStepStartClearsTheClaim(t *testing.T) {
	state := foldOf(t,
		appendSplice(t, 1, InboxNextStep, inboxMessage("s1")),
		inboxEvent(t, 2, EventAgentInboxSpliced, InboxSplice{Target: InboxNextStep, Start: 0, RemovedCount: 1}),
		inboxEvent(t, 3, EventStepStart, map[string]any{"turn": 1, "step": 1}),
	)
	if len(state.Pending) != 0 {
		t.Fatalf("pending after step/start = %v", state.Pending)
	}
}

// TestInboxTurnEndKeepsOnlyAnInterruptedClaim mirrors the two endings that matter:
// a normal turn settles its claim, an interrupted one keeps it for the next turn.
func TestInboxTurnEndKeepsOnlyAnInterruptedClaim(t *testing.T) {
	claim := func(seq int64) Event {
		return inboxEvent(t, seq, EventAgentInboxSpliced, InboxSplice{Target: InboxNextTurn, Start: 0, RemovedCount: 1})
	}
	interrupted := foldOf(t,
		appendSplice(t, 1, InboxNextTurn, inboxMessage("a")),
		claim(2),
		inboxEvent(t, 3, EventTurnEnd, map[string]any{"turn": 1, "reason": map[string]any{"kind": "interrupted"}}),
	)
	if len(interrupted.Interrupted) != 1 || interrupted.Interrupted[0].ID != "a" {
		t.Fatalf("interrupted claim = %v", interrupted.Interrupted)
	}
	if len(interrupted.Pending) != 0 {
		t.Fatalf("pending should settle at turn/end: %v", interrupted.Pending)
	}

	completed := foldOf(t,
		appendSplice(t, 1, InboxNextTurn, inboxMessage("a")),
		claim(2),
		inboxEvent(t, 3, EventTurnEnd, map[string]any{"turn": 1, "reason": map[string]any{"kind": "completed"}}),
	)
	if len(completed.Interrupted) != 0 {
		t.Fatalf("a completed turn restored a claim: %v", completed.Interrupted)
	}
}

// TestInboxCanceledDoesNotClaim: removing to discard is not the turn taking it.
func TestInboxCanceledDoesNotClaim(t *testing.T) {
	state := foldOf(t,
		appendSplice(t, 1, InboxNextStep, inboxMessage("s1")),
		inboxEvent(t, 2, EventAgentInboxSpliced, InboxSplice{
			Target: InboxNextStep, Start: 0, RemovedCount: 1, Outcome: InboxOutcomeCanceled,
		}),
	)
	if len(state.NextStep) != 0 || len(state.Pending) != 0 {
		t.Fatalf("queue %d, pending %v", len(state.NextStep), state.Pending)
	}
}

// TestInboxSeedClearsClaims: a fork inherits the queue but not a claim.
func TestInboxSeedClearsClaims(t *testing.T) {
	state := foldOf(t,
		appendSplice(t, 1, InboxNextTurn, inboxMessage("a"), inboxMessage("b")),
		inboxEvent(t, 2, EventAgentInboxSpliced, InboxSplice{Target: InboxNextTurn, Start: 0, RemovedCount: 1}),
		inboxEvent(t, 3, EventSessionEndSeed, map[string]any{"inherited": true}),
	)
	if len(state.Pending) != 0 {
		t.Fatalf("pending after seed = %v", state.Pending)
	}
	if len(state.NextTurn) != 1 || state.NextTurn[0].ID != "b" {
		t.Fatalf("the queue must survive the seed: %v", state.NextTurn)
	}
}

// TestInboxRejectsOneMessageInTwoPlaces is the invariant DSH checks after every
// splice: an id pending twice would be claimed twice.
func TestInboxRejectsDuplicateID(t *testing.T) {
	_, err := FoldInbox([]Event{
		appendSplice(t, 1, InboxNextTurn, inboxMessage("a")),
		appendSplice(t, 2, InboxNextStep, inboxMessage("a")),
	})
	if err == nil || !strings.Contains(err.Error(), "already pending") {
		t.Fatalf("error = %v, want a duplicate-id rejection", err)
	}
}

// TestInboxRejectsAnImpossibleSplice keeps a corrupt log loud: a start past the end
// of the queue cannot mean anything.
func TestInboxRejectsAnImpossibleSplice(t *testing.T) {
	_, err := FoldInbox([]Event{
		inboxEvent(t, 1, EventAgentInboxSpliced, InboxSplice{Target: InboxNextTurn, Start: 3}),
	})
	if err == nil || !strings.Contains(err.Error(), "invalid inbox splice") {
		t.Fatalf("error = %v", err)
	}
}

// TestInboxPendingForStep pins the claim order DSH uses: the step list first, then
// the queued turn.
func TestInboxPendingForStep(t *testing.T) {
	state := InboxState{
		NextTurn: []InboxMessage{inboxMessage("t1"), inboxMessage("t2")},
		NextStep: []InboxMessage{inboxMessage("s1")},
	}
	claimed := state.PendingForStep(true)
	if len(claimed) != 2 || claimed[0].ID != "s1" || claimed[1].ID != "t1" {
		t.Fatalf("claim = %v", claimed)
	}
	if claimed := state.PendingForStep(false); len(claimed) != 1 || claimed[0].ID != "s1" {
		t.Fatalf("step-only claim = %v", claimed)
	}
}
