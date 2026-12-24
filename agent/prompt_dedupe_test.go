package agent

import (
	"context"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// seedClaimedMessage writes the two splices a turn produces after it claims one
// queued message: the insert into next-turn, then the claim that removes it into
// InboxState.Pending before the turn commits the user message.
func seedClaimedMessage(t *testing.T, opened *session.Session, messageID, rpcID string) {
	t.Helper()
	if _, err := opened.Append(session.EventAgentInboxSpliced, session.InboxSplice{
		Target: session.InboxNextTurn,
		Start:  0,
		Inserted: []session.InboxMessage{{
			ID:      messageID,
			Role:    "user",
			Content: []any{map[string]any{"type": "text", "text": "claimed"}},
			Source:  map[string]any{"kind": "user", "rpcId": rpcID},
		}},
	}); err != nil {
		t.Fatalf("insert splice: %v", err)
	}
	if _, err := opened.Append(session.EventAgentInboxSpliced, session.InboxSplice{
		Target:       session.InboxNextTurn,
		Start:        0,
		RemovedCount: 1,
	}); err != nil {
		t.Fatalf("claim splice: %v", err)
	}
}

// A message a running turn claimed but has not committed yet is still the same
// message: a resend under its request id must not be accepted twice. The claim
// stays in InboxState.Pending until the pre-step compaction lets the turn commit
// it, so that window can be long.
func TestPromptAlreadyAcceptedCoversClaimedPending(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	seedClaimedMessage(t, opened, "m-pending", "rpc-pending")

	state, err := opened.InboxState()
	if err != nil {
		t.Fatalf("InboxState: %v", err)
	}
	if len(state.Pending) != 1 || state.Pending[0].ID != "m-pending" {
		t.Fatalf("pending after claim = %+v, want the claimed message", state.Pending)
	}
	if !runner.promptAlreadyAccepted(opened, "rpc-pending") {
		t.Fatal("a claimed message is not seen as already accepted")
	}
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "claimed"}}, RPCID: "rpc-pending",
	}) {
		t.Fatal("the repeated prompt was refused instead of being accepted idempotently")
	}
	if runner.Running(opened.ID()) {
		t.Fatal("a resend under an already-claimed id started a second turn")
	}
	if turns, steps := runner.queued(opened); turns != 0 || steps != 0 {
		t.Fatalf("queue after the repeated send = %d turn, %d step; want none", turns, steps)
	}
	before := opened.Events()
	if len(before) == 0 {
		t.Fatal("the session log is empty")
	}
	if len(before) != 3 {
		// Two splices seeded the fixture; the turn/start that the repeated send
		// prepared proves nothing happened here.
		for _, event := range before {
			if event.Type == session.EventTurnStart {
				t.Fatalf("a repeated send opened a turn: %v", typesOf(before))
			}
		}
	}
}

// A message an interrupted turn parked for the next turn is still accepted: the
// resend must not put a second copy in front of the queue.
func TestPromptAlreadyAcceptedCoversInterrupted(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	seedClaimedMessage(t, opened, "m-interrupted", "rpc-interrupted")
	if _, err := opened.Append(session.EventTurnEnd, map[string]any{
		"turn": 1, "reason": map[string]any{"kind": session.CloseCauseInterrupted},
	}); err != nil {
		t.Fatalf("turn end: %v", err)
	}

	state, err := opened.InboxState()
	if err != nil {
		t.Fatalf("InboxState: %v", err)
	}
	if len(state.Interrupted) != 1 || state.Interrupted[0].ID != "m-interrupted" {
		t.Fatalf("interrupted after turn end = %+v, want the claimed message", state.Interrupted)
	}
	if !runner.promptAlreadyAccepted(opened, "rpc-interrupted") {
		t.Fatal("an interrupted message is not seen as already accepted")
	}
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "again"}}, RPCID: "rpc-interrupted",
	}) {
		t.Fatal("the repeated prompt was refused instead of being accepted idempotently")
	}
	if turns, steps := runner.queued(opened); turns != 0 || steps != 0 {
		t.Fatalf("queue after the repeated send = %d turn, %d step; want none", turns, steps)
	}
}

// A request id this session never saw still reaches the runner, so the wider
// check is idempotency and not a blanket refusal.
func TestPromptAlreadyAcceptedKeepsAnUnseenID(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	seedClaimedMessage(t, opened, "m-one", "rpc-one")
	if runner.promptAlreadyAccepted(opened, "rpc-other") {
		t.Fatal("an unseen request id was treated as already accepted")
	}
}
