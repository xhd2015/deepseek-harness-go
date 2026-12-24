package api

import (
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// seedClaimedPrompt leaves one message in the batch a turn has claimed but not
// committed: the insert into the queue and the claim that removes it into
// InboxState.Pending.
func seedClaimedPrompt(t *testing.T, opened *session.Session, messageID, rpcID string) {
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

// A resend under the id of a message the turn has already claimed is accepted
// without queueing a second copy, even though no user/message row exists yet.
func TestPromptDuplicateRequestIDWhileClaimedIsIdempotent(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	seedClaimedPrompt(t, opened, "m-claimed", "rpc-claimed")

	f.invoke(t, "session/prompt", map[string]any{"request": map[string]any{
		"requestId": "rpc-claimed",
		"sessionId": opened.ID(),
		"mode":      "queue",
		"content":   []map[string]any{{"type": "text", "text": "again"}},
	}}).mustSucceed(t)

	if f.runner.Running(opened.ID()) {
		t.Fatal("a resend under an already-claimed id opened a second turn")
	}
	state, err := opened.InboxState()
	if err != nil {
		t.Fatalf("InboxState: %v", err)
	}
	if len(state.NextTurn) != 0 || len(state.NextStep) != 0 || len(state.Interrupted) != 0 {
		t.Fatalf("inbox gained a second copy: %+v", state)
	}
	if len(state.Pending) != 1 || state.Pending[0].ID != "m-claimed" {
		t.Fatalf("pending changed: %+v", state.Pending)
	}
}

// The same holds for a message an interrupted turn parked: the resend is
// accepted and nothing is queued ahead of it.
func TestPromptDuplicateRequestIDWhileInterruptedIsIdempotent(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	seedClaimedPrompt(t, opened, "m-parked", "rpc-parked")
	if _, err := opened.Append(session.EventTurnEnd, map[string]any{
		"turn": 1, "reason": map[string]any{"kind": "interrupted"},
	}); err != nil {
		t.Fatalf("turn end: %v", err)
	}

	f.invoke(t, "session/prompt", map[string]any{"request": map[string]any{
		"requestId": "rpc-parked",
		"sessionId": opened.ID(),
		"mode":      "queue",
		"content":   []map[string]any{{"type": "text", "text": "again"}},
	}}).mustSucceed(t)

	if f.runner.Running(opened.ID()) {
		t.Fatal("a resend under a parked id opened a second turn")
	}
	state, err := opened.InboxState()
	if err != nil {
		t.Fatalf("InboxState: %v", err)
	}
	if len(state.NextTurn) != 0 || len(state.NextStep) != 0 {
		t.Fatalf("a duplicate was queued: %+v", state)
	}
}
