package api

import (
	"encoding/json"
	"testing"
	"time"
)

type queuedRow struct {
	ID      string `json:"id"`
	Content []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
}

// inboxOf reads the pending queues through the projection a client uses.
func inboxOf(t *testing.T, f *fixture, sessionID string) (nextTurn, nextStep []queuedRow) {
	t.Helper()
	encoded := f.service.mustUnary(t, "session/projections", map[string]any{
		"request": map[string]any{"sessionId": sessionID},
	})
	var stored struct {
		Values struct {
			Inbox struct {
				NextTurn []queuedRow `json:"next-turn"`
				NextStep []queuedRow `json:"next-step"`
			} `json:"inbox"`
		} `json:"values"`
	}
	if err := json.Unmarshal(encoded, &stored); err != nil {
		t.Fatalf("projections: %v", err)
	}
	return stored.Values.Inbox.NextTurn, stored.Values.Inbox.NextStep
}

// waitForQueued waits for one row to be pending and returns it.
func waitForQueued(t *testing.T, f *fixture, sessionID string) queuedRow {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if opened, err := f.store.Open(sessionID); err == nil {
			if nextTurn, _ := f.runner.QueuedPrompts(opened); len(nextTurn) > 0 {
				return queuedRow{ID: nextTurn[0].ID}
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("the prompt never reached the queue")
	return queuedRow{}
}

// startBlockedTurn opens a turn that stays running, so a second prompt queues.
func startBlockedTurn(t *testing.T, f *fixture, sessionID string) {
	t.Helper()
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": sessionID,
			"content":   []map[string]any{{"type": "text", "text": "go"}},
		},
	}).mustSucceed(t)
	deadline := time.Now().Add(5 * time.Second)
	for !f.runner.Busy(sessionID) && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if !f.runner.Busy(sessionID) {
		t.Fatal("the turn never started")
	}
	// Wait until the opening prompt is claimed, so the queue a later assertion
	// reads holds only what arrived afterwards. The runner's own fold is the cheap
	// probe; the projection is asserted where it matters.
	deadline = time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if opened, err := f.store.Open(sessionID); err == nil {
			if nextTurn, nextStep := f.runner.QueuedPrompts(opened); len(nextTurn) == 0 && len(nextStep) == 0 {
				return
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("the opening prompt was never claimed")
}

// TestUpdateQueueEditsAndRemoves drives the two mutations that need no claim: an
// edit replaces the text under the same id, a removal drops the row.
func TestUpdateQueueEditsAndRemoves(t *testing.T) {
	block := make(chan struct{})
	f := newBlockingFixture(t, block)
	// Registered after the fixture so it runs before its cleanups: the blocked
	// handler must be released before the server waits for it to finish.
	t.Cleanup(func() { close(block) })
	opened := f.createSession(t)
	startBlockedTurn(t, f, opened.ID())

	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(), "mode": "queue",
			"content": []map[string]any{{"type": "text", "text": "first text"}},
		},
	}).mustSucceed(t)
	queued := waitForQueued(t, f, opened.ID())

	f.invoke(t, "session/updateQueue", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(), "itemId": queued.ID,
			"action": map[string]any{"kind": "edit",
				"content": []map[string]any{{"type": "text", "text": "edited text"}}},
		},
	}).mustSucceed(t)
	nextTurn, _ := inboxOf(t, f, opened.ID())
	if len(nextTurn) != 1 || nextTurn[0].ID != queued.ID {
		t.Fatalf("after edit: %+v", nextTurn)
	}
	if len(nextTurn[0].Content) != 1 || nextTurn[0].Content[0].Text != "edited text" {
		t.Fatalf("edited row = %+v", nextTurn[0])
	}

	f.invoke(t, "session/updateQueue", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(), "itemId": queued.ID,
			"action": map[string]any{"kind": "remove"},
		},
	}).mustSucceed(t)
	if nextTurn, _ := inboxOf(t, f, opened.ID()); len(nextTurn) != 0 {
		t.Fatalf("after remove: %+v", nextTurn)
	}
}

// TestUpdateQueueSteersIntoTheRunningTurn: the same row moves to next-step, which
// is what makes it reach the running turn at its next boundary.
func TestUpdateQueueSteersIntoTheRunningTurn(t *testing.T) {
	block := make(chan struct{})
	f := newBlockingFixture(t, block)
	// Registered after the fixture so it runs before its cleanups: the blocked
	// handler must be released before the server waits for it to finish.
	t.Cleanup(func() { close(block) })
	opened := f.createSession(t)
	startBlockedTurn(t, f, opened.ID())

	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(), "mode": "queue",
			"content": []map[string]any{{"type": "text", "text": "steer me"}},
		},
	}).mustSucceed(t)
	queued := waitForQueued(t, f, opened.ID())

	f.invoke(t, "session/updateQueue", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(), "itemId": queued.ID,
			"action": map[string]any{"kind": "steer"},
		},
	}).mustSucceed(t)
	nextTurn, nextStep := inboxOf(t, f, opened.ID())
	if len(nextTurn) != 0 {
		t.Fatalf("steering left the row queued: %+v", nextTurn)
	}
	if len(nextStep) != 1 || nextStep[0].ID != queued.ID {
		t.Fatalf("next-step = %+v", nextStep)
	}
}

// TestUpdateQueueRejects keeps the three refusals DSH names, so a caller written
// against DSH reads the same codes here.
func TestUpdateQueueRejects(t *testing.T) {
	block := make(chan struct{})
	f := newBlockingFixture(t, block)
	// Registered after the fixture so it runs before its cleanups: the blocked
	// handler must be released before the server waits for it to finish.
	t.Cleanup(func() { close(block) })
	opened := f.createSession(t)
	startBlockedTurn(t, f, opened.ID())

	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(), "mode": "queue",
			"content": []map[string]any{{"type": "text", "text": "text"}},
		},
	}).mustSucceed(t)
	queued := waitForQueued(t, f, opened.ID())

	f.invoke(t, "session/updateQueue", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(), "itemId": "missing",
			"action": map[string]any{"kind": "remove"},
		},
	}).mustFail(t, "session/queue-item-not-found")

	f.invoke(t, "session/updateQueue", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(), "itemId": queued.ID,
			"action": map[string]any{"kind": "edit",
				"content": []map[string]any{{"type": "image"}}},
		},
	}).mustFail(t, "session/attachment-invalid")

	f.invoke(t, "session/updateQueue", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(), "itemId": queued.ID,
			"action": map[string]any{"kind": "edit",
				"content": []map[string]any{{"type": "text", "text": "   "}}},
		},
	}).mustFail(t, CodeBadRequest)
}

// TestUpdateQueueSteerRefusedWhenIdle: steering reaches a *running* turn; with
// nothing running the caller is told to wait rather than silently reordering.
func TestUpdateQueueSteerRefusedWhenIdle(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	// A queued row that no turn is waiting for.
	if _, err := opened.Append("agent/inbox/spliced", map[string]any{
		"target": "next-turn", "start": 0, "removedCount": 0,
		"inserted": []map[string]any{{
			"id": "pending-1", "role": "user",
			"content": []map[string]any{{"type": "text", "text": "later"}},
			"source":  map[string]any{"kind": "user"},
		}},
	}); err != nil {
		t.Fatal(err)
	}
	f.invoke(t, "session/updateQueue", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(), "itemId": "pending-1",
			"action": map[string]any{"kind": "steer"},
		},
	}).mustFail(t, "session/steer-unavailable")
}
