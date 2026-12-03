package session

import (
	"encoding/json"
	"testing"
)

// decodeSplice reads one written row the way a strict reader would: as a JSON
// object whose `inserted` is an array and whose `removedCount` is a number.
func decodeSplice(t *testing.T, raw []byte) (map[string]any, []any) {
	t.Helper()
	var stored map[string]any
	if err := json.Unmarshal(raw, &stored); err != nil {
		t.Fatalf("decode splice: %v", err)
	}
	inserted, ok := stored["inserted"].([]any)
	if !ok {
		t.Fatalf("inserted is %T, want an array (DSH spreads it)", stored["inserted"])
	}
	if raw, ok := stored["removedCount"]; ok {
		if _, ok := raw.(float64); !ok {
			t.Fatalf("removedCount is %T, want a number", raw)
		}
	}
	return stored, inserted
}

// TestInboxSpliceAppendJSON pins the shape of an appending splice: nothing was
// removed, so the count is absent, and the message list is an array.
func TestInboxSpliceAppendJSON(t *testing.T) {
	raw, err := json.Marshal(InboxSplice{Target: InboxNextTurn, Start: 2, Inserted: []InboxMessage{inboxMessage("a")}})
	if err != nil {
		t.Fatal(err)
	}
	stored, inserted := decodeSplice(t, raw)
	if _, ok := stored["removedCount"]; ok {
		t.Fatalf("an appending splice stated removedCount: %s", raw)
	}
	if len(inserted) != 1 {
		t.Fatalf("inserted = %v", inserted)
	}
	if _, ok := stored["outcome"]; ok {
		t.Fatalf("an append carried an outcome: %s", raw)
	}
}

// TestInboxSpliceClaimJSON is the row a DSH reader would otherwise throw on: a
// claim removes without inserting, and `inserted` must still be an array.
func TestInboxSpliceClaimJSON(t *testing.T) {
	raw, err := json.Marshal(InboxSplice{Target: InboxNextTurn, Start: 0, RemovedCount: 1})
	if err != nil {
		t.Fatal(err)
	}
	stored, inserted := decodeSplice(t, raw)
	if len(inserted) != 0 {
		t.Fatalf("inserted = %v, want empty", inserted)
	}
	if stored["removedCount"] != float64(1) {
		t.Fatalf("removedCount = %v, want 1 (a claim removes)", stored["removedCount"])
	}
	if _, ok := stored["outcome"]; ok {
		t.Fatalf("a claim must not name an outcome: %s", raw)
	}
}

// TestInboxSpliceCancelJSON: a cancellation names its outcome and still inserts
// nothing.
func TestInboxSpliceCancelJSON(t *testing.T) {
	raw, err := json.Marshal(InboxSplice{Target: InboxNextStep, Start: 0, RemovedCount: 2, Outcome: InboxOutcomeCanceled})
	if err != nil {
		t.Fatal(err)
	}
	stored, inserted := decodeSplice(t, raw)
	if len(inserted) != 0 {
		t.Fatalf("inserted = %v", inserted)
	}
	if stored["outcome"] != InboxOutcomeCanceled {
		t.Fatalf("outcome = %v", stored["outcome"])
	}
}

// TestInboxFoldReadsDSHWrittenSplices: the other direction. A row written by DSH's
// writer (which omits `removedCount` for an append) must fold to the same queues.
func TestInboxFoldReadsDSHWrittenSplices(t *testing.T) {
	appendRow := inboxEvent(t, 1, EventAgentInboxSpliced, nil)
	raw := `{"target":"next-turn","start":0,"inserted":[{"id":"a","role":"user","content":[{"type":"text","text":"a"}],"source":{"kind":"user"}}]}`
	appendRow.Data = []byte(raw)
	claimRow := inboxEvent(t, 2, EventAgentInboxSpliced, nil)
	claimRow.Data = []byte(`{"target":"next-turn","start":0,"removedCount":1,"inserted":[]}`)

	state := foldOf(t, appendRow, claimRow)
	if len(state.NextTurn) != 0 || len(state.Pending) != 1 || state.Pending[0].ID != "a" {
		t.Fatalf("queue %d, pending %v", len(state.NextTurn), state.Pending)
	}
}
