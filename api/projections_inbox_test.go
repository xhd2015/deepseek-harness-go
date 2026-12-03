package api

import (
	"bytes"
	"encoding/json"
	"testing"
)

// TestProjectionsCarryTheInbox is the contract the queue strip reads: a client
// asks for one session's projections and learns what is waiting behind the
// running turn, without the prompt having been committed to the transcript yet.
func TestProjectionsCarryTheInbox(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)

	encoded := f.service.mustUnary(t, "session/projections", map[string]any{
		"request": map[string]any{"sessionId": opened.ID()},
	})
	var stored struct {
		Kind    string `json:"kind"`
		AsOfSeq int64  `json:"asOfSeq"`
		Values  struct {
			Inbox struct {
				NextTurn []json.RawMessage `json:"next-turn"`
				NextStep []json.RawMessage `json:"next-step"`
			} `json:"inbox"`
		} `json:"values"`
	}
	if err := json.Unmarshal(encoded, &stored); err != nil {
		t.Fatalf("projections payload: %v", err)
	}
	if stored.Kind != "sequenced" {
		t.Fatalf("kind = %q", stored.Kind)
	}
	if stored.Values.Inbox.NextTurn == nil || stored.Values.Inbox.NextStep == nil {
		t.Fatalf("inbox must be present with empty lists, got %s", encoded)
	}
	if len(stored.Values.Inbox.NextTurn) != 0 || len(stored.Values.Inbox.NextStep) != 0 {
		t.Fatalf("inbox = %d/%d, want empty", len(stored.Values.Inbox.NextTurn), len(stored.Values.Inbox.NextStep))
	}
}

// TestProjectionsServeTheInboxWithoutARunner: the queue is a fold of the log, so a
// host that only mounts the store still answers it — which is what lets a
// restarted process report the work that was waiting when it stopped.
func TestProjectionsServeTheInboxWithoutARunner(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	f.service.cfg.Runner = nil

	encoded := f.service.mustUnary(t, "session/projections", map[string]any{
		"request": map[string]any{"sessionId": opened.ID()},
	})
	var stored map[string]json.RawMessage
	if err := json.Unmarshal(encoded, &stored); err != nil {
		t.Fatalf("projections payload: %v", err)
	}
	if _, ok := stored["values"]; !ok {
		t.Fatalf("a runner-less service lost its log projections: %s", encoded)
	}
	if !bytes.Contains(encoded, []byte(`"inbox"`)) {
		t.Fatalf("a runner-less service dropped the inbox: %s", encoded)
	}
}
