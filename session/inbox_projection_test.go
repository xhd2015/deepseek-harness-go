package session

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestInboxProjectionMatchesReplay(t *testing.T) {
	for _, compression := range []Compression{CompressionNone, CompressionZstd} {
		t.Run(string(compression), func(t *testing.T) {
			cfg := Config{Root: t.TempDir(), Compression: compression}
			openStore := func() *Store {
				t.Helper()
				store, err := NewStoreWithConfig(cfg)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { store.Close() })
				return store
			}
			store := openStore()
			s, err := store.Create(t.TempDir(), "")
			if err != nil {
				t.Fatal(err)
			}
			var events []Event
			appendEvent := func(kind string, data any) {
				t.Helper()
				e, err := s.Append(kind, data)
				if err != nil {
					t.Fatal(err)
				}
				events = append(events, e)
			}
			check := func() {
				t.Helper()
				want, err := FoldInbox(events)
				if err != nil {
					t.Fatal(err)
				}
				got, err := s.InboxState()
				if err != nil || !reflect.DeepEqual(got, want) {
					t.Fatalf("inbox = %#v, want %#v: %v", got, want, err)
				}
				pending, err := s.InboxHasNextStep()
				if err != nil || pending != (len(want.NextStep) > 0) {
					t.Fatalf("next-step pending = %v for %d waiting: %v", pending, len(want.NextStep), err)
				}
			}
			appendEvent(EventAgentInboxSpliced, InboxSplice{
				Target: InboxNextTurn, Inserted: []InboxMessage{inboxMessage("next")},
			})
			check()
			appendEvent(EventAgentInboxSpliced, InboxSplice{
				Target: InboxNextStep, Inserted: []InboxMessage{inboxMessage("steer"), inboxMessage("drop")},
			})
			check()
			appendEvent(EventAgentInboxSpliced, InboxSplice{
				Target: InboxNextStep, Start: 1, RemovedCount: 1, Outcome: InboxOutcomeCanceled,
			})
			check()
			appendEvent(EventAgentInboxSpliced, InboxSplice{Target: InboxNextStep, RemovedCount: 1})
			check()
			appendEvent(EventTurnEnd, map[string]any{"reason": map[string]string{"kind": CloseCauseInterrupted}})
			check()
			id := s.ID()
			if err := store.Close(); err != nil {
				t.Fatal(err)
			}
			store = openStore()
			s, err = store.Open(id)
			if err != nil {
				t.Fatal(err)
			}
			check()
			appendEvent(EventAgentInboxSpliced, InboxSplice{Target: InboxNextTurn, RemovedCount: 1})
			check()
			appendEvent(EventStepStart, map[string]int{"step": 1})
			check()
			appendEvent(EventSessionEndSeed, map[string]bool{"inherited": true})
			check()
			if err := os.RemoveAll(filepath.Join(s.Dir(), "sink")); err != nil {
				t.Fatal(err)
			}
			check()
		})
	}
}

func TestInboxProjectionReadsOnlyNewInboxBodies(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	s, err := store.Create(t.TempDir(), "")
	if err != nil {
		t.Fatal(err)
	}
	previous, err := s.Append(EventAgentInboxSpliced, InboxSplice{
		Target: InboxNextTurn, Inserted: []InboxMessage{inboxMessage("preserved")},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.InboxState(); err != nil {
		t.Fatal(err)
	}
	// The old body can no longer be read through the index. A hot read and
	// advancing through new queue events must both use the persisted fold.
	if _, err := s.index.db.Exec("UPDATE event SET length=0 WHERE seq=?", previous.Seq); err != nil {
		t.Fatal(err)
	}
	for range 5 {
		if pending, err := s.InboxHasNextStep(); err != nil || pending {
			t.Fatalf("empty next-step queue = %v: %v", pending, err)
		}
		state, err := s.InboxState()
		if err != nil || len(state.NextTurn) != 1 || state.NextTurn[0].ID != "preserved" {
			t.Fatalf("persisted next-turn queue = %+v: %v", state.NextTurn, err)
		}
	}
	if _, err := s.Append(EventAgentInboxSpliced, InboxSplice{
		Target: InboxNextStep, Inserted: []InboxMessage{inboxMessage("new")},
	}); err != nil {
		t.Fatal(err)
	}
	if pending, err := s.InboxHasNextStep(); err != nil || !pending {
		t.Fatalf("new next-step queue = %v: %v", pending, err)
	}
}

func TestInboxProjectionReportsMalformedSplice(t *testing.T) {
	ctx := t.Context()
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	s, err := store.Create(t.TempDir(), "")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.InboxState(); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Append(EventAgentInboxSpliced, InboxSplice{Target: InboxNextStep, RemovedCount: 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Append(EventSessionTitle, map[string]string{"title": "retained"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.ReadEvents(ctx, EventSessionTitle); err != nil {
		t.Fatalf("reading the independent title: %v", err)
	}
	for range 2 {
		if _, err := s.InboxState(); err == nil || !strings.Contains(err.Error(), "invalid inbox splice removal") {
			t.Fatalf("reading the malformed inbox: %v", err)
		}
		if pending, err := s.InboxHasNextStep(); err == nil || pending {
			t.Fatalf("checking the malformed inbox = %v: %v", pending, err)
		}
	}
}
