package session

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestModelContextProjectionCatchesUpAndRebuilds(t *testing.T) {
	for _, compression := range []Compression{CompressionNone, CompressionZstd} {
		t.Run(string(compression), func(t *testing.T) {
			ctx := t.Context()
			store, err := NewStoreWithConfig(Config{Root: t.TempDir(), Compression: compression})
			if err != nil {
				t.Fatal(err)
			}
			defer store.Close()
			s, err := store.Create(t.TempDir(), "")
			if err != nil {
				t.Fatal(err)
			}
			appendEvent := func(kind string, data any) Event {
				t.Helper()
				event, err := s.AppendSurface(kind, data)
				if err != nil {
					t.Fatal(err)
				}
				return event
			}
			first := appendEvent(EventUserMessage, map[string]string{"id": "first"})
			assistant := appendEvent(EventAssistantMessage, map[string]any{
				"message": map[string]any{"source": map[string]any{
					"replayState": json.RawMessage(`{"response":{"usage":{"large":"unused"},"output":[{"type":"message"}]}}`),
				}},
				"stream": "unused",
			})
			read := func(view *ModelContextSnapshot) ([]ModelContextItem, error) {
				var items []ModelContextItem
				err := view.Walk(ctx, SeqRange{}, func(item ModelContextItem) error {
					items = append(items, item)
					return nil
				})
				return items, err
			}
			open := func() *ModelContextSnapshot {
				t.Helper()
				view, err := s.OpenModelContext(ctx)
				if err != nil {
					t.Fatal(err)
				}
				return view
			}
			before := open()
			defer before.Close()
			items, err := read(before)
			if err != nil || len(items) != 2 {
				t.Fatalf("initial cache had %d items: %v", len(items), err)
			}
			if data := string(items[1].Event.Data); strings.Contains(data, "unused") || !strings.Contains(data, `"output":[{"type":"message"}]`) {
				t.Fatal("cache did not project the request fields")
			}

			tail := appendEvent(EventUserMessage, map[string]string{"id": "tail"})
			appendEvent(EventMessageEdit, map[string]any{"edits": []map[string]any{{"seq": tail.Seq, "text": "edited"}}})
			appendEvent(EventImageOffload, map[string]any{"targets": []map[string]any{{"seq": tail.Seq, "imageIndexes": []int{1}}}})
			checkpoint, err := s.AppendReplacing(EventUserMessage, []byte(`{"id":"summary"}`), SeqRange{Start: first.Seq, End: assistant.Seq})
			if err != nil {
				t.Fatal(err)
			}
			check := func(view *ModelContextSnapshot) {
				t.Helper()
				items, err := read(view)
				if err != nil || len(items) != 2 {
					t.Fatalf("caught up cache had %d items: %v", len(items), err)
				}
				if got := fmt.Sprint(items[0].Event.Seq, " ", items[1].Event.Seq); got != fmt.Sprint(checkpoint.Seq, " ", tail.Seq) {
					t.Fatalf("projection order %s", got)
				}
				if items[1].Edit == nil || *items[1].Edit != "edited" || !items[1].Offloads[1] {
					t.Fatal("tail overrides were lost")
				}
			}
			after := open()
			check(after)
			after.Close()

			items, err = read(before)
			if err != nil || len(items) != 2 || items[0].Event.Seq != first.Seq {
				t.Fatalf("original request snapshot changed: %v", err)
			}
			before.Close()
			if _, err := s.index.db.Exec("UPDATE model_context_ready SET cursor=x'00'; DELETE FROM model_context_item"); err != nil {
				t.Fatal(err)
			}
			current := open()
			check(current)
			if err := os.RemoveAll(filepath.Join(s.Dir(), "sink")); err != nil {
				t.Fatal(err)
			}
			rebuilt := open()
			check(rebuilt)
			check(current)
			current.Close()
			rebuilt.Close()
			reopened := open()
			defer reopened.Close()
			check(reopened)
		})
	}
}

func TestModelContextRejectsStaleRequestCheckpoint(t *testing.T) {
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
	message, err := s.AppendSurface(EventUserMessage, map[string]string{"id": "first"})
	if err != nil {
		t.Fatal(err)
	}
	open := func() *ModelContextSnapshot {
		t.Helper()
		view, err := s.OpenModelContext(ctx)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(view.Close)
		return view
	}
	first := open()
	checkpoint := ModelRequestCheckpoint{Order: message.Seq, OpenToolOrder: -1, Digest: "original", Tokens: 1}
	if err := first.SaveRequestCheckpoints(ctx, "seed", emptyRequestCheckpoint(), []ModelRequestCheckpoint{checkpoint}, nil); err != nil {
		t.Fatal(err)
	}
	warm := open()
	read := func(view *ModelContextSnapshot, want int64) {
		t.Helper()
		state, err := view.RequestCheckpoint(ctx, "seed", -1)
		if err != nil || state.Order != want {
			t.Fatalf("checkpoint = %+v, want order %d: %v", state, want, err)
		}
	}
	read(warm, message.Seq)
	if _, err := s.Append(EventMessageEdit, map[string]any{
		"edits": []map[string]any{{"seq": message.Seq, "text": "updated"}},
	}); err != nil {
		t.Fatal(err)
	}
	edited := open()
	read(warm, message.Seq)
	read(edited, -1)
	if err := warm.SaveRequestCheckpoints(ctx, "seed", emptyRequestCheckpoint(), []ModelRequestCheckpoint{checkpoint}, nil); err != nil {
		t.Fatal(err)
	}
	read(open(), -1)
}

func TestModelContextAttachmentProjectionReusesReducedPayloads(t *testing.T) {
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
	appendEvent := func(kind, body string) Event {
		t.Helper()
		event, err := s.AppendSurface(kind, json.RawMessage(body))
		if err != nil {
			t.Fatal(err)
		}
		return event
	}
	blocks := `[{"type":"image","attachment":{"attachmentId":"attached"}}]`
	user := appendEvent(EventUserMessage, `{"content":`+blocks+`}`)
	check := func(want string) {
		t.Helper()
		snap, err := s.OpenModelContext(ctx)
		if err != nil {
			t.Fatal(err)
		}
		defer snap.Close()
		var refs []string
		if err := snap.WalkAttachments(ctx, func(order int64, id string) error {
			refs = append(refs, fmt.Sprintf("%d/%s", order, id))
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(refs, ","); got != want {
			t.Fatalf("attachment positions = %q, want %q", got, want)
		}
	}
	check(fmt.Sprintf("%d/attached", user.Seq))
	tool := appendEvent(EventToolResult, `{"message":{"content":`+blocks+`}}`)
	check(fmt.Sprintf("%d/attached", user.Seq))
	// A preexisting model-context cache can rebuild attachment references
	// even when the original event body is unreadable through the log index.
	if _, err := s.index.db.Exec("DELETE FROM model_context_attachment; DELETE FROM model_context_attachment_ready; UPDATE event SET length=0 WHERE seq=?", user.Seq); err != nil {
		t.Fatal(err)
	}
	check(fmt.Sprintf("%d/attached", user.Seq))
	if _, err := s.Append(EventMessageEdit, map[string]any{
		"edits": []map[string]any{{"seq": user.Seq, "text": "edited"}},
	}); err != nil {
		t.Fatal(err)
	}
	check(fmt.Sprintf("%d/attached", tool.Seq))
	if _, err := s.AppendReplacing(EventUserMessage, []byte(`{"content":[{"type":"text","text":"compacted"}]}`),
		SeqRange{Start: user.Seq, End: tool.Seq}); err != nil {
		t.Fatal(err)
	}
	check("")
}

func TestModelContextDoesNotMixSignedDecisionsAcrossCheckpointWriters(t *testing.T) {
	ctx := t.Context()
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { store.Close() })
	s, err := store.Create(t.TempDir(), "")
	if err != nil {
		t.Fatal(err)
	}
	open := func() *ModelContextSnapshot {
		t.Helper()
		view, err := s.OpenModelContext(ctx)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(view.Close)
		return view
	}
	appendEvent := func(kind string, data json.RawMessage) Event {
		t.Helper()
		event, err := s.AppendSurface(kind, data)
		if err != nil {
			t.Fatal(err)
		}
		return event
	}
	head := appendEvent(EventAssistantMessage, json.RawMessage(`{"message":{"source":{"replayState":{"blocks":[{"type":"reasoning","signature":"sig"}]}}}}`))
	tail := appendEvent(EventUserMessage, json.RawMessage(`{"content":[{"type":"text","text":"tail"}]}`))
	base := ModelRequestCheckpoint{Order: head.Seq, OpenToolOrder: -1, Digest: "a"}
	if err := open().SaveRequestCheckpoints(ctx, "routeA", emptyRequestCheckpoint(), []ModelRequestCheckpoint{base}, []int64{head.Seq}); err != nil {
		t.Fatal(err)
	}
	stale := open()

	other := base
	other.Digest = "b"
	if err := open().SaveRequestCheckpoints(ctx, "routeB", emptyRequestCheckpoint(), []ModelRequestCheckpoint{other}, nil); err != nil {
		t.Fatal(err)
	}
	end := ModelRequestCheckpoint{Order: tail.Seq, OpenToolOrder: -1, Digest: "a-tail"}
	if err := stale.SaveRequestCheckpoints(ctx, "routeA", base, []ModelRequestCheckpoint{end}, nil); err != nil {
		t.Fatal(err)
	}
	check := func(view *ModelContextSnapshot, seed string, wantOrder int64, wantDecision SignedReplayDecision) {
		t.Helper()
		latest, err := view.RequestCheckpoint(ctx, seed, -1)
		if err != nil || latest.Order != wantOrder {
			t.Fatalf("checkpoint = %+v, want order %d: %v", latest, wantOrder, err)
		}
		err = view.Walk(ctx, SeqRange{}, func(item ModelContextItem) error {
			if item.Order == head.Seq && item.SignedDecision != wantDecision {
				t.Fatalf("signed replay decision = %v, want %v", item.SignedDecision, wantDecision)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	check(stale, "routeA", head.Seq, SignedReplayKeep)
	current := open()
	check(current, "routeA", -1, SignedReplayDrop)
	check(current, "routeB", head.Seq, SignedReplayDrop)

	if _, err := s.index.db.Exec("DELETE FROM model_request_signed_decision"); err != nil {
		t.Fatal(err)
	}
	check(open(), "routeB", -1, SignedReplayUnknown)
}
