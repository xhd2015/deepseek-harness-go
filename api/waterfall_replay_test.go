package api

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// A question published while nobody is attached must still be answerable by the
// client that connects afterwards.
//
// DSH's gateway re-delivers every pending remote event to a new owner stream
// (packages/api/gateway/src/index.ts, openRemoteEvents). Without the same replay a
// dsh-go ask reaches only whoever happened to be subscribed at the publish instant,
// and every later client opens a stream, receives nothing, and has no eventId to
// send `$events/result` for -- so the answer is never sent at all. That is the bug
// these tests pin.

// askPublishedBeforeAnyClient publishes one question with no subscriber attached
// and returns the running service, the session, and the call id.
func askPublishedBeforeAnyClient(t *testing.T) (*askFixture, *session.Session, questionWaterfall) {
	t.Helper()
	question := `{"questions":[{"id":"mode","question":"Which mode?",` +
		`"options":[{"label":"embed"},{"label":"standalone"}]}]}`
	f := newAskFixture(t, question, "", 0)
	opened := f.createSession(t)
	// The fixture's own feed was subscribed before the ask; drop what it holds so
	// this test observes only a fresh connection.
	promptTurn(t, f, opened, "set up the service")
	frame := waitForQuestionWaterfall(t, f.feed, 10*time.Second)
	return f, opened, frame
}

// A new subscriber receives the frame of the question that is still open.
func TestPendingQuestionIsReplayedToANewStream(t *testing.T) {
	f, opened, _ := askPublishedBeforeAnyClient(t)

	replay := f.service.waterfalls.pendingFrames()
	if len(replay) != 1 {
		t.Fatalf("pending frames = %d, want the one open question", len(replay))
	}
	feed := f.service.events.subscribe(replay)
	defer f.service.events.unsubscribe(feed)

	select {
	case frame := <-feed:
		var decoded questionWaterfall
		if err := json.Unmarshal(frame, &decoded); err != nil {
			t.Fatalf("decode replayed frame: %v", err)
		}
		if decoded.Event != "user-questions/request" || decoded.EventID == "" {
			t.Fatalf("replayed frame = %+v, want a question waterfall with an eventId", decoded)
		}
		// And that eventId is the one that actually settles the ask.
		answerThroughWaterfall(t, f, decoded.EventID, []map[string]any{{
			"id": "mode", "selected": []string{"standalone"},
		}})
		waitForTurnEnd(t, opened, 10*time.Second)
	case <-time.After(3 * time.Second):
		t.Fatal("a stream opened after the publish received no frame: the question cannot be answered")
	}
}

// The replay is empty once the question is settled: a finished ask must not be
// offered again to the next page.
func TestSettledQuestionIsNotReplayed(t *testing.T) {
	f, opened, frame := askPublishedBeforeAnyClient(t)

	answerThroughWaterfall(t, f, frame.EventID, []map[string]any{{
		"id": "mode", "selected": []string{"embed"},
	}})
	waitForTurnEnd(t, opened, 10*time.Second)

	if replay := f.service.waterfalls.pendingFrames(); len(replay) != 0 {
		t.Fatalf("pending frames after settling = %d, want 0", len(replay))
	}
	feed := f.service.events.subscribe(f.service.waterfalls.pendingFrames())
	defer f.service.events.unsubscribe(feed)
	deadline := time.After(300 * time.Millisecond)
	for {
		select {
		case frame := <-feed:
			var decoded questionWaterfall
			if err := json.Unmarshal(frame, &decoded); err != nil {
				t.Fatal(err)
			}
			if decoded.Event == "user-questions/request" {
				t.Fatalf("a settled question was replayed: %s", frame)
			}
		case <-deadline:
			return
		}
	}
}

// Two open questions replay oldest first, so a client that reads only the prefix
// still sees the one that has been waiting longest.
func TestPendingFramesReplayInAskOrder(t *testing.T) {
	g := newWaterfallGate()
	first, _ := g.ask()
	second, _ := g.ask()
	g.attach(first, []byte(`{"eventId":"`+first+`"}`))
	g.attach(second, []byte(`{"eventId":"`+second+`"}`))

	frames := g.pendingFrames()
	if len(frames) != 2 {
		t.Fatalf("frames = %d, want 2", len(frames))
	}
	if string(frames[0]) == string(frames[1]) {
		t.Fatal("the two frames are identical")
	}
	if waterfallSeq(first) >= waterfallSeq(second) {
		t.Fatalf("%s does not precede %s", first, second)
	}
	// The oldest is first.
	var head struct {
		EventID string `json:"eventId"`
	}
	if err := json.Unmarshal(frames[0], &head); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if head.EventID != first {
		t.Fatalf("first replayed frame = %q, want the oldest %q", head.EventID, first)
	}
}

// A cancelled question stops being replayed, and its frame is dropped with it.
func TestCancelledQuestionIsNotReplayed(t *testing.T) {
	g := newWaterfallGate()
	id, _ := g.ask()
	g.attach(id, []byte(`{"eventId":"`+id+`"}`))
	if len(g.pendingFrames()) != 1 {
		t.Fatal("the frame was not recorded")
	}
	g.cancel(id)
	if len(g.pendingFrames()) != 0 {
		t.Fatal("a cancelled question is still replayed")
	}
}
