package api

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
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

// An approval that was withdrawn is not replayed either.
//
// This is the same contract as the cancelled question above, and it is the one
// that was missing: `WithdrawQuestion` released its gate entry through
// `waterfalls.cancel`, `WithdrawApproval` published the cancel frame and left the
// entry behind. Every subscriber that connected afterwards was handed the frame of
// a question whose decision was already on disk, so a page drew a card with two
// buttons, and the answer it sent was refused as "no waterfall is waiting".
//
// The test drives the real withdrawer through the runner's own window expiring,
// not `g.cancel`: the defect lived in the difference between those two, and a test
// that calls the gate directly cannot see it.
func TestWithdrawnApprovalIsNotReplayed(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	// The window is what withdraws: no answerer is installed, so the call ends
	// `unavailable` and the runner withdraws it, exactly as a page that never
	// answered would.
	f.runner.SetApprovalWindow(50 * time.Millisecond)

	if got := f.runner.RequestApprovalForTest(opened, "bash", "call-withdraw", "needs more"); got != agent.ApprovalUnavailable {
		t.Fatalf("outcome = %q, want unavailable", got)
	}
	if replay := f.service.waterfalls.pendingFrames(); len(replay) != 0 {
		t.Fatalf("a withdrawn approval is still replayed: %d frame(s)", len(replay))
	}
}

// The frame itself is still announced, so a page already attached drops its card.
//
// Releasing the gate must not be implemented by dropping the cancel frame: a
// consumer that is connected right now learns the question ended from that frame
// alone, and the gate entry is invisible to it.
func TestWithdrawnApprovalStillCancelsTheFrame(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	f.runner.SetApprovalWindow(50 * time.Millisecond)
	feed := f.service.events.subscribe(nil)
	defer f.service.events.unsubscribe(feed)

	if got := f.runner.RequestApprovalForTest(opened, "bash", "call-cancel", "needs more"); got != agent.ApprovalUnavailable {
		t.Fatalf("outcome = %q, want unavailable", got)
	}
	var requested, cancelled string
	deadline := time.After(3 * time.Second)
	for requested == "" || cancelled == "" {
		select {
		case raw := <-feed:
			var frame struct {
				Type    string `json:"type"`
				Event   string `json:"event"`
				EventID string `json:"eventId"`
			}
			if json.Unmarshal(raw, &frame) != nil {
				continue
			}
			switch {
			case frame.Type == "waterfall" && frame.Event == "approval/request":
				requested = frame.EventID
			case frame.Type == "cancel":
				cancelled = frame.EventID
			}
		case <-deadline:
			t.Fatalf("requested=%q cancelled=%q: the withdraw did not announce itself", requested, cancelled)
		}
	}
	if requested != cancelled {
		t.Fatalf("the cancel names %q, want the approval frame %q", cancelled, requested)
	}
}

// After a withdraw, a late answer is refused instead of reporting success.
//
// `$events/result` answers "no waterfall is waiting" for an event id it no longer
// holds. A page that replayed the card and sent its decision must learn that, or it
// believes it decided something.
func TestWithdrawnApprovalRejectsALateAnswer(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	f.runner.SetApprovalWindow(50 * time.Millisecond)
	feed := f.service.events.subscribe(nil)
	defer f.service.events.unsubscribe(feed)

	if got := f.runner.RequestApprovalForTest(opened, "bash", "call-late", "needs more"); got != agent.ApprovalUnavailable {
		t.Fatalf("outcome = %q, want unavailable", got)
	}
	var requested string
	deadline := time.After(3 * time.Second)
	for requested == "" {
		select {
		case raw := <-feed:
			var frame struct {
				Type    string `json:"type"`
				Event   string `json:"event"`
				EventID string `json:"eventId"`
			}
			if json.Unmarshal(raw, &frame) == nil && frame.Type == "waterfall" && frame.Event == "approval/request" {
				requested = frame.EventID
			}
		case <-deadline:
			t.Fatal("no approval frame was published")
		}
	}
	f.invoke(t, "$events/result", map[string]any{
		"clientId": "test-page",
		"eventId":  requested,
		"outcome":  map[string]any{"kind": "result", "value": "allowed-once"},
	}).mustFail(t, CodeNotFound)
}
