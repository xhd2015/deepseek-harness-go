package agent

import (
	"sync"
	"testing"
	"time"
)

// The gate is the one arbiter between an incoming answer and a shutdown. These
// tests pin the three properties the handoff depends on:
//
//  1. an answer either lands before the handoff is claimed or is refused after --
//     never both, never neither;
//  2. sealing is idempotent, so a second end cannot panic on a double close;
//  3. an accepted answer keeps its identity until its result is confirmed, which is
//     what a shutdown barrier waits on.

// An accepted answer moves to in-flight and stays there until confirmed.
func TestGateAcceptedAnswerWaitsForItsResult(t *testing.T) {
	gate := newQuestionGate()
	wait := gate.ask("s1", "c1", -1)

	if !gate.settle(questionKey("s1", "c1"), QuestionReply{Kind: QuestionAnswered}) {
		t.Fatal("the answer was refused while the gate was open")
	}
	<-wait.done
	if wait.fate != qFateAnswered {
		t.Fatalf("fate = %v, want answered", wait.fate)
	}
	if gate.inFlightCount() != 1 {
		t.Fatalf("in-flight = %d, want the accepted answer to still be owed", gate.inFlightCount())
	}

	accepted, waiting := gate.beginHandoff()
	if len(accepted) != 1 || len(waiting) != 0 {
		t.Fatalf("handoff split = %d accepted / %d waiting, want 1/0", len(accepted), len(waiting))
	}
	if accepted[0].Session != "s1" || accepted[0].CallID != "c1" {
		t.Fatalf("accepted = %+v", accepted[0])
	}

	gate.confirmResult(questionKey("s1", "c1"))
	if gate.inFlightCount() != 0 {
		t.Fatalf("in-flight = %d after the result was confirmed, want 0", gate.inFlightCount())
	}
}

// An open wait is handed over, not answered: no result is implied and its waiter
// wakes on the handoff path.
func TestGateOpenWaitIsHandedOverWithoutAnAnswer(t *testing.T) {
	gate := newQuestionGate()
	wait := gate.ask("s1", "c2", -1)

	accepted, waiting := gate.beginHandoff()
	if len(accepted) != 0 || len(waiting) != 1 {
		t.Fatalf("handoff split = %d accepted / %d waiting, want 0/1", len(accepted), len(waiting))
	}
	<-wait.done
	if wait.fate != qFateHandoff {
		t.Fatalf("fate = %v, want handoff", wait.fate)
	}
	if gate.inFlightCount() != 0 {
		t.Fatal("a handed-off wait was counted as an accepted answer")
	}
}

// After the handoff claims the gate, a new answer is refused: the answers already
// inside are the only ones that can still land.
func TestGateRefusesAnAnswerAfterHandoff(t *testing.T) {
	gate := newQuestionGate()
	gate.ask("s1", "c3", -1)
	gate.beginHandoff()

	if gate.settle(questionKey("s1", "c3"), QuestionReply{Kind: QuestionAnswered}) {
		t.Fatal("an answer landed after the gate was claimed for handoff")
	}
	gate.endHandoff()
	// The wait is gone (it was handed over), so reopening does not resurrect it.
	if gate.settle(questionKey("s1", "c3"), QuestionReply{Kind: QuestionAnswered}) {
		t.Fatal("a handed-off wait was revived by reopening the gate")
	}
}

// Sealing twice must not close done twice. This is the panic the fate model exists
// to prevent.
func TestGateSealIsIdempotent(t *testing.T) {
	gate := newQuestionGate()
	wait := gate.ask("s1", "c4", -1)

	gate.mu.Lock()
	first := gate.sealLocked(wait, qFateAnswered, QuestionReply{Kind: QuestionAnswered}, nil)
	second := gate.sealLocked(wait, qFateCancelled, QuestionReply{Kind: QuestionCancelled}, nil)
	gate.mu.Unlock()

	if !first || second {
		t.Fatalf("seal results = %v/%v, want true then false", first, second)
	}
	if wait.fate != qFateAnswered {
		t.Fatalf("fate = %v, want the first seal to stand", wait.fate)
	}
	<-wait.done
}

// The race the design is built around: answers arriving while a handoff is claimed
// must each end up in exactly one bucket.
func TestGateSettleAndHandoffRaceIsDecided(t *testing.T) {
	for attempt := 0; attempt < 200; attempt++ {
		gate := newQuestionGate()
		const callID = "race"
		wait := gate.ask("s1", callID, -1)

		var wg sync.WaitGroup
		wg.Add(2)
		var settled bool
		go func() {
			defer wg.Done()
			settled = gate.settle(questionKey("s1", callID), QuestionReply{Kind: QuestionAnswered})
		}()
		go func() {
			defer wg.Done()
			gate.beginHandoff()
		}()
		wg.Wait()
		<-wait.done

		switch {
		case settled && wait.fate != qFateAnswered:
			t.Fatalf("attempt %d: settle reported success but fate = %v", attempt, wait.fate)
		case settled && gate.inFlightCount() != 1:
			t.Fatalf("attempt %d: a successful settle left %d in flight", attempt, gate.inFlightCount())
		case !settled && wait.fate != qFateHandoff:
			t.Fatalf("attempt %d: settle failed but fate = %v, want handoff", attempt, wait.fate)
		}
	}
}

// Reopening after a failed shutdown accepts answers again, and a rebuilt wait is a
// new object rather than a revived one.
func TestGateReopensWithANewWaitAfterAFailedHandoff(t *testing.T) {
	gate := newQuestionGate()
	old := gate.ask("s1", "c5", -1)
	gate.beginHandoff()
	<-old.done
	gate.endHandoff()

	rebuilt := gate.ask("s1", "c5", -1)
	if rebuilt == old {
		t.Fatal("the rebuilt wait reused the sealed object")
	}
	if !gate.settle(questionKey("s1", "c5"), QuestionReply{Kind: QuestionAnswered}) {
		t.Fatal("the rebuilt wait refused an answer after the gate reopened")
	}
	<-rebuilt.done
	if rebuilt.fate != qFateAnswered {
		t.Fatalf("fate = %v, want answered", rebuilt.fate)
	}
}

// A timed wait still expires on its own clock while the gate is open.
func TestGateTimedWaitStillExpires(t *testing.T) {
	gate := newQuestionGate()
	wait := gate.ask("s1", "c6", 20*time.Millisecond)
	select {
	case <-wait.done:
		if wait.reply.Kind != QuestionTimedOut {
			t.Fatalf("kind = %q, want timed out", wait.reply.Kind)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("the timed wait never expired")
	}
}
