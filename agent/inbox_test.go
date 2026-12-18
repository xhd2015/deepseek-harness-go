package agent

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestQueueModePicksTheQueue: "queue" waits for the next turn, "steer" for the next
// step boundary -- DSH's two inbox queues.
func TestQueueModePicksTheQueue(t *testing.T) {
	runner, opened, model := newTitleFixture(t, "Name")
	release := make(chan struct{})
	model.block = release
	defer func() { close(release) }()

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "first"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("the first prompt was refused")
	}
	waitUntil(t, func() bool { return runner.Running(opened.ID()) })

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "later"}}, RPCID: "rpc-2",
		Mode: QueueNextTurn,
	}) {
		t.Fatal("a queued prompt was refused")
	}
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "now"}}, RPCID: "rpc-3",
		Mode: QueueNextStep,
	}) {
		t.Fatal("a steered prompt was refused")
	}
	// Assert on where each mode landed, not on the counts: the turn is delivering
	// its own opening prompt at the same time, and that claim must not decide this.
	nextTurn, nextStep := runner.QueuedPrompts(opened)
	if len(nextTurn) == 0 || lastQueuedText(t, nextTurn) != "later" {
		t.Fatalf("next-turn = %v, want the queued prompt", nextTurn)
	}
	if len(nextStep) == 0 || lastQueuedText(t, nextStep) != "now" {
		t.Fatalf("next-step = %v, want the steered prompt", nextStep)
	}
}

// lastQueuedText reads the text of the newest queued prompt.
func lastQueuedText(t *testing.T, prompts []QueuedPrompt) string {
	t.Helper()
	message := prompts[len(prompts)-1]
	if len(message.Content) == 0 {
		return ""
	}
	block, ok := message.Content[0].(map[string]any)
	if !ok {
		return ""
	}
	text, _ := block["text"].(string)
	return text
}

// waitForQueue waits until the inbox settles on the given counts.
//
// A prompt is appended when it is accepted and claimed when its turn opens, so the
// instant after a send is not the instant to assert on: the queue still holds the
// prompt that is about to be delivered.
func waitForQueue(t *testing.T, runner *Runner, opened *session.Session, turns, steps int) {
	t.Helper()
	waitFor(t, func() bool {
		gotTurns, gotSteps := runner.queued(opened)
		return gotTurns == turns && gotSteps == steps
	})
}

// TestPauseKeepsTheQueue: suspending a turn must not discard input the reader already
// sent, which is what keepInbox means in DSH's cancel.
func TestPauseKeepsTheQueue(t *testing.T) {
	runner, opened, model := newTitleFixture(t, "Name")
	release := make(chan struct{})
	model.block = release

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "first"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("the first prompt was refused")
	}
	waitUntil(t, func() bool { return runner.Running(opened.ID()) })
	runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "queued"}}, RPCID: "rpc-2",
	})
	waitForQueue(t, runner, opened, 1, 0)
	runner.Pause(opened.ID())
	waitIdle(t, runner, opened)
	close(release)
	if turns, _ := runner.queued(opened); turns != 1 {
		t.Fatalf("pausing dropped the queue: %d turns left", turns)
	}
}

// TestSteeredPromptOutlivingItsTurnIsNotDropped: a steer that misses the step
// boundary runs as the next turn instead of being lost.
func TestSteeredPromptOutlivingItsTurnIsNotDropped(t *testing.T) {
	runner, opened, model := newTitleFixture(t, "Name")
	release := make(chan struct{})
	model.block = release

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "first"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("the first prompt was refused")
	}
	waitUntil(t, func() bool { return runner.Running(opened.ID()) })
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "steered"}}, RPCID: "rpc-2",
		Mode: QueueNextStep,
	}) {
		t.Fatal("a steered prompt was refused")
	}
	close(release)
	model.setBlock(nil)
	waitIdle(t, runner, opened)
	waitUntil(t, func() bool {
		turns, steps := runner.queued(opened)
		return turns == 0 && steps == 0
	})

	sawSteered := false
	for _, event := range opened.Events() {
		if event.Type != session.EventUserMessage {
			continue
		}
		var stored struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		for _, block := range stored.Content {
			if block.Text == "steered" {
				sawSteered = true
			}
		}
	}
	if !sawSteered {
		t.Fatal("the steered prompt was never committed")
	}
}

// TestUpdateQueueSteerWakesARunningWait: steering a queued row through
// session/updateQueue must wake the running step the same way a steer prompt
// does, so a long tool yields to the background instead of finishing first.
func TestUpdateQueueSteerWakesARunningWait(t *testing.T) {
	runner, opened, model := newTitleFixture(t, "Name")
	release := make(chan struct{})
	model.block = release
	defer func() { close(release) }()

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "first"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("the first prompt was refused")
	}
	waitUntil(t, func() bool { return runner.Running(opened.ID()) })
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "steer me"}}, RPCID: "rpc-2",
		Mode: QueueNextTurn,
	}) {
		t.Fatal("a queued prompt was refused")
	}
	waitForQueue(t, runner, opened, 1, 0)
	state, err := opened.InboxState()
	if err != nil {
		t.Fatalf("InboxState: %v", err)
	}
	if len(state.NextTurn) != 1 {
		t.Fatalf("next-turn = %+v, want one queued prompt", state.NextTurn)
	}
	itemID := state.NextTurn[0].ID

	wait, pending := runner.registerYieldWait(opened)
	if pending {
		t.Fatal("a next-step message was reported before the steer")
	}
	if err := runner.UpdateQueue(opened, itemID, "steer", nil); err != nil {
		t.Fatalf("UpdateQueue steer: %v", err)
	}
	select {
	case <-wait:
	case <-time.After(2 * time.Second):
		t.Fatal("UpdateQueue steer did not wake the running wait")
	}
	nextTurn, nextStep := runner.QueuedPrompts(opened)
	if len(nextTurn) != 0 || len(nextStep) != 1 || nextStep[0].ID != itemID {
		t.Fatalf("after steer: next-turn=%+v next-step=%+v", nextTurn, nextStep)
	}
	// Repeating the steer of a row already in next-step is idempotent.
	if err := runner.UpdateQueue(opened, itemID, "steer", nil); err != nil {
		t.Fatalf("repeated UpdateQueue steer: %v", err)
	}
}

// TestPromptRequestIDIsIdempotent: the same RPC id does not queue or commit a
// second message, whether the first is still queued or already committed.
func TestPromptRequestIDIsIdempotent(t *testing.T) {
	fake := &fakeModel{answer: "Hello from the fake model."}
	runner, opened := newTestAgent(t, fake)

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hello"}}, RPCID: "rpc-once",
	}) {
		t.Fatal("the first prompt was refused")
	}
	waitIdle(t, runner, opened)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hello"}}, RPCID: "rpc-once",
	}) {
		t.Fatal("a repeated prompt was refused")
	}
	waitIdle(t, runner, opened)
	count := 0
	for _, event := range opened.Events(session.EventUserMessage) {
		var payload struct {
			Source struct {
				RPCID string `json:"rpcId"`
			} `json:"source"`
		}
		if json.Unmarshal(event.Data, &payload) == nil && payload.Source.RPCID == "rpc-once" {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("committed user messages for rpc-once = %d, want 1", count)
	}
}

// TestPromptRequestIDIdempotentWhileQueued: a repeated rpc id while a turn runs
// does not add a second queued row.
func TestPromptRequestIDIdempotentWhileQueued(t *testing.T) {
	runner, opened, model := newTitleFixture(t, "Name")
	release := make(chan struct{})
	model.block = release
	defer func() { close(release) }()

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "first"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("the first prompt was refused")
	}
	waitUntil(t, func() bool { return runner.Running(opened.ID()) })
	for i := 0; i < 2; i++ {
		if !runner.Start(context.Background(), PromptRequest{
			Session: opened, Content: []ContentPart{{Type: "text", Text: "queued"}}, RPCID: "rpc-q",
			Mode: QueueNextTurn,
		}) {
			t.Fatalf("queued prompt %d was refused", i+1)
		}
	}
	waitForQueue(t, runner, opened, 1, 0)
}
