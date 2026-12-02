package agent

import (
	"context"
	"encoding/json"
	"testing"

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
	turns, steps := runner.queued(opened.ID())
	if turns != 1 || steps != 1 {
		t.Fatalf("queue = %d turn / %d step, want 1/1", turns, steps)
	}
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
	if turns, _ := runner.queued(opened.ID()); turns != 1 {
		t.Fatalf("queued turns = %d, want 1", turns)
	}
	runner.Pause(opened.ID())
	waitIdle(t, runner, opened)
	close(release)
	if turns, _ := runner.queued(opened.ID()); turns != 1 {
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
		turns, steps := runner.queued(opened.ID())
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
