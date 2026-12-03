package agent

import (
	"context"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestQueuedPromptKeepsItsMessageID is the contract the queue strip needs: the
// prompt is accepted under an id before it is visible, and the message it becomes
// carries the same id. Matching on text instead would break the moment two rows
// read the same thing.
func TestQueuedPromptKeepsItsMessageID(t *testing.T) {
	fake := &fakeModel{answer: "ok", block: make(chan struct{})}
	runner, opened := newTestAgent(t, fake)

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "first"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitFor(t, func() bool { return runner.Busy(opened.ID()) })

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "second"}}, RPCID: "rpc-2",
	}) {
		t.Fatal("the second prompt was refused instead of queued")
	}
	nextTurn, nextStep := runner.QueuedPrompts(opened.ID())
	if len(nextTurn) != 1 || len(nextStep) != 0 {
		t.Fatalf("inbox = %d next-turn / %d next-step, want 1/0", len(nextTurn), len(nextStep))
	}
	queued := nextTurn[0]
	if queued.ID == "" || queued.Index != 1 {
		t.Fatalf("queued prompt = %+v", queued)
	}
	if len(queued.Content) != 1 || queued.Content[0].Text != "second" {
		t.Fatalf("queued content = %+v", queued.Content)
	}
	if queued.Source["kind"] != "user" || queued.Source["rpcId"] != "rpc-2" {
		t.Fatalf("queued source = %+v", queued.Source)
	}

	fake.mu.Lock()
	close(fake.block)
	fake.block = nil
	fake.mu.Unlock()
	waitIdle(t, runner, opened)

	var committed []struct {
		ID      string `json:"id"`
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
	}
	for _, event := range opened.Events() {
		if event.Type != session.EventUserMessage {
			continue
		}
		var stored struct {
			ID      string `json:"id"`
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		}
		decode(t, event.Data, &stored)
		committed = append(committed, stored)
	}
	// The first prompt was appended when its turn opened; the queued one lands
	// when the next turn opens, and that is the message the id has to match.
	if len(committed) != 2 {
		t.Fatalf("committed user messages = %d, want 2", len(committed))
	}
	delivered := committed[len(committed)-1]
	if len(delivered.Content) != 1 || delivered.Content[0].Text != "second" {
		t.Fatalf("last committed content = %+v", delivered.Content)
	}
	if delivered.ID != queued.ID {
		t.Fatalf("committed message id = %q, want the queued id %q", delivered.ID, queued.ID)
	}
	if remaining, _ := runner.QueuedPrompts(opened.ID()); len(remaining) != 0 {
		t.Fatalf("the inbox still holds %d prompts after delivery", len(remaining))
	}
}

// TestQueuedPromptsIsEmptyWithoutARunningTurn keeps the read cheap and honest for
// an idle session: an empty inbox is two empty lists, not an error.
func TestQueuedPromptsIsEmptyWithoutARunningTurn(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	nextTurn, nextStep := runner.QueuedPrompts(opened.ID())
	if nextTurn == nil || nextStep == nil {
		t.Fatal("an idle inbox must marshal as empty lists, not null")
	}
	if len(nextTurn) != 0 || len(nextStep) != 0 {
		t.Fatalf("inbox = %d/%d, want 0/0", len(nextTurn), len(nextStep))
	}
}
