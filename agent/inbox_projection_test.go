package agent

import (
	"context"
	"net/http/httptest"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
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
	// The turn claims its prompt when it opens, so the queue settles to the
	// prompt that is still waiting rather than to the one being delivered.
	var queued QueuedPrompt
	waitFor(t, func() bool {
		nextTurn, nextStep := runner.QueuedPrompts(opened)
		if len(nextTurn) != 1 || len(nextStep) != 0 {
			return false
		}
		queued = nextTurn[0]
		return true
	})
	if queued.ID == "" || queued.Index != 1 {
		t.Fatalf("queued prompt = %+v", queued)
	}
	if len(queued.Content) != 1 {
		t.Fatalf("queued content = %+v", queued.Content)
	}
	if block, ok := queued.Content[0].(map[string]any); !ok || block["text"] != "second" {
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
		// Injected context is a user-role message too; this test is about the
		// prompts a person queued.
		if event.Type != session.EventUserMessage || sourceKindOf(event) != "user" {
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
		t.Fatalf("committed user messages = %d, want 2 (events: %v)", len(committed), typesOf(opened.Events()))
	}
	delivered := committed[len(committed)-1]
	if len(delivered.Content) != 1 || delivered.Content[0].Text != "second" {
		t.Fatalf("last committed content = %+v", delivered.Content)
	}
	if delivered.ID != queued.ID {
		t.Fatalf("committed message id = %q, want the queued id %q", delivered.ID, queued.ID)
	}
	if remaining, _ := runner.QueuedPrompts(opened); len(remaining) != 0 {
		t.Fatalf("the inbox still holds %d prompts after delivery", len(remaining))
	}
}

// TestQueuedPromptsIsEmptyWithoutARunningTurn keeps the read cheap and honest for
// an idle session: an empty inbox is two empty lists, not an error.
func TestQueuedPromptsIsEmptyWithoutARunningTurn(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	nextTurn, nextStep := runner.QueuedPrompts(opened)
	if nextTurn == nil || nextStep == nil {
		t.Fatal("an idle inbox must marshal as empty lists, not null")
	}
	if len(nextTurn) != 0 || len(nextStep) != 0 {
		t.Fatalf("inbox = %d/%d, want 0/0", len(nextTurn), len(nextStep))
	}
}

// TestQueuedPromptSurvivesRestart is what the event-sourced inbox buys: the work
// waiting behind a turn is on the session log, not in the driver that wrote it, so
// a process that stops and starts again reports the same queue.
func TestQueuedPromptSurvivesRestart(t *testing.T) {
	fake := &fakeModel{answer: "ok", block: make(chan struct{})}
	server := httptest.NewServer(fake)
	t.Cleanup(server.Close)
	dir := t.TempDir()
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(dir, "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	runner := New(Config{
		Client:               llm.New(llm.Config{BaseURL: server.URL, Model: "fake-model", APIKey: "k"}),
		Provider:             "fake-provider",
		Model:                "fake-model",
		DisableTitleProvider: true,
	})
	t.Cleanup(runner.Close)

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "first"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitFor(t, func() bool { return runner.Busy(opened.ID()) })
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "waiting"}}, RPCID: "rpc-2",
	}) {
		t.Fatal("the second prompt was refused instead of queued")
	}
	var queued QueuedPrompt
	waitFor(t, func() bool {
		nextTurn, _ := runner.QueuedPrompts(opened)
		if len(nextTurn) != 1 {
			return false
		}
		queued = nextTurn[0]
		return true
	})
	runner.Close()
	id := opened.ID()
	_ = opened.Close()

	// A second process opens the same log and reads the queue from it.
	reopened, err := store.Open(id)
	if err != nil {
		t.Fatalf("reopen session: %v", err)
	}
	t.Cleanup(func() { _ = reopened.Close() })
	restarted := New(Config{Provider: "fake-provider", Model: "fake-model", DisableTitleProvider: true})
	t.Cleanup(restarted.Close)
	nextTurn, nextStep := restarted.QueuedPrompts(reopened)
	if len(nextTurn) != 1 || len(nextStep) != 0 {
		t.Fatalf("after restart: %d next-turn / %d next-step, want 1/0", len(nextTurn), len(nextStep))
	}
	if nextTurn[0].ID != queued.ID {
		t.Fatalf("restored id = %q, want %q", nextTurn[0].ID, queued.ID)
	}
}

// TestBacklogRunsBeforeANewPrompt pins the FIFO the queue promises: work a previous
// process left pending goes out before the prompt that arrives now, and each turn
// commits the message it claimed — id and text from the same row, never mixed.
func TestBacklogRunsBeforeANewPrompt(t *testing.T) {
	fake := &fakeModel{answer: "ok"}
	runner, opened := newTestAgent(t, fake)

	// A backlog an earlier process left behind: two messages, already queued.
	backlog := make([]session.InboxMessage, 0, 2)
	for _, text := range []string{"a", "b"} {
		backlog = append(backlog, session.InboxMessage{
			ID:      "old-" + text,
			Role:    "user",
			Content: []any{map[string]any{"type": "text", "text": text}},
			Source:  map[string]any{"kind": "user"},
		})
	}
	if _, err := opened.Append(session.EventAgentInboxSpliced, session.InboxSplice{
		Target: session.InboxNextTurn, Start: 0, Inserted: backlog,
	}); err != nil {
		t.Fatal(err)
	}

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "c"}}, RPCID: "rpc-c",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	var texts []string
	var ids []string
	for _, event := range opened.Events() {
		if event.Type != session.EventUserMessage || sourceKindOf(event) != "user" {
			continue
		}
		var stored struct {
			ID      string `json:"id"`
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		}
		decode(t, event.Data, &stored)
		if len(stored.Content) == 0 || stored.Content[0].Type != "text" {
			continue
		}
		texts = append(texts, stored.Content[0].Text)
		ids = append(ids, stored.ID)
	}
	if len(texts) != 3 || texts[0] != "a" || texts[1] != "b" || texts[2] != "c" {
		t.Fatalf("turn order = %v, want the backlog first", texts)
	}
	if ids[0] != "old-a" || ids[1] != "old-b" {
		t.Fatalf("backlog ids = %v, want the queued ids", ids[:2])
	}
}
