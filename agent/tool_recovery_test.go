package agent

import (
	"context"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestEveryCommittedToolCallGetsAResult is DSH's ToolCallRecovery guarantee: a step
// that ends early must not leave a tool/call without a tool/result, because the next
// request would carry a call the model never got an answer to.
func TestEveryCommittedToolCallGetsAResult(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	blocks := []llm.ContentBlock{
		{Type: "tool-call", ID: "call-1", Name: "bash", Arguments: `{"command":"true"}`},
		{Type: "tool-call", ID: "call-2", Name: "read", Arguments: `{"path":"/etc/hosts"}`},
	}
	recovery := newStepToolRecovery(blocks)
	calls, err := runner.appendToolCalls(opened, 1, 1, blocks)
	if err != nil {
		t.Fatal(err)
	}
	if len(calls) != 2 {
		t.Fatalf("committed %d calls, want 2", len(calls))
	}
	for _, call := range calls {
		recovery.markStarted(call.block.ID, call.seq)
	}
	// Only the first one got a result before the step ended.
	for _, call := range calls[:1] {
		runner.appendToolResult(opened, 1, 1, call, runner.executeTool(context.Background(), opened, call))
	}
	if err := runner.settleToolRecovery(opened, 1, 1, recovery); err != nil {
		t.Fatal(err)
	}

	answered := map[int64]bool{}
	for _, event := range opened.Events() {
		if event.Type != session.EventToolResult {
			continue
		}
		for _, source := range event.SourceEventSeqs {
			answered[source] = true
		}
	}
	for _, call := range calls {
		if !answered[call.seq] {
			t.Fatalf("call %s (seq %d) has no result", call.block.ID, call.seq)
		}
	}
	// Recovery is idempotent: a call that already has a result is not answered twice.
	before := 0
	for _, event := range opened.Events() {
		if event.Type == session.EventToolResult {
			before++
		}
	}
	if err := runner.settleToolRecovery(opened, 1, 1, recovery); err != nil {
		t.Fatal(err)
	}
	after := 0
	for _, event := range opened.Events() {
		if event.Type == session.EventToolResult {
			after++
		}
	}
	if after != before {
		t.Fatalf("a second recovery wrote %d extra results", after-before)
	}
}

// TestStepRecoveryAnswersCallsWithoutCallRows covers the disk-full shape: the
// assistant message named two calls, only one tool/call row landed, and neither
// has a result. The started call must be marked unknown outcome; the call with no
// row must be answered as never started. Neither row may be written twice.
func TestStepRecoveryAnswersCallsWithoutCallRows(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	if _, err := opened.Append(session.EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(session.EventStepStart, map[string]any{"turn": 1, "step": 1}); err != nil {
		t.Fatal(err)
	}
	blocks := []llm.ContentBlock{
		{Type: "tool-call", ID: "call-1", Name: "bash", Arguments: `{"command":"true"}`},
		{Type: "tool-call", ID: "call-2", Name: "bash", Arguments: `{"command":"true"}`},
	}
	if _, err := opened.Append(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{"content": []any{
			map[string]any{"type": "tool-call", "id": "call-1", "name": "bash", "arguments": `{"command":"true"}`},
			map[string]any{"type": "tool-call", "id": "call-2", "name": "bash", "arguments": `{"command":"true"}`},
		}},
	}); err != nil {
		t.Fatal(err)
	}
	recovery := newStepToolRecovery(blocks)
	call, err := opened.Append(session.EventToolCall, map[string]any{
		"turn": 1, "step": 1, "callId": "call-1", "name": "bash", "arguments": `{"command":"true"}`,
	})
	if err != nil {
		t.Fatal(err)
	}
	recovery.markStarted("call-1", call.Seq)
	if err := runner.settleToolRecovery(opened, 1, 1, recovery); err != nil {
		t.Fatal(err)
	}

	got := toolResultsByCallID(t, opened)
	if len(got) != 2 {
		t.Fatalf("results = %v, want one result for each call", got)
	}
	if got["call-1"] != session.ToolOutcomeUnknown {
		t.Errorf("call-1 code = %q, want %s", got["call-1"], session.ToolOutcomeUnknown)
	}
	if got["call-2"] != session.ToolNotStarted {
		t.Errorf("call-2 code = %q, want %s", got["call-2"], session.ToolNotStarted)
	}
	// A second pass must not add rows: started calls are index-checked and the
	// not-started ones are remembered by the recovery.
	count := len(opened.Events())
	if err := runner.settleToolRecovery(opened, 1, 1, recovery); err != nil {
		t.Fatal(err)
	}
	if len(opened.Events()) != count {
		t.Fatalf("second recovery wrote %d extra events", len(opened.Events())-count)
	}
}

// TestDriveAnswersToolCallsWhenCallAppendFails drives the turn loop with the
// first tool/call row committed and the second one failing, exactly as a full
// disk does. Every tool-call block of the assistant message must be answered
// before the step closes.
func TestDriveAnswersToolCallsWhenCallAppendFails(t *testing.T) {
	model := &scriptedModel{bodies: []string{
		"data: " + `{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"true\"}"}}]}}]}` + "\n\n" +
			"data: " + `{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call-2","type":"function","function":{"name":"bash","arguments":"{\"command\":\"true\"}"}}]}}]}` + "\n\n" +
			"data: " + `{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}` + "\n\n" +
			"data: [DONE]\n\n",
		"data: " + `{"choices":[{"delta":{"content":"should not be reached"}}]}` + "\n\n" +
			"data: " + `{"choices":[{"delta":{},"finish_reason":"stop"}]}` + "\n\n" +
			"data: [DONE]\n\n",
	}}
	server := httptest.NewServer(model)
	t.Cleanup(server.Close)
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = opened.Close() })
	runner := New(Config{
		Client:               llm.New(llm.Config{BaseURL: server.URL, Model: "fake-model", APIKey: "k"}),
		Provider:             "fake-provider",
		Model:                "fake-model",
		DisableTitleProvider: true,
	})
	t.Cleanup(runner.Close)
	callsWritten := 0
	runner.appendToolCallEvent = func(sess *session.Session, data map[string]any) (session.Event, error) {
		callsWritten++
		if callsWritten == 2 {
			return session.Event{}, errors.New("write /session.v4.jsonl: no space left on device")
		}
		return sess.Append(session.EventToolCall, data)
	}

	runTurn(t, runner, opened, "check disk")

	if callsWritten != 2 {
		t.Fatalf("tool/call writes attempted = %d, want 2", callsWritten)
	}
	got := toolResultsByCallID(t, opened)
	if len(got) != 2 {
		t.Fatalf("tool results = %v, want call-1 and call-2 answered", got)
	}
	if got["call-1"] != session.ToolOutcomeUnknown || got["call-2"] != session.ToolNotStarted {
		t.Fatalf("result codes = %v, want call-1 %s and call-2 %s", got, session.ToolOutcomeUnknown, session.ToolNotStarted)
	}
	// Both results must precede the step/end so the step is never closed with a
	// dangling tool-call block.
	seqs := map[string]int64{}
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventAssistantMessage:
			seqs["assistant"] = event.Seq
		case session.EventToolResult:
			var stored struct {
				Message struct {
					ToolCallID string `json:"toolCallId"`
				} `json:"message"`
			}
			if err := json.Unmarshal(event.Data, &stored); err == nil {
				seqs[stored.Message.ToolCallID] = event.Seq
			}
		case session.EventStepEnd:
			seqs["step-end"] = event.Seq
		}
	}
	if !(seqs["assistant"] < seqs["call-1"] && seqs["call-1"] < seqs["step-end"] &&
		seqs["call-2"] > seqs["assistant"] && seqs["call-2"] < seqs["step-end"]) {
		t.Fatalf("event seqs = %v, want assistant < results < step/end", seqs)
	}
	if model.steps() != 1 {
		t.Fatalf("model called %d times, want 1 (the turn ends on the append failure)", model.steps())
	}
}

// toolResultsByCallID returns each answered call's error code.
func toolResultsByCallID(t *testing.T, opened *session.Session) map[string]string {
	t.Helper()
	out := map[string]string{}
	for _, event := range opened.Events() {
		if event.Type != session.EventToolResult {
			continue
		}
		var stored struct {
			Message struct {
				ToolCallID string `json:"toolCallId"`
			} `json:"message"`
			Error struct {
				Code string `json:"code"`
			} `json:"error"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			t.Fatalf("decode tool result: %v", err)
		}
		out[stored.Message.ToolCallID] = stored.Error.Code
	}
	return out
}
