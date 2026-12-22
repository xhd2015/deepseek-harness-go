package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// appendClosedDanglingTurn writes the shape #1620 carries: a closed turn whose
// assistant message named a tool call that never got a tool/call row or a
// tool/result, followed by a later user turn.
func appendClosedDanglingTurn(t *testing.T, opened *session.Session, callID string) {
	t.Helper()
	if _, err := opened.Append(session.EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(session.EventStepStart, map[string]any{"turn": 1, "step": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"id":   "msg-dangling",
			"role": "assistant",
			"content": []any{
				map[string]any{"type": "tool-call", "id": callID, "name": "bash", "arguments": `{"command":"df -h"}`},
			},
			"source": map[string]any{"kind": "model", "provider": "p", "model": "m"},
		},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(session.EventStepEnd, map[string]any{"turn": 1, "step": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(session.EventTurnEnd, map[string]any{"turn": 1, "reason": map[string]any{"kind": "interrupted"}}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(session.EventTurnStart, map[string]any{"turn": 2}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(session.EventStepStart, map[string]any{"turn": 2, "step": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(session.EventUserMessage, map[string]any{
		"id":      "msg-resume",
		"role":    "user",
		"content": []any{map[string]any{"type": "text", "text": "resume"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatal(err)
	}
}

func TestReconcileUnansweredToolCallsInsertsResults(t *testing.T) {
	messages := []llm.Message{
		{Role: "system", Content: "system"},
		{Role: "user", Content: "check disk"},
		{Role: "assistant", Blocks: []llm.ContentBlock{
			{Type: "tool-call", ID: "call-a", Name: "bash", Arguments: "{}"},
			{Type: "tool-call", ID: "call-b", Name: "read", Arguments: "{}"},
		}},
		{Role: "tool", ToolCallID: "call-a", Content: "ok"},
		{Role: "user", Content: "resume"},
	}
	started := map[string]bool{"call-a": true}
	got, sources := reconcileToolCallMessages(messages, []int64{-1, 1, 2, 3, 4}, started)
	if len(got) != 6 {
		t.Fatalf("messages = %d (%v), want one synthetic result for call-b", len(got), messageRoles(got))
	}
	if len(sources) != len(got) {
		t.Fatalf("sources = %d, want one per message (%d)", len(sources), len(got))
	}
	if got[3].Role != "tool" || got[3].ToolCallID != "call-a" {
		t.Fatalf("message 3 = %+v, want the existing call-a result", got[3])
	}
	if got[4].Role != "tool" || got[4].ToolCallID != "call-b" || !got[4].IsError {
		t.Fatalf("message 4 = %+v, want the synthetic call-b result", got[4])
	}
	if !strings.Contains(got[4].Content, "before the Harness recorded it as started") {
		t.Fatalf("not-started wording missing: %q", got[4].Content)
	}
	if got[5].Role != "user" || got[5].Content != "resume" {
		t.Fatalf("message 5 = %+v, want the user message after the synthetic result", got[5])
	}
	if sources[4] != 2 {
		t.Fatalf("synthetic source = %d, want the assistant message seq 2", sources[4])
	}

	// A call that has a tool/call row uses the unknown-outcome wording.
	got, _ = reconcileToolCallMessages([]llm.Message{
		{Role: "assistant", Blocks: []llm.ContentBlock{{Type: "tool-call", ID: "call-s", Name: "bash"}}},
		{Role: "user", Content: "resume"},
	}, []int64{7, 8}, map[string]bool{"call-s": true})
	if len(got) != 3 || !strings.Contains(got[1].Content, "was interrupted after it was recorded") || got[2].Role != "user" {
		t.Fatalf("started wording = %+v, want the unknown-outcome guidance before the user message", got)
	}

	// A valid history is returned unchanged.
	valid := []llm.Message{
		{Role: "assistant", Blocks: []llm.ContentBlock{{Type: "tool-call", ID: "call-a", Name: "bash"}}},
		{Role: "tool", ToolCallID: "call-a", Content: "ok"},
		{Role: "user", Content: "next"},
	}
	got, gotSources := reconcileToolCallMessages(valid, []int64{1, 2, 3}, nil)
	if len(got) != len(valid) {
		t.Fatalf("valid history length = %d, want %d", len(got), len(valid))
	}
	if len(gotSources) != len(got) {
		t.Fatalf("valid sources = %d, want %d", len(gotSources), len(got))
	}
}

func TestBuildHistoryReconcilesAClosedDanglingTurn(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	appendClosedDanglingTurn(t, opened, "call-dangle")
	ctx := context.Background()

	messages, sources, err := runner.buildHistoryChecked(ctx, opened, session.SeqRange{})
	if err != nil {
		t.Fatalf("buildHistoryChecked: %v", err)
	}
	if len(messages) != len(sources) {
		t.Fatalf("messages = %d, sources = %d; want one source per message", len(messages), len(sources))
	}
	index := -1
	for i, message := range messages {
		if message.Role == "assistant" && len(toolCallIDsOf(message)) == 1 {
			index = i
			break
		}
	}
	if index < 0 {
		t.Fatalf("no assistant tool-call message found: %v", messageRoles(messages))
	}
	if index+1 >= len(messages) {
		t.Fatalf("assistant tool-call is the last message")
	}
	synthetic := messages[index+1]
	if synthetic.Role != "tool" || synthetic.ToolCallID != "call-dangle" || !synthetic.IsError {
		t.Fatalf("message after assistant = %+v, want a synthetic call-dangle tool result", synthetic)
	}
	if !strings.Contains(synthetic.Content, "before the Harness recorded it as started") {
		t.Fatalf("synthetic wording = %q", synthetic.Content)
	}
	if index+2 >= len(messages) || messages[index+2].Role != "user" || messages[index+2].Content != "resume" {
		t.Fatalf("message after synthetic = %+v, want the user resume", messages[index+2])
	}

	// Runner.History is the same model-visible list.
	history := runner.History(opened)
	if len(history) != len(messages) {
		t.Fatalf("History returned %d messages, want %d", len(history), len(messages))
	}
}

func TestModelRequestCarriesSyntheticToolResult(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	appendClosedDanglingTurn(t, opened, "call-dangle")
	ctx := context.Background()

	frame, err := runner.openRequestContext(ctx, opened, "system", nil, session.SeqRange{}, "")
	if err != nil {
		t.Fatalf("openRequestContext: %v", err)
	}
	defer frame.close()
	if err := frame.measureRequest(ctx, false); err != nil {
		t.Fatalf("measureRequest: %v", err)
	}
	var sent []llm.Message
	if err := frame.source(ctx, func(message llm.Message) error {
		sent = append(sent, message)
		return nil
	}); err != nil {
		t.Fatalf("source: %v", err)
	}
	if got := unresolvedToolCalls(sent); len(got) != 0 {
		t.Fatalf("request still carries unanswered tool calls: %v (%v)", got, messageRoles(sent))
	}

	// The wire encoder must emit a matching tool result in the protocol body and
	// accept the response; a dangling tool_call would be refused here.
	var body struct {
		Messages []json.RawMessage `json:"messages"`
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n"))
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	t.Cleanup(server.Close)
	client := llm.New(llm.Config{BaseURL: server.URL, Model: "fake-model", APIKey: "k", Protocol: llm.ProtocolOpenAIChat})
	if _, err := client.StreamSource(ctx, llm.Request{Model: "fake-model"}, frame.wireSystem, frame.source, nil); err != nil {
		t.Fatalf("StreamSource: %v", err)
	}
	raw, _ := json.Marshal(body.Messages)
	if !strings.Contains(string(raw), `"tool_call_id":"call-dangle"`) {
		t.Fatalf("wire body has no result for call-dangle: %s", raw)
	}
}

func messageRoles(messages []llm.Message) []string {
	out := make([]string, 0, len(messages))
	for _, message := range messages {
		out = append(out, message.Role)
	}
	return out
}

// unresolvedToolCalls lists tool-call IDs with no following tool result.
func unresolvedToolCalls(messages []llm.Message) []string {
	return unansweredToolCallIDs(messages)
}
