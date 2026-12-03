package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestSummaryReplaysTheConversationPrefix pins the shape DSH's summarizer sends:
// the conversation's own system prompt, the span as messages, and the compaction
// instruction as the final user message — which is what makes the call a prefix of
// the last request and reuses its cache.
func TestSummaryReplaysTheConversationPrefix(t *testing.T) {
	var captured map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&captured)
		w.Header().Set("Content-Type", "text/event-stream")
		events := []string{
			`{"type":"message_start","message":{"model":"m"}}`,
			`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"## Current Work\n- probing"}}`,
			`{"type":"content_block_stop","index":0}`,
			`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`,
			`{"type":"message_stop"}`,
		}
		for _, event := range events {
			_, _ = w.Write([]byte("event: test\ndata: " + event + "\n\n"))
		}
	}))
	defer server.Close()

	catalog := &modelconfig.Catalog{
		Default: modelconfig.Selection{Provider: "p", Model: "m"},
		Providers: []modelconfig.Provider{{
			ID: "p", Name: "p", Protocol: "anthropic-messages",
			Models: []modelconfig.Model{{ID: "m", Name: "m", ContextWindow: 500_000}},
		}},
	}
	store := newTestStore(t)
	runner := New(Config{
		Clients: map[string]*llm.Client{routeKey("p", "m"): llm.New(llm.Config{
			BaseURL: server.URL, APIKey: "k", Model: "m", Protocol: llm.ProtocolAnthropicMessages,
		})},
		Catalog: catalog,
		Store:   store,
	})
	opened := newTestSession(t, store)
	userEvent, err := opened.Append(session.EventUserMessage, map[string]any{
		"role": "user", "id": "u1",
		"content": []any{map[string]any{"type": "text", "text": "hello there"}},
		"source":  map[string]any{"kind": "user"},
	})
	if err != nil {
		t.Fatal(err)
	}
	assistantEvent, err := opened.Append(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"role":    "assistant",
			"content": []any{map[string]any{"type": "text", "text": "an answer"}},
			"source":  map[string]any{"provider": "p", "model": "m"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	text, err := runner.SummarizeSpan(context.Background(), opened, session.SeqRange{Start: userEvent.Seq, End: assistantEvent.Seq})
	if err != nil {
		t.Fatalf("SummarizeSpan: %v", err)
	}
	if !strings.HasPrefix(text, checkpointPreamble) || !strings.Contains(text, summaryOpenTag) ||
		!strings.Contains(text, summaryCloseTag) {
		t.Fatalf("summary is not framed as a checkpoint: %q", text)
	}
	if captured["model"] != "m" {
		t.Fatalf("model = %v, want the answered route m", captured["model"])
	}
	messages, _ := captured["messages"].([]any)
	if len(messages) < 3 {
		t.Fatalf("messages = %d, want system + span + instruction", len(messages))
	}
	// The Anthropic encoder carries the system prompt in its own field, so the
	// conversation's prefix is that field plus the span's turns.
	if system, _ := captured["system"].(string); strings.TrimSpace(system) == "" {
		t.Fatalf("no system prompt replayed: %v", captured["system"])
	}
	first, _ := messages[0].(map[string]any)
	if first["role"] != "user" {
		t.Fatalf("first message = %v, want the span's first turn", first["role"])
	}
	last, _ := messages[len(messages)-1].(map[string]any)
	blocks, _ := last["content"].([]any)
	block, _ := blocks[0].(map[string]any)
	if block["text"] != compactionInstruction {
		t.Fatalf("last message is not the compaction instruction: %v", block["text"])
	}
}
