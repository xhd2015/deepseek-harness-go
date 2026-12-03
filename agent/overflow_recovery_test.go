package agent

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// overflowModel refuses the first requests with a context-window overflow, then
// answers, recording how many prompts it saw.
type overflowModel struct {
	mu       sync.Mutex
	refusals int
	requests int
}

func (m *overflowModel) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.requests++
	refuse := m.refusals > 0
	if refuse {
		m.refusals--
	}
	m.mu.Unlock()
	if refuse {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"code":"invalid-argument","error":"prompt is too long: 506814 tokens > 500000 tokens"}`))
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = w.Write([]byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"m\"}}\n\n"))
	_, _ = w.Write([]byte("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"))
	_, _ = w.Write([]byte("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n"))
	_, _ = w.Write([]byte("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"))
	_, _ = w.Write([]byte("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n"))
	_, _ = w.Write([]byte("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"))
}

func (m *overflowModel) count() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.requests
}

// overflowFixture runs one turn against a provider that refuses the prompt for
// length, with a compactable span already in the log.
func overflowFixture(t *testing.T, model http.Handler, refusals int) (*Runner, *session.Session, *overflowModel) {
	t.Helper()
	fake := &overflowModel{refusals: refusals}
	server := httptest.NewServer(fake)
	t.Cleanup(server.Close)
	catalog := &modelconfig.Catalog{
		Default: modelconfig.Selection{Provider: "p", Model: "m"},
		Providers: []modelconfig.Provider{{
			ID: "p", Name: "p", Protocol: "anthropic-messages",
			Models: []modelconfig.Model{{ID: "m", Name: "m", ContextWindow: 5_000}},
		}},
	}
	store := newTestStore(t)
	runner := New(Config{
		Clients: map[string]*llm.Client{routeKey("p", "m"): llm.New(llm.Config{
			BaseURL: server.URL, APIKey: "k", Model: "m", Protocol: llm.ProtocolAnthropicMessages,
		})},
		Catalog:              catalog,
		Store:                store,
		Compaction:           &CompactionConfig{},
		DisableTitleProvider: true,
		Logf:                 func(format string, args ...any) { t.Logf(format, args...) },
	})
	runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		return "a summary", nil
	})
	opened := newTestSession(t, store)
	// A compactable span: more than the minimum number of messages.
	for i := 0; i < 16; i++ {
		if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
			"role": "user", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": strings.Repeat("x", 400)}},
			"source":  map[string]any{"kind": "user"},
		}); err != nil {
			t.Fatal(err)
		}
	}
	return runner, opened, fake
}

// TestOverflowCompactsAndRetries: a prompt the provider refused for length is
// not the end of the turn — the span is compacted and the request is sent again.
func TestOverflowCompactsAndRetries(t *testing.T) {
	runner, opened, model := overflowFixture(t, nil, 1)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "go"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)
	if got := model.count(); got != 2 {
		t.Fatalf("provider saw %d requests, want 2 (refused, then retried)", got)
	}
	compactions := 0
	var reason string
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventCompactionStart:
			compactions++
		case session.EventTurnEnd:
			reason = string(event.Data)
		}
	}
	if compactions == 0 {
		t.Fatal("the overflow did not compact")
	}
	if !strings.Contains(reason, "\"completed\"") {
		t.Fatalf("turn end = %s, want completed", reason)
	}
}

// TestOverflowRecoveryIsBounded: recovery runs once. A provider that keeps
// refusing ends the turn with the overflow code instead of looping.
func TestOverflowRecoveryIsBounded(t *testing.T) {
	runner, opened, model := overflowFixture(t, nil, 99)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "go"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)
	if got := model.count(); got != 2 {
		t.Fatalf("provider saw %d requests, want 2 (first plus one recovery)", got)
	}
	var reason string
	for _, event := range opened.Events() {
		if event.Type == session.EventTurnEnd {
			reason = string(event.Data)
		}
	}
	if !strings.Contains(reason, llm.CodeContextWindowExceeded) {
		t.Fatalf("turn end = %s, want %s", reason, llm.CodeContextWindowExceeded)
	}
}
