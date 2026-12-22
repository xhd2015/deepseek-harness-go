package agent

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// truncatingModel answers the first request with a partial Anthropic stream and
// then drops the connection, the way a provider connection dies mid-answer.
type truncatingModel struct {
	mu sync.Mutex
	// failStatus, when set, answers with that HTTP status instead of a stream.
	failStatus int
	calls      int
}

// anthropicOpen streams a message_start and one text delta, so a caller can cut the
// connection right after content exists.
func anthropicOpen(text string) string {
	return `event: message_start
data: {"type":"message_start","message":{"model":"m"}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"` + text + `"}}

`
}

// anthropicWhole is a complete answer: content, a stop reason, and message_stop.
func anthropicWhole(text string) string {
	return anthropicOpen(text) + `event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}

event: message_stop
data: {"type":"message_stop"}

`
}

func (m *truncatingModel) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.calls++
	call, status := m.calls, m.failStatus
	m.mu.Unlock()
	if status != 0 {
		w.WriteHeader(status)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"invalid_request_error","message":"bad request"}}`))
		return
	}
	if call == 1 {
		hijacker, ok := w.(http.Hijacker)
		if !ok {
			http.Error(w, "no hijacking", http.StatusInternalServerError)
			return
		}
		conn, buffered, err := hijacker.Hijack()
		if err != nil {
			return
		}
		// A declared body longer than what follows is a connection dropped in the
		// middle of a response, which the reader reports as unexpected EOF.
		_, _ = buffered.WriteString("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 8192\r\n\r\n")
		_, _ = buffered.WriteString(anthropicOpen("half an answer"))
		_ = buffered.Flush()
		_ = conn.Close()
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = w.Write([]byte(anthropicWhole("done")))
}

func (m *truncatingModel) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

// anthropicRetryFixture runs one turn against an Anthropic-protocol provider.
func anthropicRetryFixture(t *testing.T, handler http.Handler, policy llm.RetryPolicy) (*Runner, *session.Session) {
	t.Helper()
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	t.Cleanup(func() { _ = opened.Close() })
	runner := New(Config{
		Client: llm.New(llm.Config{
			BaseURL:  server.URL,
			APIKey:   "k",
			Model:    "fake-model",
			Protocol: llm.ProtocolAnthropicMessages,
		}),
		Provider:             "fake-provider",
		Model:                "fake-model",
		RetryPolicy:          policy,
		DisableTitleProvider: true,
	})
	t.Cleanup(runner.Close)
	return runner, opened
}

// TestRetryAfterPartialStream pins the parity this change is about: DSH retries a
// failed step whether or not the model had started answering, because the partial
// attempt is settled as assistant/attempt and never becomes the transcript. dsh-go
// used to give up as soon as a chunk had been delivered.
func TestRetryAfterPartialStream(t *testing.T) {
	model := &truncatingModel{}
	runner, opened := anthropicRetryFixture(t, model, llm.RetryPolicy{InitialDelayMs: 1, MaxDelayMs: 2})
	if err := runRetryTurn(t, runner, opened); err != nil {
		t.Fatalf("a partially streamed failure was not retried: %v", err)
	}
	scheduled, started := retryEvents(opened.Events())
	if scheduled != 1 || started != 1 {
		t.Fatalf("retry events = %d/%d, want 1/1", scheduled, started)
	}
	if got := model.callCount(); got != 2 {
		t.Fatalf("model calls = %d, want 2", got)
	}

	var (
		attempts int
		streamed int
		answer   string
	)
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventAssistantAttempt:
			attempts++
			var stored struct {
				Stream []json.RawMessage `json:"stream"`
			}
			if err := json.Unmarshal(event.Data, &stored); err != nil {
				t.Fatalf("assistant/attempt payload: %v", err)
			}
			if len(stored.Stream) > streamed {
				streamed = len(stored.Stream)
			}
		case session.EventAssistantMessage:
			var stored struct {
				Message struct {
					Content []struct {
						Type string `json:"type"`
						Text string `json:"text"`
					} `json:"content"`
				} `json:"message"`
			}
			if err := json.Unmarshal(event.Data, &stored); err != nil {
				t.Fatalf("assistant/message payload: %v", err)
			}
			for _, block := range stored.Message.Content {
				if block.Type == "text" {
					answer += block.Text
				}
			}
		}
	}
	// The cut-off attempt is trace, not answer: it stays as one attempt row with the
	// chunks it had streamed, and the answer comes from the retried request.
	if attempts != 1 {
		t.Fatalf("assistant/attempt rows = %d, want 1", attempts)
	}
	if streamed == 0 {
		t.Fatal("the failed attempt recorded no streamed chunks")
	}
	if answer != "done" {
		t.Fatalf("answer = %q, want the retried answer", answer)
	}
}

// TestNoRetryAfterPartialStreamWhenNotRetryable keeps the policy in charge: a
// provider that rejects the request is not a transient failure.
func TestNoRetryAfterPartialStreamWhenNotRetryable(t *testing.T) {
	model := &truncatingModel{failStatus: http.StatusBadRequest}
	runner, opened := anthropicRetryFixture(t, model, llm.RetryPolicy{InitialDelayMs: 1, MaxDelayMs: 2})
	if err := runRetryTurn(t, runner, opened); err == nil {
		t.Fatal("a 400 was reported as a retried success")
	}
	scheduled, _ := retryEvents(opened.Events())
	if scheduled != 0 {
		t.Fatalf("retry events = %d, want 0", scheduled)
	}
	if got := model.callCount(); got != 1 {
		t.Fatalf("model calls = %d, want 1", got)
	}
}

func anthropicTodoToolReply(fragment string) string {
	encoded, _ := json.Marshal(fragment)
	return `data: {"type":"message_start","message":{"model":"m"}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"todo_call","name":"todo_write","input":{}}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":` + string(encoded) + `}}

data: {"type":"content_block_stop","index":0}

data: {"type":"message_delta","delta":{"stop_reason":"tool_use"}}

data: {"type":"message_stop"}

`
}

func TestRetryInvalidAnthropicToolArguments(t *testing.T) {
	for _, tc := range []struct {
		name  string
		first string
	}{
		{"malformed JSON", anthropicTodoToolReply(`{"todos">`)},
		{"non-object JSON", anthropicTodoToolReply(`[]`)},
		{"proxy error", `event: error
data: {"type":"error","error":{"type":"api_error","code":"INVALID_TOOL_ARGUMENTS","message":"tool input was not completed"}}

`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var requests atomic.Int32
			runner, opened := anthropicRetryFixture(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				switch requests.Add(1) {
				case 1:
					_, _ = w.Write([]byte(tc.first))
				case 2:
					_, _ = w.Write([]byte(anthropicTodoToolReply(`{"todos":[{"content":"Verify recovery","status":"completed"}]}`)))
				case 3:
					_, _ = w.Write([]byte(anthropicWhole("done")))
				default:
					t.Error("unexpected model request")
					w.WriteHeader(http.StatusBadRequest)
				}
			}), llm.RetryPolicy{InitialDelayMs: 1, MaxDelayMs: 2})
			if err := runRetryTurn(t, runner, opened); err != nil {
				t.Fatal(err)
			}
			events := opened.Events()
			if scheduled, started := retryEvents(events); scheduled != 1 || started != 1 || requests.Load() != 3 {
				t.Fatalf("retries=%d/%d requests=%d, want 1/1 and 3 requests", scheduled, started, requests.Load())
			}
			counts := map[string]int{}
			for _, event := range events {
				counts[event.Type]++
				if event.Type != session.EventLlmRetry {
					continue
				}
				var retry struct {
					Failure struct {
						Code string `json:"code"`
					} `json:"failure"`
				}
				if err := json.Unmarshal(event.Data, &retry); err != nil {
					t.Fatal(err)
				}
				if retry.Failure.Code != "INVALID_TOOL_ARGUMENTS" {
					t.Errorf("retry code = %q, want INVALID_TOOL_ARGUMENTS", retry.Failure.Code)
				}
			}
			for _, kind := range []string{session.EventAssistantAttempt, session.EventToolCall, session.EventTodoWrite, session.EventToolResult} {
				if counts[kind] != 1 {
					t.Errorf("%s events = %d, want 1", kind, counts[kind])
				}
			}
		})
	}
}

// emptyStreamModel answers the first request with the in-band error an
// llm-proxy Command Code route sends when the upstream stream ends with no
// content, then streams a complete answer.
type emptyStreamModel struct {
	mu    sync.Mutex
	calls int
}

func (m *emptyStreamModel) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.calls++
	call := m.calls
	m.mu.Unlock()
	w.Header().Set("Content-Type", "text/event-stream")
	if call == 1 {
		_, _ = w.Write([]byte("event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"Command Code stream ended with no content\"}}\n\n"))
		return
	}
	_, _ = w.Write([]byte(anthropicWhole("done")))
}

func (m *emptyStreamModel) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

// TestRetryInStreamAnthropicError pins the DSH alignment: an in-band api_error
// with no HTTP status is a SERVER failure, which the retry policy repeats, so
// the turn recovers instead of ending on the first empty upstream stream.
func TestRetryInStreamAnthropicError(t *testing.T) {
	model := &emptyStreamModel{}
	runner, opened := anthropicRetryFixture(t, model, llm.RetryPolicy{InitialDelayMs: 1, MaxDelayMs: 2})
	if err := runRetryTurn(t, runner, opened); err != nil {
		t.Fatalf("in-stream api_error was not retried: %v", err)
	}
	scheduled, started := retryEvents(opened.Events())
	if scheduled != 1 || started != 1 {
		t.Fatalf("retry events = %d/%d, want 1/1", scheduled, started)
	}
	if got := model.callCount(); got != 2 {
		t.Fatalf("model calls = %d, want 2", got)
	}
	var failure struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	}
	for _, event := range opened.Events() {
		if event.Type != session.EventLlmRetry {
			continue
		}
		var record struct {
			Failure struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"failure"`
		}
		if err := json.Unmarshal(event.Data, &record); err != nil {
			t.Fatal(err)
		}
		failure.Code, failure.Message = record.Failure.Code, record.Failure.Message
	}
	if failure.Code != "SERVER" || failure.Message != "Command Code stream ended with no content" {
		t.Fatalf("retry failure = %+v, want SERVER with the provider message", failure)
	}
}
