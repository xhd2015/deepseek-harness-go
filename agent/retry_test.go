package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// flakyModel fails the first failures requests with status, then answers.
type flakyModel struct {
	mu       sync.Mutex
	failures int
	status   int
	headers  map[string]string
	calls    int
}

func (m *flakyModel) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.calls++
	fail := m.failures > 0
	if fail {
		m.failures--
	}
	m.mu.Unlock()
	if fail {
		for key, value := range m.headers {
			w.Header().Set(key, value)
		}
		w.WriteHeader(m.status)
		_, _ = w.Write([]byte(`{"error":{"message":"try again"}}`))
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = w.Write([]byte("data: " + `{"choices":[{"delta":{"content":"done"}}]}` + "\n\n"))
	_, _ = w.Write([]byte("data: " + `{"choices":[{"delta":{},"finish_reason":"stop"}]}` + "\n\n"))
	_, _ = w.Write([]byte("data: [DONE]\n\n"))
}

func (m *flakyModel) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

// retryFixture runs one turn against a model that fails first.
func retryFixture(t *testing.T, handler http.Handler, policy llm.RetryPolicy) (*Runner, *session.Session) {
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
		Client:               llm.New(llm.Config{BaseURL: server.URL, Model: "fake-model", APIKey: "k"}),
		Provider:             "fake-provider",
		Model:                "fake-model",
		RetryPolicy:          policy,
		DisableTitleProvider: true,
	})
	t.Cleanup(runner.Close)
	return runner, opened
}

func runRetryTurn(t *testing.T, runner *Runner, opened *session.Session) error {
	t.Helper()
	runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hello"}}, RPCID: "rpc-1",
	})
	waitIdle(t, runner, opened)
	for _, event := range opened.Events() {
		if event.Type != session.EventTurnEnd {
			continue
		}
		var stored struct {
			Reason struct {
				Kind  string `json:"kind"`
				Error *struct {
					Code string `json:"code"`
				} `json:"error"`
			} `json:"reason"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		if stored.Reason.Kind == "error" && stored.Reason.Error != nil {
			return fmt.Errorf("%s", stored.Reason.Error.Code)
		}
	}
	return nil
}

func retryEvents(events []session.Event) (scheduled, started int) {
	for _, event := range events {
		switch event.Type {
		case session.EventLlmRetry:
			scheduled++
		case session.EventLlmRetryStarted:
			started++
		}
	}
	return scheduled, started
}

// TestRetryRecordsTheAttempts is the parity that matters: a retried request is
// visible in the log, with the reason and the wait, the way DSH's llm-retry plugin
// records `llm/retry` and `llm/retry-started`.
func TestRetryRecordsTheAttempts(t *testing.T) {
	model := &flakyModel{failures: 1, status: http.StatusInternalServerError}
	runner, opened := retryFixture(t, model, llm.RetryPolicy{InitialDelayMs: 1, MaxDelayMs: 5})
	if err := runRetryTurn(t, runner, opened); err != nil {
		t.Fatalf("the turn failed instead of retrying: %v", err)
	}
	scheduled, started := retryEvents(opened.Events())
	if scheduled != 1 || started != 1 {
		t.Fatalf("retry events = %d scheduled / %d started, want 1/1", scheduled, started)
	}
	if got := model.callCount(); got != 2 {
		t.Fatalf("model calls = %d, want 2", got)
	}
	var record struct {
		Retry   int    `json:"retry"`
		Turn    int    `json:"turn"`
		Step    int    `json:"step"`
		Mode    string `json:"mode"`
		Policy  string `json:"policyKey"`
		Delay   int64  `json:"delayMs"`
		Failure struct {
			Code string `json:"code"`
		} `json:"failure"`
	}
	for _, event := range opened.Events() {
		if event.Type == session.EventLlmRetry {
			if err := json.Unmarshal(event.Data, &record); err != nil {
				t.Fatal(err)
			}
		}
	}
	if record.Retry != 1 || record.Turn == 0 || record.Step == 0 {
		t.Fatalf("retry record = %+v", record)
	}
	if record.Mode != "normal" || record.Policy == "" {
		t.Fatalf("retry record does not name the policy: %+v", record)
	}
	if record.Failure.Code != "SERVER" {
		t.Fatalf("failure code = %q, want SERVER", record.Failure.Code)
	}
}

// TestRetryHonoursRetryAfter: a provider that names its wait wins over the backoff.
func TestRetryHonoursRetryAfter(t *testing.T) {
	model := &flakyModel{failures: 1, status: http.StatusTooManyRequests, headers: map[string]string{"Retry-After": "0"}}
	runner, opened := retryFixture(t, model, llm.RetryPolicy{InitialDelayMs: 1, MaxDelayMs: 5})
	if err := runRetryTurn(t, runner, opened); err != nil {
		t.Fatalf("the turn failed: %v", err)
	}
	var record struct {
		Failure struct {
			Code string `json:"code"`
		} `json:"failure"`
	}
	for _, event := range opened.Events() {
		if event.Type == session.EventLlmRetry {
			_ = json.Unmarshal(event.Data, &record)
		}
	}
	if record.Failure.Code != "RATE_LIMIT" {
		t.Fatalf("failure code = %q, want RATE_LIMIT", record.Failure.Code)
	}
}

// TestRetryStopsAtTheBudget: the policy's count is the count.
func TestRetryStopsAtTheBudget(t *testing.T) {
	model := &flakyModel{failures: 99, status: http.StatusInternalServerError}
	runner, opened := retryFixture(t, model, llm.RetryPolicy{MaxRetries: 2, InitialDelayMs: 1, MaxDelayMs: 5})
	if err := runRetryTurn(t, runner, opened); err == nil {
		t.Fatal("the turn succeeded against a model that never answers")
	}
	scheduled, started := retryEvents(opened.Events())
	if scheduled != 2 || started != 2 {
		t.Fatalf("retry events = %d/%d, want 2/2 (MaxRetries)", scheduled, started)
	}
	if got := model.callCount(); got != 3 {
		t.Fatalf("model calls = %d, want 3 (first attempt plus two retries)", got)
	}
}

// TestRetrySkipsNonRetryableFailures: a 401 is not worth another attempt.
func TestRetrySkipsNonRetryableFailures(t *testing.T) {
	model := &flakyModel{failures: 1, status: http.StatusUnauthorized}
	runner, opened := retryFixture(t, model, llm.RetryPolicy{InitialDelayMs: 1, MaxDelayMs: 5})
	if err := runRetryTurn(t, runner, opened); err == nil {
		t.Fatal("the turn succeeded against an unauthorized model")
	}
	if scheduled, started := retryEvents(opened.Events()); scheduled != 0 || started != 0 {
		t.Fatalf("a non-retryable failure produced %d/%d retry events", scheduled, started)
	}
	if got := model.callCount(); got != 1 {
		t.Fatalf("model calls = %d, want 1", got)
	}
}

// TestFailedAttemptIsRecordedBeforeTheRetry: DSH settles each attempt separately and
// writes assistant/attempt for the failed one (assistant-stream.ts), so a retried step
// leaves a record of what the first try produced and does not merge two streams into
// the message that replaced it.
func TestFailedAttemptIsRecordedBeforeTheRetry(t *testing.T) {
	model := &flakyModel{failures: 1, status: http.StatusInternalServerError}
	runner, opened := retryFixture(t, model, llm.RetryPolicy{InitialDelayMs: 1, MaxDelayMs: 5})
	if err := runRetryTurn(t, runner, opened); err != nil {
		t.Fatalf("the turn failed: %v", err)
	}
	attempts, messages := 0, 0
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventAssistantAttempt:
			attempts++
		case session.EventAssistantMessage:
			messages++
		}
	}
	if attempts != 1 {
		t.Fatalf("attempt rows = %d, want 1 for the failed try", attempts)
	}
	if messages != 1 {
		t.Fatalf("assistant messages = %d, want 1 for the successful answer", messages)
	}
}
