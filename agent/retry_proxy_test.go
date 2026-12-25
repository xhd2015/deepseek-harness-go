package agent

import (
	"encoding/json"
	"net/http"
	"sync"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// proxyResetModel fails the first failures requests the way llm-proxy answers
// an upstream ECONNRESET: HTTP 502 with error.code "upstream_reset".
type proxyResetModel struct {
	mu       sync.Mutex
	failures int
	calls    int
}

func (m *proxyResetModel) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.calls++
	fail := m.failures > 0
	if fail {
		m.failures--
	}
	m.mu.Unlock()
	if fail {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadGateway)
		_, _ = w.Write([]byte(`{"error":{"message":"llm-proxy provider compass-api: connection reset by 127.0.0.1:31120: read: connection reset by peer","type":"proxy_error","code":"upstream_reset"}}`))
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = w.Write([]byte("data: " + `{"choices":[{"delta":{"content":"done"}}]}` + "\n\n"))
	_, _ = w.Write([]byte("data: " + `{"choices":[{"delta":{},"finish_reason":"stop"}]}` + "\n\n"))
	_, _ = w.Write([]byte("data: [DONE]\n\n"))
}

func (m *proxyResetModel) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

// TestProxyResetRetriesAsServerFailure is the end-to-end parity case: llm-proxy's
// private code must not stop the retry loop that a 502 (SERVER) would enter.
func TestProxyResetRetriesAsServerFailure(t *testing.T) {
	model := &proxyResetModel{failures: 1}
	runner, opened := retryFixture(t, model, llm.RetryPolicy{InitialDelayMs: 1, MaxDelayMs: 5})
	if err := runRetryTurn(t, runner, opened); err != nil {
		t.Fatalf("turn failed instead of retrying the proxy reset: %v", err)
	}
	if got := model.callCount(); got != 2 {
		t.Fatalf("model calls = %d, want 2", got)
	}
	if scheduled, started := retryEvents(opened.Events()); scheduled != 1 || started != 1 {
		t.Fatalf("retry events = %d/%d, want 1/1", scheduled, started)
	}
	var record struct {
		Failure struct {
			Code         string `json:"code"`
			ProviderCode string `json:"providerCode"`
		} `json:"failure"`
	}
	for _, event := range opened.Events() {
		if event.Type != session.EventLlmRetry {
			continue
		}
		if err := json.Unmarshal(event.Data, &record); err != nil {
			t.Fatal(err)
		}
	}
	if record.Failure.Code != "SERVER" {
		t.Fatalf("retry failure code = %q, want SERVER", record.Failure.Code)
	}
	if record.Failure.ProviderCode != "upstream_reset" {
		t.Fatalf("retry provider code = %q, want upstream_reset", record.Failure.ProviderCode)
	}
}

// TestProxyResetExhaustsWithServerCode: retries are bounded, and once the budget
// is spent the turn records the canonical code rather than the proxy's spelling.
func TestProxyResetExhaustsWithServerCode(t *testing.T) {
	model := &proxyResetModel{failures: 99}
	runner, opened := retryFixture(t, model, llm.RetryPolicy{MaxRetries: 2, InitialDelayMs: 1, MaxDelayMs: 2})
	err := runRetryTurn(t, runner, opened)
	if err == nil {
		t.Fatal("the turn succeeded against a model that never answers")
	}
	if err.Error() != "SERVER" {
		t.Fatalf("turn failure = %q, want SERVER", err)
	}
	if scheduled, started := retryEvents(opened.Events()); scheduled != 2 || started != 2 {
		t.Fatalf("retry events = %d/%d, want 2/2", scheduled, started)
	}
	if got := model.callCount(); got != 3 {
		t.Fatalf("model calls = %d, want 3 (first attempt plus two retries)", got)
	}
}
