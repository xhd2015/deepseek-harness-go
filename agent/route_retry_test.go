package agent

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
)

// statusModel fails every request with one status and counts them.
type statusModel struct {
	mu     sync.Mutex
	count  int
	status int
}

func (m *statusModel) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.count++
	m.mu.Unlock()
	w.WriteHeader(m.status)
	_, _ = w.Write([]byte(`{"error":"boom"}`))
}

func (m *statusModel) requests() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.count
}

// routeRetryFixture wires a catalog whose single route declares the given retry
// policy.
func routeRetryFixture(t *testing.T, status int, policy *modelconfig.RetryPolicy) (*Runner, *statusModel) {
	t.Helper()
	fake := &statusModel{status: status}
	server := httptest.NewServer(fake)
	t.Cleanup(server.Close)
	model := modelconfig.Model{ID: "m", Name: "m", ContextWindow: 200_000}
	model.RetryPolicy = policy
	catalog := &modelconfig.Catalog{
		Default: modelconfig.Selection{Provider: "p", Model: "m"},
		Providers: []modelconfig.Provider{{
			ID: "p", Name: "p", Protocol: "anthropic-messages",
			Models: []modelconfig.Model{model},
		}},
	}
	store := newTestStore(t)
	runner := New(Config{
		Clients: map[string]*llm.Client{routeKey("p", "m"): llm.New(llm.Config{
			BaseURL: server.URL, APIKey: "k", Model: "m", Protocol: llm.ProtocolAnthropicMessages,
		})},
		Catalog: catalog,
		Store:   store,
		// The deployment policy would allow five retries; the route's two win.
		RetryPolicy:          llm.RetryPolicy{InitialDelayMs: 1, MaxDelayMs: 2, MaxRetries: 5},
		DisableTitleProvider: true,
	})
	return runner, fake
}

// TestRouteRetryPolicyOverridesTheDeploymentDefault: DSH reads a retry policy
// from the model, so a route that allows one retry must stop after two attempts
// even though the deployment default allows five.
func TestRouteRetryPolicyOverridesTheDeploymentDefault(t *testing.T) {
	runner, model := routeRetryFixture(t, http.StatusInternalServerError,
		&modelconfig.RetryPolicy{MaxRetries: 1, InitialDelayMs: 1, MaxDelayMs: 2})
	opened := newTestSession(t, runner.cfg.Store)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "go"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)
	if got := model.requests(); got != 2 {
		t.Fatalf("requests = %d, want 2 (initial + one retry)", got)
	}
}

// TestRouteRetryPolicyNarrowsTheRetryableCodes: the route's code list replaces the
// deployment default, so a status outside it is not retried.
func TestRouteRetryPolicyNarrowsTheRetryableCodes(t *testing.T) {
	runner, model := routeRetryFixture(t, http.StatusTooManyRequests,
		&modelconfig.RetryPolicy{MaxRetries: 3, InitialDelayMs: 1, MaxDelayMs: 2, RetryableCodes: []string{"TIMEOUT"}})
	opened := newTestSession(t, runner.cfg.Store)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "go"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)
	if got := model.requests(); got != 1 {
		t.Fatalf("requests = %d, want 1 (RATE_LIMIT is not in the route's list)", got)
	}
}
