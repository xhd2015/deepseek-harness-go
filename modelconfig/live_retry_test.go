package modelconfig

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

// waitForLiveRoute polls until the controller serves exactly one provider with
// the wanted id, bounded by timeout.
func waitForLiveRoute(t *testing.T, controller *LiveController, wantID string, timeout time.Duration) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for {
		if routes := controller.Routes(); len(routes) == 1 && routes[0].ID == wantID {
			return
		}
		if !time.Now().Before(deadline) {
			t.Fatalf("routes = %+v, want provider %q within %v", controller.Routes(), wantID, timeout)
		}
		time.Sleep(time.Millisecond)
	}
}

// TestLiveFirstProbeFailureRetriesUntilGatewayComesUp pins the restart case: a
// gateway that is not listening yet leaves the first probe with nothing. The
// controller keeps retrying on its own shorter first-success delay, so the
// catalog recovers once the gateway comes up -- without a manual Refresh.
func TestLiveFirstProbeFailureRetriesUntilGatewayComesUp(t *testing.T) {
	var down atomic.Bool
	down.Store(true)
	var hits atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		hits.Add(1)
		if down.Load() {
			http.Error(writer, "not up yet", http.StatusBadGateway)
			return
		}
		_, _ = writer.Write([]byte(`{"data":[{"id":"m","owned_by":"zeta","protocol":"openai-chat"}]}`))
	}))
	t.Cleanup(server.Close)

	shell := LiveShell{
		LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: server.URL, GroupByProviders: true},
		MaxAgeMs: 60_000,
		RetryMs:  5,
	}
	controller := NewLiveController([]LiveShell{shell}, nil, nil)
	controller.client = server.Client()
	changed := make(chan []Provider, 8)
	controller.SetOnChange(func(providers []Provider) {
		select {
		case changed <- providers:
		default:
		}
	})
	t.Cleanup(controller.Dispose)
	controller.Start()

	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if err := controller.Ready(ctx); err != nil {
		t.Fatalf("Ready after the failed first probe: %v", err)
	}
	if got := controller.Routes(); len(got) != 0 {
		t.Fatalf("routes before the gateway came up = %+v, want none", got)
	}

	down.Store(false)
	deadline := time.NewTimer(time.Second)
	defer deadline.Stop()
	for {
		if routes := controller.Routes(); len(routes) == 1 && routes[0].ID == "llm-proxy-zeta" {
			break
		}
		select {
		case <-changed:
		case <-deadline.C:
			t.Fatalf("the first-success retry never recovered: hits=%d routes=%+v", hits.Load(), controller.Routes())
		}
	}
	if got := controller.Failures(); len(got) != 0 {
		t.Fatalf("failures after recovery = %+v, want none", got)
	}

	// Once the shell succeeded its next probe waits max-age, not the retry
	// backoff: no probe may arrive in the retry window.
	settled := hits.Load()
	time.Sleep(30 * time.Millisecond)
	if got := hits.Load(); got != settled {
		t.Fatalf("the probe kept retrying after success: hits %d -> %d", settled, got)
	}
}

// TestLiveTimedOutProbeRetries pins the other half of the failure path: a probe
// timeout is a failed probe the retry loop must recover from, not a silent
// return that leaves the catalog empty forever.
func TestLiveTimedOutProbeRetries(t *testing.T) {
	var slow atomic.Bool
	slow.Store(true)
	var hits atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		hits.Add(1)
		if slow.Load() {
			<-request.Context().Done()
			return
		}
		_, _ = writer.Write([]byte(`{"data":[{"id":"m","owned_by":"eta","protocol":"openai-chat"}]}`))
	}))
	t.Cleanup(server.Close)

	shell := LiveShell{
		LiveSpec:  LiveSpec{ID: "llm-proxy", BaseURL: server.URL, GroupByProviders: true},
		TimeoutMs: 5,
		MaxAgeMs:  60_000,
		RetryMs:   5,
	}
	controller := NewLiveController([]LiveShell{shell}, nil, nil)
	controller.client = server.Client()
	t.Cleanup(controller.Dispose)
	controller.Start()

	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if err := controller.Ready(ctx); err != nil {
		t.Fatalf("Ready after the timed-out first probe: %v", err)
	}
	if got := controller.Routes(); len(got) != 0 {
		t.Fatalf("routes after the timed-out first probe = %+v, want none", got)
	}

	slow.Store(false)
	waitForLiveRoute(t, controller, "llm-proxy-eta", time.Second)
	if hits.Load() < 2 {
		t.Fatalf("hits = %d, want a retry after the timeout", hits.Load())
	}
}

// TestLiveRefreshReschedulesBackgroundProbe pins DSH's refresh contract: after
// an explicit Refresh the background max-age probe still runs.
func TestLiveRefreshReschedulesBackgroundProbe(t *testing.T) {
	var hits atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		hits.Add(1)
		_, _ = writer.Write([]byte(`{"data":[{"id":"m","owned_by":"rho","protocol":"openai-chat"}]}`))
	}))
	t.Cleanup(server.Close)

	shell := LiveShell{
		LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: server.URL, GroupByProviders: true},
		MaxAgeMs: 20,
	}
	controller := NewLiveController([]LiveShell{shell}, nil, nil)
	controller.client = server.Client()
	t.Cleanup(controller.Dispose)
	if err := controller.Refresh(context.Background()); err != nil {
		t.Fatalf("Refresh: %v", err)
	}

	deadline := time.Now().Add(time.Second)
	for hits.Load() < 3 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if got := hits.Load(); got < 3 {
		t.Fatalf("background probes after Refresh: hits=%d, want at least 3", got)
	}
}

// TestLiveDisposeStopsFailedProbeRetries pins that stopping the controller also
// stops the first-success retry loop.
func TestLiveDisposeStopsFailedProbeRetries(t *testing.T) {
	var hits atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		hits.Add(1)
		http.Error(writer, "down", http.StatusBadGateway)
	}))
	t.Cleanup(server.Close)

	shell := LiveShell{
		LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: server.URL, GroupByProviders: true},
		MaxAgeMs: 60_000,
		RetryMs:  5,
	}
	controller := NewLiveController([]LiveShell{shell}, nil, nil)
	controller.client = server.Client()
	controller.Start()

	deadline := time.Now().Add(time.Second)
	for hits.Load() < 2 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if hits.Load() < 2 {
		t.Fatalf("the retry did not fire: hits=%d", hits.Load())
	}
	controller.Dispose()
	time.Sleep(20 * time.Millisecond)
	settled := hits.Load()
	time.Sleep(40 * time.Millisecond)
	if got := hits.Load(); got != settled {
		t.Fatalf("probe continued after Dispose: hits %d -> %d", settled, got)
	}
}

// TestLiveSetShellsStopsRemovedShellRetry pins that dropping a shell also drops
// its pending retry, so a removed gateway is not probed forever.
func TestLiveSetShellsStopsRemovedShellRetry(t *testing.T) {
	var hits atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		hits.Add(1)
		http.Error(writer, "down", http.StatusBadGateway)
	}))
	t.Cleanup(server.Close)

	shell := LiveShell{
		LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: server.URL, GroupByProviders: true},
		MaxAgeMs: 60_000,
		RetryMs:  5,
	}
	controller := NewLiveController([]LiveShell{shell}, nil, nil)
	controller.client = server.Client()
	t.Cleanup(controller.Dispose)
	controller.Start()

	deadline := time.Now().Add(time.Second)
	for hits.Load() < 2 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if hits.Load() < 2 {
		t.Fatalf("the retry did not fire: hits=%d", hits.Load())
	}
	controller.SetShells(nil)
	time.Sleep(20 * time.Millisecond)
	settled := hits.Load()
	time.Sleep(40 * time.Millisecond)
	if got := hits.Load(); got != settled {
		t.Fatalf("removed shell was still probed: hits %d -> %d", settled, got)
	}
}

// TestLiveFailedBackgroundProbeKeepsLastKnownGood pins that the scheduled
// background probe failing leaves the previous overlay served.
func TestLiveFailedBackgroundProbeKeepsLastKnownGood(t *testing.T) {
	var fail atomic.Bool
	var hits atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		hits.Add(1)
		if fail.Load() {
			http.Error(writer, "down", http.StatusBadGateway)
			return
		}
		_, _ = writer.Write([]byte(`{"data":[{"id":"m","owned_by":"zeta","protocol":"openai-chat"}]}`))
	}))
	t.Cleanup(server.Close)

	shell := LiveShell{
		LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: server.URL, GroupByProviders: true},
		MaxAgeMs: 20,
		RetryMs:  5,
	}
	controller := NewLiveController([]LiveShell{shell}, nil, nil)
	controller.client = server.Client()
	t.Cleanup(controller.Dispose)
	controller.Start()

	waitForLiveRoute(t, controller, "llm-proxy-zeta", time.Second)
	fail.Store(true)
	before := hits.Load()
	deadline := time.Now().Add(time.Second)
	for hits.Load() == before && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if hits.Load() == before {
		t.Fatal("the background probe did not fire at max-age")
	}
	time.Sleep(5 * time.Millisecond)
	if got := controller.Routes(); len(got) != 1 || got[0].ID != "llm-proxy-zeta" {
		t.Fatalf("routes after a failed background probe = %+v, want last-known-good", got)
	}
}

// TestLiveRetryBackoffDoubles pins the first-success retry backoff state: the
// delay scheduled after the next failure doubles, capped by max-age and the
// retry cap.
func TestLiveRetryBackoffDoubles(t *testing.T) {
	shell := LiveShell{
		LiveSpec: LiveSpec{ID: "llm-proxy"},
		MaxAgeMs: 60_000,
		RetryMs:  100,
	}
	controller := NewLiveController([]LiveShell{shell}, nil, nil)
	t.Cleanup(controller.Dispose)
	controller.scheduleAfterFailure(shell)
	controller.scheduleAfterFailure(shell)
	controller.mu.RLock()
	got := controller.retryNext["llm-proxy"]
	controller.mu.RUnlock()
	if got != 400*time.Millisecond {
		t.Fatalf("next retry delay = %v, want 400ms", got)
	}
}
