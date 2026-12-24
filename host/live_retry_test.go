package host

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
)

// TestHostLiveProbeRecoversOnceGatewayComesUp pins the host half of the
// restart case: the live surface keeps retrying its first failed probe, its
// onChange callback publishes the recovered providers, and mergeLive makes
// them resolvable routes without a manual Refresh.
func TestHostLiveProbeRecoversOnceGatewayComesUp(t *testing.T) {
	var down atomic.Bool
	down.Store(true)
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if down.Load() {
			http.Error(writer, "not up yet", http.StatusBadGateway)
			return
		}
		_, _ = writer.Write([]byte(`{"data":[{"id":"m","owned_by":"zeta","protocol":"openai-chat"}]}`))
	}))
	t.Cleanup(server.Close)

	shell := modelconfig.LiveShell{
		LiveSpec: modelconfig.LiveSpec{ID: "llm-proxy", BaseURL: server.URL, GroupByProviders: true},
		MaxAgeMs: 60_000,
		RetryMs:  5,
	}
	logf := func(string, ...any) {}
	live := startLiveOverlay(Options{}, []modelconfig.LiveShell{shell}, "", logf)
	if live == nil {
		t.Fatal("startLiveOverlay returned nil for one shell")
	}
	changed := make(chan []modelconfig.Provider, 8)
	live.install(func(providers []modelconfig.Provider) {
		select {
		case changed <- providers:
		default:
		}
	})
	t.Cleanup(live.stop)

	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if err := live.awaitReady(ctx); err != nil {
		t.Fatalf("awaitReady after the failed first probe: %v", err)
	}
	if got := liveProviders(live); len(got) != 0 {
		t.Fatalf("providers before the gateway came up = %+v, want none", got)
	}

	down.Store(false)
	deadline := time.NewTimer(time.Second)
	defer deadline.Stop()
	for {
		if providers := liveProviders(live); len(providers) == 1 && providers[0].ID == "llm-proxy-zeta" {
			break
		}
		select {
		case <-changed:
		case <-deadline.C:
			t.Fatalf("the host live surface never recovered: providers=%+v", liveProviders(live))
		}
	}

	merged := mergeLive(nil, liveProviders(live), live.controller.Failures(), logf, map[string]bool{})
	if merged == nil {
		t.Fatal("mergeLive returned nil after recovery")
	}
	if _, err := merged.Resolve(merged.Default); err != nil {
		t.Fatalf("recovered catalog does not resolve its default: %v (default=%+v providers=%+v)", err, merged.Default, merged.Providers)
	}
}
