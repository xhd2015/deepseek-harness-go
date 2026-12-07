package agent

import (
	"context"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
)

func surfaceFor(t *testing.T, url string, models ...string) *Surface {
	t.Helper()
	provider := modelconfig.Provider{
		ID: "p", Name: "p", Protocol: llm.ProtocolOpenAIChat, BaseURL: url, APIKey: "k",
	}
	for _, id := range models {
		provider.Models = append(provider.Models, modelconfig.Model{ID: id, Name: id, ContextWindow: 1000000})
	}
	catalog := &modelconfig.Catalog{
		Default:              modelconfig.Selection{Provider: "p", Model: models[0]},
		DefaultContextWindow: modelconfig.DefaultLiveContextWindow,
		Providers:            []modelconfig.Provider{provider},
	}
	catalog.Normalize()
	clients := map[string]*llm.Client{}
	for _, model := range provider.Models {
		clients[routeKey("p", model.ID)] = llm.New(llm.Config{BaseURL: url, Model: model.ID, APIKey: "k"})
	}
	return NewSurface(catalog, clients)
}

// TestSurfaceSwapResolvesNewModels is the failure a split catalog/client pair
// produced: a refresh installed a provider whose new model the client map had
// never heard of, and the next turn failed with "no client configured" for a route
// the page had just offered.
func TestSurfaceSwapResolvesNewModels(t *testing.T) {
	server := httptest.NewServer(nil)
	t.Cleanup(server.Close)

	store := newTestStore(t)
	runner := New(Config{
		Catalog:  surfaceFor(t, server.URL, "old").Catalog(),
		Clients:  surfaceFor(t, server.URL, "old").clients,
		Provider: "p", Model: "old", Store: store,
	})
	t.Cleanup(runner.Close)

	if _, _, err := runner.resolve(modelconfig.Selection{Provider: "p", Model: "fresh"}); err == nil {
		t.Fatal("a model absent from the catalog resolved")
	}

	next := surfaceFor(t, server.URL, "old", "fresh")
	runner.ReplaceSurface(next)
	route, client, err := runner.resolve(modelconfig.Selection{Provider: "p", Model: "fresh"})
	if err != nil {
		t.Fatalf("resolve after a swap: %v (route %+v)", err, route)
	}
	if client == nil {
		t.Fatal("resolve returned a nil client for a model the new catalog lists")
	}
}

// TestSurfaceSwapIsAtomicUnderReaders pins the pairing under concurrency: every
// reader either sees the old pair or the new pair, never a catalog from one and a
// client map from the other. Run with -race, the same test is what catches a
// split write.
func TestSurfaceSwapIsAtomicUnderReaders(t *testing.T) {
	server := httptest.NewServer(nil)
	t.Cleanup(server.Close)

	store := newTestStore(t)
	first := surfaceFor(t, server.URL, "a")
	runner := New(Config{
		Catalog: first.Catalog(), Clients: first.clients,
		Provider: "p", Model: "a", Store: store,
	})
	t.Cleanup(runner.Close)

	stop := make(chan struct{})
	var wait sync.WaitGroup
	for reader := 0; reader < 4; reader++ {
		wait.Add(1)
		go func() {
			defer wait.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				// Each iteration must resolve: whichever surface is current, its
				// catalog and its clients were installed together.
				if _, _, err := runner.resolve(modelconfig.Selection{Provider: "p", Model: "a"}); err != nil {
					t.Errorf("resolve during a swap: %v", err)
					return
				}
				_ = runner.Catalog()
			}
		}()
	}
	for swap := 0; swap < 200; swap++ {
		runner.ReplaceSurface(surfaceFor(t, server.URL, "a"))
	}
	close(stop)
	wait.Wait()
}

// TestRunnerSurvivesADefaultReplacedByARefresh pins the re-normalization: a live
// overlay can replace the provider a saved default names, and the runner must fall
// back to a route it can still serve instead of pointing at a provider that is
// gone.
func TestRunnerSurvivesADefaultReplacedByARefresh(t *testing.T) {
	server := httptest.NewServer(nil)
	t.Cleanup(server.Close)

	store := newTestStore(t)
	runner := New(Config{
		Catalog:  surfaceFor(t, server.URL, "a").Catalog(),
		Provider: "p", Model: "a", Store: store,
	})
	t.Cleanup(runner.Close)

	// A refresh that renames the provider entirely.
	provider := modelconfig.Provider{
		ID: "q", Name: "q", Protocol: llm.ProtocolOpenAIChat, BaseURL: server.URL, APIKey: "k",
		Models: []modelconfig.Model{{ID: "b", Name: "b", ContextWindow: 1000000}},
	}
	catalog := &modelconfig.Catalog{
		Providers:            []modelconfig.Provider{provider},
		DefaultContextWindow: modelconfig.DefaultLiveContextWindow,
	}
	catalog.Normalize()
	runner.ReplaceSurface(NewSurface(catalog, map[string]*llm.Client{
		routeKey("q", "b"): llm.New(llm.Config{BaseURL: server.URL, Model: "b", APIKey: "k"}),
	}))

	if got := runner.Catalog().Default; got.Provider != "q" || got.Model != "b" {
		t.Fatalf("default after the swap = %+v, want q/b", got)
	}
	opened := newTestSession(t, store)
	selection := runner.currentSelection(opened)
	if _, _, err := runner.resolve(selection); err != nil {
		t.Fatalf("resolved selection %+v: %v", selection, err)
	}
}

var _ = context.Background
