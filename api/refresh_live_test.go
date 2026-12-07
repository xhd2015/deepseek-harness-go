package api

import (
	"context"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestRefreshModelCatalogReprobesTheListing pins the refresh contract.
//
// DSH's models/refreshModelCatalog re-probes every provider listing before
// describing the catalog (packages/api/settings-controller/src/models.ts), so a
// model published a minute ago appears without a restart. dsh-go's used to only
// re-read the patch file, which cannot discover anything the file did not already
// contain.
func TestRefreshModelCatalogReprobesTheListing(t *testing.T) {
	store := newTestStoreForAPI(t)
	runner := agent.New(agent.Config{
		Catalog:  catalogWith(t, "p", "before"),
		Provider: "p", Model: "before", Store: store,
		DisableTitleProvider: true,
	})
	t.Cleanup(runner.Close)

	var probes int
	service := New(Config{
		Store:  store,
		Runner: runner,
		RefreshLive: func(context.Context) error {
			probes++
			// The second probe publishes a model the first one did not have, which
			// is what a gateway does when a route is added.
			next := catalogWith(t, "p", "before", "published")
			runner.ReplaceSurface(agent.NewSurface(next, clientsFor(t, next)))
			return nil
		},
	})

	first := catalogIDs(t, mustCatalog(t, service))
	if probes != 0 {
		t.Fatalf("probes before the call = %d, want 0", probes)
	}
	if _, ok := first["published"]; ok {
		t.Fatal("a model appeared before the listing was re-probed")
	}

	again := catalogIDs(t, mustRefresh(t, service))
	if probes != 1 {
		t.Fatalf("probes = %d, want exactly one forced re-probe", probes)
	}
	if !again["published"] {
		t.Fatalf("models after refresh = %v, want the newly published one", again)
	}
}

// TestCatalogReadsTheRunnersCurrentSnapshot pins the source of the answer. A
// service that kept the catalog pointer it was built with would keep describing
// routes the gateway no longer serves, and hide the ones it started serving.
func TestCatalogReadsTheRunnersCurrentSnapshot(t *testing.T) {
	store := newTestStoreForAPI(t)
	runner := agent.New(agent.Config{
		Catalog:  catalogWith(t, "p", "before"),
		Provider: "p", Model: "before", Store: store,
		DisableTitleProvider: true,
	})
	t.Cleanup(runner.Close)

	// The config points at the boot catalog, which is what the old accessor read.
	boot := catalogWith(t, "p", "before")
	service := New(Config{Store: store, Runner: runner, Catalog: boot})

	next := catalogWith(t, "q", "after")
	runner.ReplaceSurface(agent.NewSurface(next, clientsFor(t, next)))

	ids := catalogIDs(t, mustCatalog(t, service))
	if !ids["after"] || ids["before"] {
		t.Fatalf("models = %v, want the runner's current snapshot", ids)
	}
}

func newTestStoreForAPI(t *testing.T) *session.Store {
	t.Helper()
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	return store
}

func catalogWith(t *testing.T, provider string, models ...string) *modelconfig.Catalog {
	t.Helper()
	entry := modelconfig.Provider{ID: provider, Name: provider, Protocol: llm.ProtocolOpenAIChat, BaseURL: "http://127.0.0.1:1/v1"}
	for _, id := range models {
		entry.Models = append(entry.Models, modelconfig.Model{ID: id, Name: id, ContextWindow: 1000000})
	}
	catalog := &modelconfig.Catalog{
		Providers:            []modelconfig.Provider{entry},
		DefaultContextWindow: modelconfig.DefaultLiveContextWindow,
	}
	catalog.Normalize()
	return catalog
}

func clientsFor(t *testing.T, catalog *modelconfig.Catalog) map[string]*llm.Client {
	t.Helper()
	clients := map[string]*llm.Client{}
	for _, provider := range catalog.Providers {
		for _, model := range provider.Models {
			clients[provider.ID+"\x00"+model.ID] = llm.New(llm.Config{
				BaseURL: provider.BaseURL, Model: model.ID, APIKey: "k",
			})
		}
	}
	return clients
}

func mustCatalog(t *testing.T, service *Service) map[string]any {
	t.Helper()
	value, err := service.modelCatalog(nil)
	if err != nil {
		t.Fatalf("models/catalog: %v", err)
	}
	return value.(map[string]any)
}

func mustRefresh(t *testing.T, service *Service) map[string]any {
	t.Helper()
	value, err := service.refreshModelCatalog(nil)
	if err != nil {
		t.Fatalf("models/refreshModelCatalog: %v", err)
	}
	return value.(map[string]any)
}

func catalogIDs(t *testing.T, value map[string]any) map[string]bool {
	t.Helper()
	out := map[string]bool{}
	groups, _ := value["groups"].([]map[string]any)
	for _, group := range groups {
		models, _ := group["models"].([]map[string]any)
		for _, model := range models {
			if id, ok := model["id"].(string); ok {
				out[id] = true
			}
		}
	}
	return out
}
