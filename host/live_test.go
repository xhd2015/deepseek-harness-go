package host

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
)

// liveGateway serves one listing and records the query it was asked with.
type liveGateway struct {
	rows []map[string]any
	mu   sync.Mutex
	// query and hits are written by the handler goroutine, so every read and
	// write goes through mu: the race detector is right to flag a bare field here
	// even though the product code is what the test is about.
	query string
	// hits counts probes, so a test can tell one probe from two.
	hits int
}

func (g *liveGateway) lastQuery() string {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.query
}

func (g *liveGateway) setRows(rows []map[string]any) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.rows = rows
}

func (g *liveGateway) start(t *testing.T) string {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.URL.Path != "/v1/models" {
			http.NotFound(writer, request)
			return
		}
		g.mu.Lock()
		g.hits++
		g.query = request.URL.RawQuery
		rows := g.rows
		g.mu.Unlock()
		writer.Header().Set("content-type", "application/json")
		_ = json.NewEncoder(writer).Encode(map[string]any{"data": rows})
	}))
	t.Cleanup(server.Close)
	return server.URL
}

// writeDeployment lays out the two files the runtime reads, exactly where
// `models sync` and the patch loader look for them.
func writeDeployment(t *testing.T, patch, overrides string) string {
	t.Helper()
	dataDir := t.TempDir()
	dir := filepath.Join(dataDir, "profiles", "web")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if patch != "" {
		if err := os.WriteFile(filepath.Join(dir, "cordis.patch.yml"), []byte(patch), 0o644); err != nil {
			t.Fatalf("write patch: %v", err)
		}
	}
	if overrides != "" {
		if err := os.WriteFile(filepath.Join(dir, "cordis.overrides.yml"), []byte(overrides), 0o644); err != nil {
			t.Fatalf("write overrides: %v", err)
		}
	}
	return dataDir
}

// buildSurfaceFor runs the real host assembly path — no `models sync`, no
// hand-built LiveShell — so the test exercises what a deployment gets.
func buildSurfaceFor(t *testing.T, opts Options) (*modelconfig.Catalog, map[string]int) {
	t.Helper()
	// A real /dev/null handle, not os.NewFile(0, ...): NewFile takes the
	// descriptor number as the descriptor, so NewFile(0, os.DevNull) wraps fd 0
	// (stdin) and names it /dev/null. A loop that builds a handler per iteration
	// then leaks a descriptor per iteration until dials start failing.
	if devNull, err := os.OpenFile(os.DevNull, os.O_WRONLY, 0); err == nil {
		t.Cleanup(func() { _ = devNull.Close() })
		opts.Stdout = devNull
	}
	logf := func(format string, args ...any) { t.Logf(format, args...) }
	if err := opts.ApplyDefaults(); err != nil {
		t.Fatalf("ApplyDefaults: %v", err)
	}
	catalog, _, err := buildModelSurface(opts, logf)
	if err != nil {
		t.Fatalf("buildModelSurface: %v", err)
	}
	shells, _, err := liveShells(opts, catalog, logf)
	if err != nil {
		t.Fatalf("liveShells: %v", err)
	}
	if len(shells) == 0 {
		t.Fatal("no live shell; the default shell was not applied")
	}
	warned := map[string]bool{}
	providers, failures := modelconfig.SynthesizeShell(shells[0], mustFetch(t, shells[0]))
	merged := mergeLive(catalog, providers, failures, logf, warned)
	windows := map[string]int{}
	for _, provider := range merged.Providers {
		for _, model := range provider.Models {
			windows[provider.ID+"/"+model.ID] = model.ContextWindow
		}
	}
	return merged, windows
}

func mustFetch(t *testing.T, shell modelconfig.LiveShell) []modelconfig.LiveRow {
	t.Helper()
	// A client per fetch, with keep-alives off. http.DefaultClient pools idle
	// connections by host:port, and httptest hands out ports from a small range:
	// a later test that lands on a port an earlier test pooled would reuse a
	// connection whose server is gone and block until the probe timeout. That is
	// a property of the shared default client, not of the probe.
	client := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}
	rows, err := modelconfig.FetchLiveRows(t.Context(), shell, client)
	if err != nil {
		t.Fatalf("FetchLiveRows: %v", err)
	}
	return rows
}

// TestHostAppliesTheDeploymentOverrideFileToLiveRoutes is the product path this
// feature exists for.
//
// The gateway advertises a megatoken window on the route the operator measured at
// 30,000, and the override file records that measurement using the key the
// generator writes. Nothing here runs `models sync` and nothing constructs a
// LiveShell by hand, so a runtime path that forgot to read the file would show up
// here as the gateway's number instead of the operator's.
func TestHostAppliesTheDeploymentOverrideFileToLiveRoutes(t *testing.T) {
	gateway := &liveGateway{rows: []map[string]any{{
		"id":             "deepseek-v4.1-flash",
		"owned_by":       "opencode",
		"protocol":       "openai-chat",
		"context_window": 1000000,
	}}}
	url := gateway.start(t)

	patch := `- id: llm-pi-ai
  config:
    providers:
      llm-proxy-opencode:
        displayName: opencode
        api: openai-chat
        baseURL: http://127.0.0.1:8890/v1
        models:
          - id: deepseek-v4.1-flash
            name: DeepSeek V4.1 Flash
`
	overrides := `models:
  llm-proxy-opencode/deepseek-v4.1-flash:
    contextWindow: 30000
    reason: "203k rejected; keep the value compaction was tuned to"
`
	dataDir := writeDeployment(t, patch, overrides)
	_, windows := buildSurfaceFor(t, Options{DataDir: dataDir, ModelListingBaseURL: url})

	if got := windows["llm-proxy-opencode/deepseek-v4.1-flash"]; got != 30000 {
		t.Fatalf("window = %d, want the override file's 30000; the runtime listing dropped it", got)
	}
	if got := gateway.lastQuery(); got != "agent-runner=dsh" {
		t.Fatalf("listing query = %q, want agent-runner=dsh", got)
	}
}

// TestHostLiveOverridesProtocolFromListing pins the wire decision: the listing
// names it, so the route uses it, and the override file can still force another.
func TestHostLiveOverridesProtocolFromListing(t *testing.T) {
	gateway := &liveGateway{rows: []map[string]any{{
		"id":       "gpt-6-luna",
		"owned_by": "codex",
		"protocol": "openai-responses",
	}}}
	url := gateway.start(t)
	dataDir := writeDeployment(t, "", "")
	catalog, _ := buildSurfaceFor(t, Options{DataDir: dataDir, ModelListingBaseURL: url})

	var found bool
	for _, provider := range catalog.Providers {
		if provider.ID != "llm-proxy-codex" {
			continue
		}
		found = true
		if provider.Protocol != "openai-responses" {
			t.Fatalf("protocol = %q, want the listing's openai-responses", provider.Protocol)
		}
		if provider.BaseURL != url+"/v1" {
			t.Fatalf("baseURL = %q, want %s/v1", provider.BaseURL, url)
		}
	}
	if !found {
		t.Fatalf("no llm-proxy-codex provider in %d providers", len(catalog.Providers))
	}
}

// TestHostLiveKeepsStaticRoutesWhenTheProbeFails pins the merge rule. A gateway
// that is down must not empty the catalog: the patch is served the whole time, and
// there is no "fall back to the file" step because the file never stopped being
// served.
func TestHostLiveKeepsStaticRoutesWhenTheProbeFails(t *testing.T) {
	dead := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, _ *http.Request) {
		http.Error(writer, "boom", http.StatusBadGateway)
	}))
	t.Cleanup(dead.Close)

	patch := `- id: llm-pi-ai
  config:
    providers:
      llm-proxy-static:
        displayName: static
        api: openai-chat
        baseURL: http://127.0.0.1:8890/v1
        models:
          - id: kept
            name: Kept
            contextWindow: 500000
`
	dataDir := writeDeployment(t, patch, "")
	logf := func(format string, args ...any) { t.Logf(format, args...) }
	opts := Options{DataDir: dataDir, ModelListingBaseURL: dead.URL}
	if err := opts.ApplyDefaults(); err != nil {
		t.Fatalf("ApplyDefaults: %v", err)
	}
	staticCatalog, _, err := buildModelSurface(opts, logf)
	if err != nil {
		t.Fatalf("buildModelSurface: %v", err)
	}
	shells, overridesPath, err := liveShells(opts, staticCatalog, logf)
	if err != nil {
		t.Fatalf("liveShells: %v", err)
	}
	controller := modelconfig.NewLiveController(shells, logf, nil)
	// MaxAgeMs < 0 keeps the probe from scheduling a background refresh.
	for index := range shells {
		shells[index].MaxAgeMs = -1
	}
	controller.SetShells(shells)
	if err := controller.Refresh(t.Context()); err != nil {
		t.Fatalf("Refresh: %v", err)
	}
	if got := controller.Routes(); len(got) != 0 {
		t.Fatalf("overlay after a failed probe = %+v, want none", got)
	}
	merged := mergeLive(staticCatalog, controller.Routes(), controller.Failures(), logf, map[string]bool{})
	if len(merged.Providers) != 1 || merged.Providers[0].ID != "llm-proxy-static" {
		t.Fatalf("providers = %+v, want the static one still served", merged.Providers)
	}
	if merged.Providers[0].Models[0].ContextWindow != 500000 {
		t.Fatalf("static window changed: %+v", merged.Providers[0].Models[0])
	}
	_ = overridesPath
}

// TestHostDefaultShellIsGroupedAndFiltered pins the defaults a host that names no
// flag gets. Grouping is the one that cannot be left to the patch: without it the
// route ids become `llm-proxy`, and every session that selected
// `llm-proxy-opencode/...` loses its model.
func TestHostDefaultShellIsGroupedAndFiltered(t *testing.T) {
	opts := Options{}
	if err := opts.ApplyDefaults(); err != nil {
		t.Fatalf("ApplyDefaults: %v", err)
	}
	if len(opts.ModelListingDynamic) != 1 {
		t.Fatalf("shells = %v, want exactly the deployment default", opts.ModelListingDynamic)
	}
	specs, err := modelconfig.ParseLiveSpecs(opts.ModelListingDynamic)
	if err != nil {
		t.Fatalf("ParseLiveSpecs: %v", err)
	}
	if specs[0].ID != DefaultModelListingID {
		t.Fatalf("id = %q", specs[0].ID)
	}
	if specs[0].BaseURL != DefaultModelListingBaseURL {
		t.Fatalf("baseURL = %q", specs[0].BaseURL)
	}
	if !specs[0].GroupByProviders {
		t.Fatal("groupByProviders = false; route ids would lose their shell prefix")
	}
	if specs[0].AgentRunner != modelconfig.DefaultLiveAgentRunner {
		t.Fatalf("agentRunner = %q", specs[0].AgentRunner)
	}
}

// TestHostLiveCanBeDisabled pins the opt-out: a deployment with no gateway, and
// every test that wants the static layer alone, needs to say so and get a catalog
// that never probes.
func TestHostLiveCanBeDisabled(t *testing.T) {
	for _, token := range []string{"off", "none", "OFF"} {
		opts := Options{ModelListingDynamic: []string{token}}
		if err := opts.ApplyDefaults(); err != nil {
			t.Fatalf("ApplyDefaults: %v", err)
		}
		if len(opts.ModelListingDynamic) != 0 {
			t.Fatalf("%q: shells = %v, want none", token, opts.ModelListingDynamic)
		}
	}
}

// TestHostLiveShellDedupeOptionsWin pins the collision rule. Two shells under one
// id would each delete the other's routes on every refresh, which is not a
// behaviour anyone asked for; the explicit flag wins and the patch route is
// announced as shadowed.
func TestHostLiveShellDedupeOptionsWin(t *testing.T) {
	patch := `- id: llm-pi-ai
  config:
    providers:
      llm-proxy:
        displayName: from-patch
        modelListingMode: dynamic
        baseURL: http://127.0.0.1:9999
        groupByProviders: true
`
	dataDir := writeDeployment(t, patch, "")
	logf := func(format string, args ...any) { t.Logf(format, args...) }
	opts := Options{
		DataDir:             dataDir,
		ModelListingDynamic: []string{"llm-proxy=http://127.0.0.1:8890,groupByProviders=true"},
	}
	if err := opts.ApplyDefaults(); err != nil {
		t.Fatalf("ApplyDefaults: %v", err)
	}
	staticCatalog, _, err := buildModelSurface(opts, logf)
	if err != nil {
		t.Fatalf("buildModelSurface: %v", err)
	}
	shells, _, err := liveShells(opts, staticCatalog, logf)
	if err != nil {
		t.Fatalf("liveShells: %v", err)
	}
	if len(shells) != 1 {
		t.Fatalf("shells = %d, want 1 (the flag's)", len(shells))
	}
	if shells[0].BaseURL != "http://127.0.0.1:8890" {
		t.Fatalf("baseURL = %q, want the flag's", shells[0].BaseURL)
	}
}

// TestHostLiveOverridesReloadOnRefresh pins the edit-refresh loop: a person who
// changes a window in the override file gets it on the next refresh, without a
// restart and without re-running `models sync`.
func TestHostLiveOverridesReloadOnRefresh(t *testing.T) {
	gateway := &liveGateway{rows: []map[string]any{{
		"id":             "m",
		"owned_by":       "delta",
		"protocol":       "openai-chat",
		"context_window": 1000000,
	}}}
	url := gateway.start(t)
	overrides := `models:
  llm-proxy-delta/m:
    contextWindow: 30000
`
	dataDir := writeDeployment(t, "", overrides)
	opts := Options{DataDir: dataDir, ModelListingBaseURL: url}
	logf := func(format string, args ...any) { t.Logf(format, args...) }
	if err := opts.ApplyDefaults(); err != nil {
		t.Fatalf("ApplyDefaults: %v", err)
	}
	catalog, _, err := buildModelSurface(opts, logf)
	if err != nil {
		t.Fatalf("buildModelSurface: %v", err)
	}
	shells, overridesPath, err := liveShells(opts, catalog, logf)
	if err != nil {
		t.Fatalf("liveShells: %v", err)
	}
	live := startLiveOverlay(opts, shells, overridesPath, logf)
	t.Cleanup(live.stop)
	if err := live.refresh(t.Context()); err != nil {
		t.Fatalf("refresh: %v", err)
	}
	windowOf := func() int {
		for _, provider := range liveProviderSnapshot(live) {
			if provider.ID != "llm-proxy-delta" {
				continue
			}
			return provider.Models[0].ContextWindow
		}
		return 0
	}
	if got := windowOf(); got != 30000 {
		t.Fatalf("window = %d, want the file's 30000", got)
	}

	// The operator raises the number and refreshes; the next probe must see it.
	if err := os.WriteFile(filepath.Join(filepath.Dir(filepath.Join(dataDir, "profiles", "web", "x")), "cordis.overrides.yml"),
		[]byte("models:\n  llm-proxy-delta/m:\n    contextWindow: 262144\n"), 0o644); err != nil {
		t.Fatalf("rewrite overrides: %v", err)
	}
	if err := live.refresh(t.Context()); err != nil {
		t.Fatalf("refresh: %v", err)
	}
	if got := windowOf(); got != 262144 {
		t.Fatalf("window after edit = %d, want 262144", got)
	}
}

// liveProviderSnapshot is the overlay the surface currently shows.
func liveProviderSnapshot(live *liveSurface) []modelconfig.Provider {
	return liveProviders(live)
}

// TestLiveShellsReadThePatchSecondEntryPoint pins the profile-level entry: a patch
// that declares modelListingMode dynamic is probed too, with its own wire
// settings, and a dynamic route may not carry a models list.
func TestLiveShellsReadThePatchSecondEntryPoint(t *testing.T) {
	patch := `- id: llm-pi-ai
  config:
    providers:
      llm-proxy:
        displayName: from-patch
        modelListingMode: dynamic
        baseURL: http://127.0.0.1:9999
        groupByProviders: true
        agentRunner: codex
        modelsTimeoutMs: 1500
`
	dataDir := writeDeployment(t, patch, "")
	logf := func(format string, args ...any) { t.Logf(format, args...) }
	opts := Options{DataDir: dataDir, ModelListingDynamic: []string{"off"}}
	if err := opts.ApplyDefaults(); err != nil {
		t.Fatalf("ApplyDefaults: %v", err)
	}
	catalog, _, err := buildModelSurface(opts, logf)
	if err != nil {
		t.Fatalf("buildModelSurface: %v", err)
	}
	shells, _, err := liveShells(opts, catalog, logf)
	if err != nil {
		t.Fatalf("liveShells: %v", err)
	}
	if len(shells) != 1 {
		t.Fatalf("shells = %d, want the patch's one", len(shells))
	}
	if shells[0].BaseURL != "http://127.0.0.1:9999" || shells[0].AgentRunner != "codex" {
		t.Fatalf("shell = %+v", shells[0])
	}
	if shells[0].TimeoutMs != 1500 {
		t.Fatalf("timeout = %d, want the patch's 1500", shells[0].TimeoutMs)
	}
}

// TestLiveShellsRejectDynamicWithModels pins DSH's refusal: a route that is both
// discovered and hand-listed has two answers, and silently preferring one would
// hide the mistake.
func TestLiveShellsRejectDynamicWithModels(t *testing.T) {
	patch := `- id: llm-pi-ai
  config:
    providers:
      llm-proxy:
        modelListingMode: dynamic
        baseURL: http://127.0.0.1:9999
        models:
          - id: listed
`
	dataDir := writeDeployment(t, patch, "")
	opts := Options{DataDir: dataDir, ModelListingDynamic: []string{"off"}}
	if err := opts.ApplyDefaults(); err != nil {
		t.Fatalf("ApplyDefaults: %v", err)
	}
	if _, _, err := buildModelSurface(opts, func(string, ...any) {}); err == nil {
		t.Fatal("a dynamic route beside a models list was accepted")
	}
}

// TestLiveShellsRejectDynamicWithoutBaseURL is the other refusal.
func TestLiveShellsRejectDynamicWithoutBaseURL(t *testing.T) {
	patch := `- id: llm-pi-ai
  config:
    providers:
      llm-proxy:
        modelListingMode: dynamic
`
	dataDir := writeDeployment(t, patch, "")
	opts := Options{DataDir: dataDir, ModelListingDynamic: []string{"off"}}
	if err := opts.ApplyDefaults(); err != nil {
		t.Fatalf("ApplyDefaults: %v", err)
	}
	if _, _, err := buildModelSurface(opts, func(string, ...any) {}); err == nil {
		t.Fatal("a dynamic route without baseURL was accepted")
	}
}

var _ = time.Second

// TestHostKeepsMixedProtocolRowsInOneRoute is the product path for the shape that
// used to vanish: a gateway answering 200 with an Anthropic-shaped route and an
// OpenAI Responses route under one owned_by must serve both, under one provider
// id, with each model's client built for its own wire.
//
// Before this, the group was dropped whole, the patch's stale snapshot of the same
// provider stayed served, and the model picker showed 8 models for a gateway
// advertising 48 — with an empty failures array and nothing in the log to say why.
func TestHostKeepsMixedProtocolRowsInOneRoute(t *testing.T) {
	gateway := &liveGateway{rows: []map[string]any{
		{"id": "claude-opus-5", "owned_by": "compass-api", "protocol": "anthropic-messages"},
		{"id": "claude-haiku-5-5", "owned_by": "compass-api", "protocol": "anthropic-messages"},
		{"id": "dola-seed-evolving", "owned_by": "compass-api", "protocol": "openai-responses"},
	}}
	url := gateway.start(t)
	dataDir := writeDeployment(t, "", "")
	catalog, _ := buildSurfaceFor(t, Options{DataDir: dataDir, ModelListingBaseURL: url})

	var route *modelconfig.Provider
	for index := range catalog.Providers {
		if catalog.Providers[index].ID == "llm-proxy-compass-api" {
			route = &catalog.Providers[index]
		}
	}
	if route == nil {
		t.Fatalf("no llm-proxy-compass-api route in %d providers", len(catalog.Providers))
	}
	if len(route.Models) != 3 {
		t.Fatalf("models = %d, want all three: %+v", len(route.Models), route.Models)
	}
	// No protocol-suffixed sibling: one owned_by is one route. The static
	// fallback (deepseek/deepseek-chat) is a separate provider and stays.
	for _, provider := range catalog.Providers {
		if strings.HasPrefix(provider.ID, "llm-proxy-compass-api-") {
			t.Fatalf("the mixed group was split into %q; one owned_by is one route", provider.ID)
		}
	}
	// The clients are what a turn is actually built from, so this is the assertion
	// that matters: two models on the same route, two different wires.
	clients := buildClients(catalog, t.Logf)
	if len(clients) != catalog.RouteCount() {
		t.Fatalf("clients = %d, want one per route (%d)", len(clients), catalog.RouteCount())
	}
	for _, id := range []string{"claude-opus-5", "dola-seed-evolving"} {
		route, err := catalog.Resolve(modelconfig.Selection{Provider: "llm-proxy-compass-api", Model: id})
		if err != nil {
			t.Fatalf("resolve %s: %v", id, err)
		}
		if clients[route.Provider+"\x00"+route.Model] == nil {
			t.Fatalf("%s has no client", id)
		}
	}
	anthropic, err := catalog.Resolve(modelconfig.Selection{Provider: "llm-proxy-compass-api", Model: "claude-opus-5"})
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	responses, err := catalog.Resolve(modelconfig.Selection{Provider: "llm-proxy-compass-api", Model: "dola-seed-evolving"})
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if anthropic.Protocol != "anthropic-messages" || responses.Protocol != "openai-responses" {
		t.Fatalf("resolved protocols = %q, %q", anthropic.Protocol, responses.Protocol)
	}
	if anthropic.BaseURL != responses.BaseURL {
		t.Fatalf("one route, two baseURLs: %q vs %q", anthropic.BaseURL, responses.BaseURL)
	}
	if len(catalog.Failures) != 0 {
		t.Fatalf("failures = %#v, want none when every row was served", catalog.Failures)
	}
}

// TestHostReportsRowsItCannotServe pins the visible half of the fix. A wire this
// build cannot speak is dropped, and `models/catalog` says so — the difference
// between "the gateway serves 2 models" and "the gateway serves 3 and we dropped
// one" is the whole reason this failure went unexplained.
func TestHostReportsRowsItCannotServe(t *testing.T) {
	gateway := &liveGateway{rows: []map[string]any{
		{"id": "kept", "owned_by": "vendor", "protocol": "openai-responses"},
		{"id": "gemini-4-argon", "owned_by": "vendor", "protocol": "google-generative-ai"},
	}}
	url := gateway.start(t)
	dataDir := writeDeployment(t, "", "")
	catalog, _ := buildSurfaceFor(t, Options{DataDir: dataDir, ModelListingBaseURL: url})

	var reported bool
	for _, failure := range catalog.Failures {
		if failure.ID == "gemini-4-argon" {
			reported = true
			if !strings.Contains(failure.Message, "Google Generative AI") {
				t.Fatalf("failure message = %q", failure.Message)
			}
		}
	}
	if !reported {
		t.Fatalf("the unsupported row was not reported: %#v", catalog.Failures)
	}
	for _, provider := range catalog.Providers {
		for _, model := range provider.Models {
			if model.ID == "gemini-4-argon" {
				t.Fatalf("the unsupported model was served anyway: %+v", model)
			}
		}
	}
}

// TestHostEmptyPatchServesOnlyTheListing pins the shape a deployment reaches
// when it keeps its model list where it belongs: an empty patch file and a
// runtime listing.
//
// The legacy fallback used to answer this with a `deepseek/deepseek-chat` route
// and make it the default, so an empty patch was indistinguishable from a
// deployment with no catalog: the picker gained a route no gateway serves, and
// mergeLive preserved that selection because a static default always wins.
func TestHostEmptyPatchServesOnlyTheListing(t *testing.T) {
	gateway := &liveGateway{rows: []map[string]any{
		{"id": "claude-opus-5", "owned_by": "compass-api", "protocol": "anthropic-messages"},
		{"id": "grok-4.5", "owned_by": "grok", "protocol": "openai-responses"},
	}}
	url := gateway.start(t)
	dataDir := writeDeployment(t, "", "")
	catalog, _ := buildSurfaceFor(t, Options{DataDir: dataDir, ModelListingBaseURL: url})

	var providers []string
	for _, provider := range catalog.Providers {
		providers = append(providers, provider.ID)
	}
	if len(providers) != 2 {
		t.Fatalf("providers = %v, want the listing's two", providers)
	}
	for _, id := range providers {
		if id == "deepseek" {
			t.Fatal("an empty patch beside a live listing still produced the vendor default")
		}
	}
	if catalog.Default.Provider == "deepseek" || catalog.Default.Provider == "" {
		t.Fatalf("default = %s/%s, want a route the listing served",
			catalog.Default.Provider, catalog.Default.Model)
	}
}

// TestHostEmptyPatchWithoutAListingKeepsTheVendorDefault is the other side: a
// host with neither a patch nor a listing has to serve something, so the single
// deepseek route stays.
func TestHostEmptyPatchWithoutAListingKeepsTheVendorDefault(t *testing.T) {
	dataDir := writeDeployment(t, "", "")
	opts := Options{DataDir: dataDir, ModelListingDynamic: []string{"off"}}
	if err := opts.ApplyDefaults(); err != nil {
		t.Fatalf("ApplyDefaults: %v", err)
	}
	catalog, _, err := buildModelSurface(opts, func(string, ...any) {})
	if err != nil {
		t.Fatalf("buildModelSurface: %v", err)
	}
	if len(catalog.Providers) != 1 || catalog.Providers[0].ID != "deepseek" {
		t.Fatalf("providers = %+v, want the single vendor route", catalog.Providers)
	}
	if _, ok := buildClients(catalog, t.Logf)[modelRouteKey("deepseek", "deepseek-chat")]; !ok {
		t.Fatal("the vendor route has no client")
	}
}

// TestHostDefaultSurvivesAnEmptyPatchListing is the ordering this file exists
// for: a patch whose only statement is the model a new session starts on.
//
// mergeLive preserves the static selection and then re-resolves it, which
// replaces an unresolvable one with the first route in catalog order. With no
// provider blocks that re-resolution always failed, so the declared default was
// silently swapped for whichever provider sorted first.
func TestHostDefaultSurvivesAnEmptyPatchListing(t *testing.T) {
	gateway := &liveGateway{rows: []map[string]any{
		{"id": "aaa-first", "owned_by": "a-vendor", "protocol": "openai-responses"},
		{"id": "chosen", "owned_by": "z-vendor", "protocol": "openai-responses"},
	}}
	url := gateway.start(t)
	patch := "- id: agent-default-model\n  config:\n    provider: llm-proxy-z-vendor\n    model: chosen\n"
	dataDir := writeDeployment(t, patch, "")
	catalog, _ := buildSurfaceFor(t, Options{DataDir: dataDir, ModelListingBaseURL: url})

	if catalog.Default.Provider != "llm-proxy-z-vendor" || catalog.Default.Model != "chosen" {
		t.Fatalf("default = %s/%s, want the declared llm-proxy-z-vendor/chosen; the listing order won",
			catalog.Default.Provider, catalog.Default.Model)
	}
	// And it must still resolve, or the picker would open on a route it cannot use.
	if _, err := catalog.Resolve(catalog.Default); err != nil {
		t.Fatalf("the kept default does not resolve: %v", err)
	}
	if _, ok := buildClients(catalog, t.Logf)[modelRouteKey("llm-proxy-z-vendor", "chosen")]; !ok {
		t.Fatal("the default route has no client")
	}
}
