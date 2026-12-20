package modelconfig

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/llm"
)

func liveServer(t *testing.T, rows []map[string]any) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.URL.Path != "/v1/models" {
			http.NotFound(writer, request)
			return
		}
		writer.Header().Set("content-type", "application/json")
		_ = json.NewEncoder(writer).Encode(map[string]any{"data": rows})
	}))
	t.Cleanup(server.Close)
	return server
}

// TestLiveListingAliases pins the field spellings DSH accepts. A gateway that
// spells a capacity `context_length` is readable; reading only the canonical
// name would silently see zero and fall through to a default that was never the
// gateway's answer.
func TestLiveListingAliases(t *testing.T) {
	raw := []byte(`{"data":[
      {"id":"a/one","display_name":"One","owned_by":"a","protocol":"anthropic-messages",
       "context_length":200000,"max_output_tokens":64000},
      {"id":"a/two","name":"Two","owned_by":"a","protocol":"anthropic-messages",
       "contextWindow":500000,"maxTokens":1000}
    ]}`)
	rows, err := ParseLiveListing(raw)
	if err != nil {
		t.Fatalf("ParseLiveListing: %v", err)
	}
	if len(rows) != 2 {
		t.Fatalf("rows = %d, want 2", len(rows))
	}
	if rows[0].ContextWindow != 200000 || rows[0].MaxTokens != 64000 {
		t.Fatalf("aliased row = %+v, want 200000/64000", rows[0])
	}
	if rows[0].Name != "One" {
		t.Fatalf("display_name not read: %+v", rows[0])
	}
	if rows[1].ContextWindow != 500000 || rows[1].Name != "Two" {
		t.Fatalf("camelCase row = %+v", rows[1])
	}
}

// TestLiveGroupedRouteIds pins the route naming: the shell prefixes every
// `owned_by`, so `llm-proxy-opencode` keeps matching the ids historical sessions
// recorded. A shell that forgot to group would name one provider `llm-proxy` and
// orphan those sessions.
func TestLiveGroupedRouteIds(t *testing.T) {
	shell := LiveShell{LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: "http://gw:8890", GroupByProviders: true}}
	providers := SynthesizeProviders(shell, []LiveRow{
		{ID: "m1", OwnedBy: "alpha", Protocol: "anthropic-messages"},
		{ID: "m2", OwnedBy: "beta", Protocol: "openai-chat"},
		{ID: "no-owner"},
	})
	if len(providers) != 2 {
		t.Fatalf("providers = %d, want 2 (the ownerless row is dropped)", len(providers))
	}
	if providers[0].ID != "llm-proxy-alpha" || providers[1].ID != "llm-proxy-beta" {
		t.Fatalf("route ids = %q, %q", providers[0].ID, providers[1].ID)
	}
	// Every protocol posts under /v1. This assertion used to read "anthropic posts
	// to the bare origin", copied from DSH — where the Anthropic SDK supplies the
	// `/v1` half of the path. Here the encoder supplies only `/messages`, so the
	// old expectation described `http://gw:8890/messages`, a path no gateway
	// routes. Asserting it made the test the place the bug was enshrined.
	for index, want := range []string{"http://gw:8890/v1", "http://gw:8890/v1"} {
		if got := providers[index].BaseURL; got != want {
			t.Fatalf("%s baseURL = %q, want %q", providers[index].Protocol, got, want)
		}
	}
}

// TestLiveProtocolDefaultsToResponses pins the fallback. dsh-go's generator
// defaults to openai-chat on purpose; a live route has no such history, and DSH
// answers openai-responses when the listing states no protocol.
func TestLiveProtocolDefaultsToResponses(t *testing.T) {
	shell := LiveShell{LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: "http://gw:8890", GroupByProviders: true}}
	providers := SynthesizeProviders(shell, []LiveRow{{ID: "m", OwnedBy: "gamma"}})
	if len(providers) != 1 {
		t.Fatalf("providers = %d", len(providers))
	}
	if providers[0].Protocol != "openai-responses" {
		t.Fatalf("protocol = %q, want openai-responses", providers[0].Protocol)
	}
	if providers[0].BaseURL != "http://gw:8890/v1" {
		t.Fatalf("baseURL = %q", providers[0].BaseURL)
	}
}

// TestLiveProtocolFromListing pins the other direction: a listing that names a
// wire is believed, and the provider override may still force another one. The
// previous generator ignored the listing here, which is how a route could
// silently change wire between chat and responses.
func TestLiveProtocolFromListing(t *testing.T) {
	shell := LiveShell{LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: "http://gw:8890", GroupByProviders: true}}
	providers := SynthesizeProviders(shell, []LiveRow{
		{ID: "m", OwnedBy: "delta", Protocol: "openai-responses"},
	})
	if providers[0].Protocol != "openai-responses" {
		t.Fatalf("protocol = %q, want the listing's openai-responses", providers[0].Protocol)
	}
	if providers[0].BaseURL != "http://gw:8890/v1" {
		t.Fatalf("baseURL = %q", providers[0].BaseURL)
	}

	forced := shell
	forced.ProviderOverrides = map[string]override{"delta": {API: "openai-chat"}}
	providers = SynthesizeProviders(forced, []LiveRow{{ID: "m", OwnedBy: "delta", Protocol: "openai-responses"}})
	if providers[0].Protocol != "openai-chat" {
		t.Fatalf("protocol = %q, want the override's openai-chat", providers[0].Protocol)
	}
}

// TestLiveMixedProtocolGroupIsOneRoute pins the rule that replaced the
// all-or-nothing one: one owned_by is one route whatever wires its models speak.
//
// The old rule dropped the whole group, which is how a gateway serving 45 models
// under `compass-api` offered none of them and the picker fell back to a stale
// snapshot of 8. Splitting the group into `-anthropic-messages` and
// `-openai-responses` would have been the other way to keep a route single-wire,
// and it is the wrong one: it invents a second provider for one upstream and
// invalidates every selection already recorded against the first.
func TestLiveMixedProtocolGroupIsOneRoute(t *testing.T) {
	shell := LiveShell{LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: "http://gw:8890", GroupByProviders: true}}
	providers := SynthesizeProviders(shell, []LiveRow{
		{ID: "a", OwnedBy: "mixed", Protocol: "anthropic-messages"},
		{ID: "b", OwnedBy: "mixed", Protocol: "openai-responses"},
		{ID: "c", OwnedBy: "mixed", Protocol: "anthropic-messages"},
		{ID: "d", OwnedBy: "clean", Protocol: "openai-chat"},
	})
	if len(providers) != 2 {
		t.Fatalf("providers = %d, want one per owned_by", len(providers))
	}
	byRoute := map[string]Provider{}
	for _, provider := range providers {
		byRoute[provider.ID] = provider
	}
	mixed, ok := byRoute["llm-proxy-mixed"]
	if !ok {
		t.Fatalf("routes = %+v, want a plain shell-prefixed owner id", providers)
	}
	if len(mixed.Models) != 3 {
		t.Fatalf("models = %d, want all three kept: %+v", len(mixed.Models), mixed.Models)
	}
	// The route default is the majority wire; each model keeps its own.
	if mixed.Protocol != "anthropic-messages" {
		t.Fatalf("route protocol = %q, want the majority anthropic-messages", mixed.Protocol)
	}
	byID := map[string]string{}
	for _, model := range mixed.Models {
		byID[model.ID] = model.Protocol
	}
	if byID["a"] != "anthropic-messages" || byID["c"] != "anthropic-messages" {
		t.Fatalf("anthropic models = %+v", byID)
	}
	if byID["b"] != "openai-responses" {
		t.Fatalf("the disagreeing model's protocol = %q, want openai-responses", byID["b"])
	}
	// Every protocol posts under /v1 here, so one route can serve both.
	if mixed.BaseURL != "http://gw:8890/v1" {
		t.Fatalf("baseURL = %q", mixed.BaseURL)
	}
}

// TestLiveUngroupedMixedProtocolIsOneRoute pins the same rule on the path that
// used to answer nil: an ungrouped shell whose rows disagree served *nothing*,
// which is a whole gateway disappearing rather than one provider of it.
func TestLiveUngroupedMixedProtocolIsOneRoute(t *testing.T) {
	shell := LiveShell{LiveSpec: LiveSpec{ID: "gw", BaseURL: "http://gw:8890"}}
	providers := SynthesizeProviders(shell, []LiveRow{
		{ID: "a", Protocol: "anthropic-messages"},
		{ID: "b", Protocol: "openai-responses"},
	})
	if len(providers) != 1 {
		t.Fatalf("providers = %d, want the single shell route", len(providers))
	}
	if providers[0].ID != "gw" || len(providers[0].Models) != 2 {
		t.Fatalf("route = %+v, want both models under gw", providers[0])
	}
}

// TestLiveUnsupportedProtocolRowIsReported pins the row-level replacement for the
// silent drop. A wire this build cannot speak is still not served — but it is now
// named in the failures list and in the log, instead of leaving a shorter catalog
// that looks exactly like a gateway that serves less.
func TestLiveUnsupportedProtocolRowIsReported(t *testing.T) {
	shell := LiveShell{LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: "http://gw:8890", GroupByProviders: true}}
	providers, failures := SynthesizeShell(shell, []LiveRow{
		{ID: "kept", OwnedBy: "vendor", Protocol: "openai-responses"},
		{ID: "gemini", OwnedBy: "vendor", Protocol: "google-generative-ai"},
		{ID: "ownerless"},
	})
	if len(providers) != 1 || len(providers[0].Models) != 1 || providers[0].Models[0].ID != "kept" {
		t.Fatalf("providers = %+v, want only the servable row", providers)
	}
	byID := map[string]string{}
	for _, failure := range failures {
		byID[failure.ID] = failure.Message
	}
	if !strings.Contains(byID["gemini"], "Google Generative AI") {
		t.Fatalf("the unsupported wire was not named: %+v", failures)
	}
	if _, ok := byID["ownerless"]; !ok {
		t.Fatalf("the ownerless row was not reported: %+v", failures)
	}
}

// TestLiveOverrideKeyFallback pins the three spellings a hand-written file may
// use, most specific first. The first is what the generator writes and what the
// existing file contains, so a lookup that only knew DSH's bare id would lose the
// measurement a person already recorded.
func TestLiveOverrideKeyFallback(t *testing.T) {
	overrides := map[string]override{
		"llm-proxy-gamma/m": {ContextWindow: 30000},
		"delta/m":           {ContextWindow: 200000},
		"m2":                {ContextWindow: 111},
	}
	if got, ok := lookupModelOverride(overrides, "llm-proxy-gamma", "gamma", "m"); !ok || got.ContextWindow != 30000 {
		t.Fatalf("generator key = %+v, want 30000", got)
	}
	if got, ok := lookupModelOverride(overrides, "llm-proxy-delta", "delta", "m"); !ok || got.ContextWindow != 200000 {
		t.Fatalf("documented key = %+v, want 200000", got)
	}
	if got, ok := lookupModelOverride(overrides, "llm-proxy-x", "x", "m2"); !ok || got.ContextWindow != 111 {
		t.Fatalf("bare id = %+v, want 111", got)
	}
	if _, ok := lookupModelOverride(overrides, "llm-proxy-x", "x", "absent"); ok {
		t.Fatal("an absent override reported a hit")
	}
}

// TestLiveOverrideWinsOverListing is the whole point of reading the file at
// runtime: a successful probe replaces the provider, so the window someone
// measured has to be re-applied on top of the listing rather than living only in
// the generated snapshot.
func TestLiveOverrideWinsOverListing(t *testing.T) {
	shell := LiveShell{
		LiveSpec:             LiveSpec{ID: "llm-proxy", BaseURL: "http://gw:8890", GroupByProviders: true},
		ModelOverrides:       map[string]override{"llm-proxy-opencode/deepseek-v4.1-flash": {ContextWindow: 30000}},
		DefaultContextWindow: DefaultLiveContextWindow,
	}
	providers := SynthesizeProviders(shell, []LiveRow{
		{ID: "deepseek-v4.1-flash", OwnedBy: "opencode", Protocol: "openai-chat", ContextWindow: 1000000},
	})
	model := providers[0].Models[0]
	if model.ContextWindow != 30000 {
		t.Fatalf("window = %d, want the override's 30000", model.ContextWindow)
	}
}

// TestLiveUndeclaredFallsBackToShellDefault pins the per-model default: a row that
// advertises nothing is sized by the shell, not by a sibling model or by whatever
// the catalog makes default.
func TestLiveUndeclaredFallsBackToShellDefault(t *testing.T) {
	shell := LiveShell{
		LiveSpec:             LiveSpec{ID: "llm-proxy", BaseURL: "http://gw:8890", GroupByProviders: true},
		DefaultContextWindow: DefaultLiveContextWindow,
		DefaultMaxTokens:     DefaultLiveMaxTokens,
	}
	providers := SynthesizeProviders(shell, []LiveRow{{ID: "m", OwnedBy: "eps"}})
	catalog := &Catalog{Providers: providers, Default: Selection{Provider: providers[0].ID, Model: "m"}}
	route, err := catalog.Resolve(Selection{Provider: providers[0].ID, Model: "m"})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if route.ContextWindow != DefaultLiveContextWindow || !route.ContextWindowInherited {
		t.Fatalf("window = %d inherited=%v, want %d inherited", route.ContextWindow, route.ContextWindowInherited, DefaultLiveContextWindow)
	}
}

// TestLiveAgentRunnerFilter pins the query DSH sends so a gateway that serves one
// upstream per client variant returns this client's rows.
func TestLiveAgentRunnerFilter(t *testing.T) {
	var got string
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		got = request.URL.Query().Get("agent-runner")
		_, _ = writer.Write([]byte(`{"data":[]}`))
	}))
	t.Cleanup(server.Close)

	shell := LiveShell{LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: server.URL, GroupByProviders: true, AgentRunner: "dsh"}}
	if _, err := FetchLiveRows(context.Background(), shell, server.Client()); err != nil {
		t.Fatalf("FetchLiveRows: %v", err)
	}
	if got != "dsh" {
		t.Fatalf("agent-runner = %q, want dsh", got)
	}

	shell.AgentRunner = ""
	if _, err := FetchLiveRows(context.Background(), shell, server.Client()); err != nil {
		t.Fatalf("FetchLiveRows: %v", err)
	}
	if got != "" {
		t.Fatalf("agent-runner = %q, want none", got)
	}
}

// TestLiveRefreshKeepsLastKnownGood pins the failure rule: a probe that cannot
// answer leaves the previous overlay in place. Dropping it would take a working
// route away because of one bad minute.
func TestLiveRefreshKeepsLastKnownGood(t *testing.T) {
	var fail bool
	var mu sync.Mutex
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		mu.Lock()
		down := fail
		mu.Unlock()
		if down {
			http.Error(writer, "boom", http.StatusBadGateway)
			return
		}
		_, _ = writer.Write([]byte(`{"data":[{"id":"m","owned_by":"zeta","protocol":"openai-chat"}]}`))
	}))
	t.Cleanup(server.Close)

	shell := LiveShell{LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: server.URL, GroupByProviders: true}, MaxAgeMs: -1}
	controller := NewLiveController([]LiveShell{shell}, nil, nil)
	controller.client = server.Client()
	if err := controller.Refresh(context.Background()); err != nil {
		t.Fatalf("Refresh: %v", err)
	}
	if len(controller.Routes()) != 1 {
		t.Fatalf("routes = %d, want 1", len(controller.Routes()))
	}

	mu.Lock()
	fail = true
	mu.Unlock()
	_ = controller.Refresh(context.Background())
	if got := controller.Routes(); len(got) != 1 || got[0].ID != "llm-proxy-zeta" {
		t.Fatalf("routes after a failed probe = %+v, want the previous overlay", got)
	}
}

// TestLiveEmptyListingClearsShell pins the other half: a gateway that answers with
// no rows is not a failure, it is an empty catalog, and the shell's overlay must
// clear. Stale routes from a previous answer would outlive the models they name.
func TestLiveEmptyListingClearsShell(t *testing.T) {
	var empty bool
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if empty {
			_, _ = writer.Write([]byte(`{"data":[]}`))
			return
		}
		_, _ = writer.Write([]byte(`{"data":[{"id":"m","owned_by":"eta","protocol":"openai-chat"}]}`))
	}))
	t.Cleanup(server.Close)

	shell := LiveShell{LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: server.URL, GroupByProviders: true}, MaxAgeMs: -1}
	controller := NewLiveController([]LiveShell{shell}, nil, nil)
	controller.client = server.Client()
	_ = controller.Refresh(context.Background())
	if len(controller.Routes()) != 1 {
		t.Fatalf("routes = %d, want 1", len(controller.Routes()))
	}
	empty = true
	_ = controller.Refresh(context.Background())
	if got := controller.Routes(); len(got) != 0 {
		t.Fatalf("routes after an empty listing = %+v, want none", got)
	}
}

// TestLiveCredentialPlaceholder pins the launcher case: a derived keyEnv that
// resolves to nothing sends the placeholder instead of an empty header, so the
// HTTP client cannot fall through to an unrelated ambient key.
func TestLiveCredentialPlaceholder(t *testing.T) {
	shell := LiveShell{LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: "http://gw", GroupByProviders: true, APIKeyEnv: "DSH_TEST_ABSENT_KEY"}}
	if got := liveCredential(shell); got != livePlaceholderCredential {
		t.Fatalf("credential = %q, want the placeholder", got)
	}
	shell.APIKey = "from-file"
	if got := liveCredential(shell); got != "from-file" {
		t.Fatalf("credential = %q, want the file's key", got)
	}
}

// TestLiveReadyWaitsForFirstProbe pins the await point: the controller's Start
// returns immediately and Ready settles once, so a caller can choose where to
// wait instead of blocking the boot.
func TestLiveReadyWaitsForFirstProbe(t *testing.T) {
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		<-release
		_, _ = writer.Write([]byte(`{"data":[{"id":"m","owned_by":"theta","protocol":"openai-chat"}]}`))
	}))
	t.Cleanup(server.Close)
	t.Cleanup(func() { close(release) })

	shell := LiveShell{LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: server.URL, GroupByProviders: true}, MaxAgeMs: -1}
	controller := NewLiveController([]LiveShell{shell}, nil, nil)
	controller.client = server.Client()
	controller.Start()

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if err := controller.Ready(ctx); err == nil {
		t.Fatal("Ready reported completion before the first probe answered")
	}
}

// TestParseLiveSpecs pins the flag grammar and its defaults, including the one
// that must not be forgotten: grouping defaults to true, so the ids match the
// ones historical sessions recorded.
func TestParseLiveSpecs(t *testing.T) {
	specs, err := ParseLiveSpecs([]string{"llm-proxy=http://127.0.0.1:8890,agent-runner=dsh"})
	if err != nil {
		t.Fatalf("ParseLiveSpecs: %v", err)
	}
	if len(specs) != 1 || specs[0].BaseURL != "http://127.0.0.1:8890" {
		t.Fatalf("specs = %+v", specs)
	}
	if !specs[0].GroupByProviders {
		t.Fatal("groupByProviders defaulted to false; route ids would lose their shell prefix")
	}
	if specs[0].AgentRunner != "dsh" {
		t.Fatalf("agentRunner = %q", specs[0].AgentRunner)
	}

	explicit, err := ParseLiveSpecs([]string{"gw=https://gw.example/v1,groupByProviders=false,keyEnv=GW_KEY"})
	if err != nil {
		t.Fatalf("ParseLiveSpecs: %v", err)
	}
	if explicit[0].GroupByProviders || explicit[0].APIKeyEnv != "GW_KEY" || explicit[0].BaseURL != "https://gw.example/v1" {
		t.Fatalf("spec = %+v", explicit[0])
	}

	for _, bad := range []string{"", "no-url", "=http://x", "gw=ftp://x", "gw=http://x?y=1", "gw=http://x,agent-runner=has space"} {
		if _, err := ParseLiveSpecs([]string{bad}); err == nil {
			t.Fatalf("ParseLiveSpecs(%q) accepted a malformed spec", bad)
		}
	}
	if _, err := ParseLiveSpecs([]string{"gw=http://a", "gw=http://b"}); err == nil || !strings.Contains(err.Error(), "duplicate") {
		t.Fatalf("duplicate ids: err = %v", err)
	}
}

// TestRequestBaseURLKeepsV1ForEveryProtocol pins the prefix every request is
// built on.
//
// It exists because the bug it guards was invisible to every test that already
// existed: those asserted a route's baseURL, and a wrong baseURL still looks like
// a valid string. What was never asserted is the URL a request actually reaches,
// which is the only thing the gateway answers.
//
// The specific failure: anthropic routes got the bare origin, and llm/stream.go
// appends `/messages`, so the request went to `http://gateway/messages` — a path
// the gateway does not route — while every other protocol reached `/v1/...` and
// worked.
func TestRequestBaseURLKeepsV1ForEveryProtocol(t *testing.T) {
	origin := ListingOrigin("http://127.0.0.1:8890/v1")
	for _, protocol := range []string{
		llm.ProtocolAnthropicMessages, llm.ProtocolOpenAIResponses, llm.ProtocolOpenAIChat,
	} {
		base := RequestBaseURLForProtocol(origin, protocol)
		if base != "http://127.0.0.1:8890/v1" {
			t.Fatalf("%s baseURL = %q, want the /v1 prefix", protocol, base)
		}
	}
}

// TestLiveAnthropicRouteRequestsTheV1Path is the end-to-end form of the rule
// above: the URL the encoder builds from a synthesized route's baseURL has to be
// one the gateway routes.
//
// The path each protocol appends is mirrored from llm/stream.go:68-72 rather than
// imported, so this stays a statement about the contract instead of a copy of the
// implementation. `llm` owns that table and its own test asserts it.
func TestLiveAnthropicRouteRequestsTheV1Path(t *testing.T) {
	shell := LiveShell{LiveSpec: LiveSpec{
		ID: "llm-proxy", BaseURL: "http://127.0.0.1:8890/v1", GroupByProviders: true,
	}}
	paths := map[string]string{
		llm.ProtocolAnthropicMessages: "/messages",
		llm.ProtocolOpenAIResponses:   "/responses",
		llm.ProtocolOpenAIChat:        "/chat/completions",
	}
	for protocol, path := range paths {
		rows := []LiveRow{{ID: "m", OwnedBy: "owner", Protocol: protocol}}
		providers := SynthesizeProviders(shell, rows)
		if len(providers) != 1 {
			t.Fatalf("%s: synthesized %d providers", protocol, len(providers))
		}
		got := providers[0].BaseURL + path
		want := "http://127.0.0.1:8890/v1" + path
		if got != want {
			t.Fatalf("%s requests %q, want %q", protocol, got, want)
		}
	}
}

// TestGeneratorAndLiveAgree pins the two producers of one patch to the same
// answer: `models sync` writes provider ids and per-model wires, and the runtime
// probe synthesizes them from the same listing. If they ever disagree, a
// deployment serves one catalog before the first probe and a different one after,
// and nothing says which is right.
func TestGeneratorAndLiveAgree(t *testing.T) {
	listing := []map[string]any{
		{"id": "claude-opus-5", "owned_by": "compass-api", "protocol": "anthropic-messages"},
		{"id": "claude-haiku-5-5", "owned_by": "compass-api", "protocol": "anthropic-messages"},
		{"id": "dola-seed-evolving", "owned_by": "compass-api", "protocol": "openai-responses"},
		{"id": "qwen3-8-27b-ais", "owned_by": "compass-api", "protocol": "openai-responses"},
		{"id": "gpt-6-astra", "owned_by": "codex", "protocol": "openai-responses"},
	}
	rows := mustParseLiveListing(t, listing)
	shell := LiveShell{LiveSpec: LiveSpec{ID: "llm-proxy", BaseURL: "http://gw:8890", GroupByProviders: true}}
	providers := SynthesizeProviders(shell, rows)

	remote := make([]remoteModel, 0, len(listing))
	for _, row := range listing {
		remote = append(remote, remoteModel{
			ID:            row["id"].(string),
			OwnedBy:       row["owned_by"].(string),
			Protocol:      row["protocol"].(string),
			ContextWindow: 1000, // A window is required or the generator sizes it from the catalog default.
		})
	}
	out, err := Generate(remote, GenerateOptions{SourceURL: "http://gw:8890"})
	if err != nil {
		t.Fatalf("generate: %v", err)
	}

	generated := map[string]map[string]string{}
	for _, routeID := range []string{"llm-proxy-compass-api", "llm-proxy-codex"} {
		generated[routeID] = modelAPIsOf(t, out, routeID)
	}
	live := map[string]map[string]string{}
	for _, provider := range providers {
		perModel := map[string]string{}
		for _, model := range provider.Models {
			perModel[model.ID] = effectiveProtocol(&provider, &model)
		}
		live[provider.ID] = perModel
	}
	if len(generated) != len(live) {
		t.Fatalf("generator wrote %d routes, runtime synthesized %d", len(generated), len(live))
	}
	for routeID, models := range generated {
		liveModels, ok := live[routeID]
		if !ok {
			t.Fatalf("route %q is generated but not synthesized (live: %+v)", routeID, live)
		}
		if len(models) != len(liveModels) {
			t.Fatalf("%s: %d generated models, %d live", routeID, len(models), len(liveModels))
		}
		for id, api := range models {
			if liveModels[id] != api {
				t.Fatalf("%s/%s: generated api = %q, live = %q", routeID, id, api, liveModels[id])
			}
		}
	}
}

// mustParseLiveListing folds a test listing body through the same parser a probe
// uses, so the fixture cannot drift from the wire format.
func mustParseLiveListing(t *testing.T, data []map[string]any) []LiveRow {
	t.Helper()
	body, err := json.Marshal(map[string]any{"data": data})
	if err != nil {
		t.Fatalf("marshal listing: %v", err)
	}
	rows, err := ParseLiveListing(body)
	if err != nil {
		t.Fatalf("ParseLiveListing: %v", err)
	}
	return rows
}
