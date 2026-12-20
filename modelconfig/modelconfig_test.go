package modelconfig

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const patchFixture = `
- id: llm-pi-ai
  config:
    providers:
      llm-proxy-grok:
        displayName: Grok (llm-proxy)
        api: openai-responses
        baseURL: http://127.0.0.1:8890/v1
        reasoning: high
        models:
          - id: grok-4.7
            name: Grok 4.7
            contextWindow: 500000
            reasoningEfforts:
              low: Low
              medium: Medium
              high: High
              xhigh: Xhigh
      llm-proxy-commandcode:
        api: anthropic-messages
        baseURL: http://127.0.0.1:8890
        reasoning: xhigh
        models:
          - id: deepseek/deepseek-v4.1-flash-from-dsh
            name: DeepSeek V4.1 Flash
            reasoningEfforts:
              high: High
              max: Max
              xhigh: Xhigh
      broken:
        api: carrier-pigeon
        models:
          - id: bird
- id: agent-default-model
  config:
    provider: llm-proxy-grok
    model: grok-4.7
    reasoningEffort: high
`

func writePatch(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "cordis.patch.yml")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatalf("write patch: %v", err)
	}
	return path
}

func TestLoadPatchBuildsCatalog(t *testing.T) {
	catalog, err := LoadPatch(writePatch(t, patchFixture))
	if err != nil {
		t.Fatalf("load patch: %v", err)
	}
	if catalog == nil {
		t.Fatal("catalog is nil")
	}
	if got, want := catalog.Default, (Selection{Provider: "llm-proxy-grok", Model: "grok-4.7", ReasoningEffort: "high"}); got != want {
		t.Fatalf("default = %#v, want %#v", got, want)
	}
	if catalog.RouteCount() != 2 {
		t.Fatalf("route count = %d, want 2", catalog.RouteCount())
	}
	if len(catalog.Failures) != 1 || catalog.Failures[0].ID != "broken" {
		t.Fatalf("failures = %#v, want the broken provider", catalog.Failures)
	}
	grok := catalog.Providers[0]
	if grok.Protocol != "openai-responses" || grok.BaseURL != "http://127.0.0.1:8890/v1" {
		t.Fatalf("grok provider = %#v", grok)
	}
	if got := modelIDs(grok.Models[0].Efforts); len(got) != 4 || got[0] != "low" || got[3] != "xhigh" {
		t.Fatalf("grok efforts = %v, want low/medium/high/xhigh", got)
	}
	if grok.Models[0].DefaultEffort != "high" {
		t.Fatalf("grok default effort = %q, want high", grok.Models[0].DefaultEffort)
	}
	commandcode := catalog.Providers[1]
	if commandcode.Protocol != "anthropic-messages" || commandcode.Models[0].DefaultEffort != "xhigh" {
		t.Fatalf("commandcode provider = %#v", commandcode)
	}
}

func TestResolveFillsDefaultEffortAndRejectsUnknown(t *testing.T) {
	catalog, err := LoadPatch(writePatch(t, patchFixture))
	if err != nil {
		t.Fatalf("load patch: %v", err)
	}
	route, err := catalog.Resolve(Selection{Provider: "llm-proxy-grok", Model: "grok-4.7"})
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if route.ReasoningEffort != "high" || route.Protocol != "openai-responses" {
		t.Fatalf("route = %#v", route)
	}
	if _, err := catalog.Resolve(Selection{Provider: "other", Model: "grok-4.7"}); err == nil {
		t.Fatal("unknown provider resolved")
	}
	if _, err := catalog.Resolve(Selection{Provider: "llm-proxy-grok", Model: "grok-4.7", ReasoningEffort: "max"}); err == nil {
		t.Fatal("unknown effort resolved")
	}
}

func TestSingleAcceptsUndelcaredEffort(t *testing.T) {
	catalog := Single("fake-provider", "fake-model", "")
	route, err := catalog.Resolve(Selection{Provider: "fake-provider", Model: "fake-model", ReasoningEffort: "high"})
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if route.ReasoningEffort != "high" {
		t.Fatalf("effort = %q, want high", route.ReasoningEffort)
	}
}

func TestMissingPatchFallsBack(t *testing.T) {
	catalog, err := LoadPatch(filepath.Join(t.TempDir(), "missing.yml"))
	if err != nil {
		t.Fatalf("load missing patch: %v", err)
	}
	if catalog != nil {
		t.Fatalf("catalog = %#v, want nil", catalog)
	}
}

func modelIDs(efforts []Effort) []string {
	ids := make([]string, 0, len(efforts))
	for _, effort := range efforts {
		ids = append(ids, effort.ID)
	}
	return ids
}

// TestDeclaredImageBudgetIsValidated: a patch that declares a quantum above its
// ceiling is rejected when the route resolves, the way DSH rejects such a budget at
// load, instead of being silently repaired into different numbers.
func TestDeclaredImageBudgetIsValidated(t *testing.T) {
	catalog, err := parsePatch(t, []byte(`- id: p
  config:
    providers:
      - id: p
        api: openai-chat
        baseURL: http://x
        models:
          - id: m
            contextWindow: 1000
            images:
              maxImages: 10
              maxBytes: 20971520
              countQuantum: 2
              byteQuantum: 67108864
`))
	if err != nil {
		t.Fatalf("patch: %v", err)
	}
	if _, err := catalog.Resolve(Selection{Provider: "p", Model: "m"}); err == nil {
		t.Fatal("a quantum above the ceiling resolved without complaint")
	}
}

// TestCompatAndRetryPolicyAreReadFromTheCatalog keeps the two optional model
// fields DSH reads: a provider quirk and a per-route retry override.
func TestCompatAndRetryPolicyAreReadFromTheCatalog(t *testing.T) {
	content := `- id: llm-pi-ai
  config:
    providers:
      llm-deepseek:
        displayName: deepseek
        api: openai-chat
        baseURL: http://127.0.0.1:1/
        models:
        - id: deepseek-v4.1-flash
          name: flash
          contextWindow: 1000000
          maxTokens: 128000
          compat:
            supportsFinishReason: true
          retryPolicy:
            mode: normal
            maxRetries: 3
            retryableCodes: [SERVER, TIMEOUT]
`
	catalog, err := LoadPatch(writePatch(t, content))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if len(catalog.Providers) == 0 || len(catalog.Providers[0].Models) == 0 {
		t.Fatalf("catalog = %+v, failures = %+v", catalog.Providers, catalog.Failures)
	}
	route := catalog.Providers[0].Models[0]
	if !route.Compat.SupportsFinishReason {
		t.Fatal("compat.supportsFinishReason was dropped")
	}
	if route.RetryPolicy == nil || route.RetryPolicy.MaxRetries != 3 ||
		len(route.RetryPolicy.RetryableCodes) != 2 {
		t.Fatalf("retryPolicy = %+v", route.RetryPolicy)
	}
}

// TestLoadPatchReadsTheClockRow: the time-context configuration is read from the
// same two places DSH reads it, and an interval of zero survives as zero.
func TestLoadPatchReadsTheClockRow(t *testing.T) {
	base := `- id: llm-pi-ai
  config:
    providers:
      proxy:
        api: openai-chat
        baseURL: http://127.0.0.1:8890/v1
        models:
          - id: m
`
	topLevel := base + `- id: time-context
  config:
    refreshIntervalMs: 0
    timeZone: Europe/Berlin
`
	catalog, err := LoadPatch(writePatch(t, topLevel))
	if err != nil {
		t.Fatalf("load patch: %v", err)
	}
	if catalog.TimeContext == nil || catalog.TimeContext.RefreshIntervalMs == nil || *catalog.TimeContext.RefreshIntervalMs != 0 {
		t.Fatalf("time context = %#v, want an explicit zero interval", catalog.TimeContext)
	}
	if catalog.TimeContext.TimeZone != "Europe/Berlin" {
		t.Fatalf("time zone = %q", catalog.TimeContext.TimeZone)
	}

	// A shipped preset nests the row in its plugin list; a profile that edits the
	// preset configures the same plugin there.
	nested := base + `- id: preset-standard
  config:
    id: standard
    plugins:
      - id: time-context
        name: '@deepseek-ai/dsh-time-context'
        config:
          refreshIntervalMs: 600000
`
	catalog, err = LoadPatch(writePatch(t, nested))
	if err != nil {
		t.Fatalf("load nested patch: %v", err)
	}
	if catalog.TimeContext == nil || catalog.TimeContext.RefreshIntervalMs == nil || *catalog.TimeContext.RefreshIntervalMs != 600000 {
		t.Fatalf("nested time context = %#v", catalog.TimeContext)
	}
}

// TestPatchLoadsOneProviderWithTwoWires pins the shape that replaced "one route,
// one protocol": a gateway serving an Anthropic-shaped route beside an OpenAI
// Responses route is one provider, and each model says which wire it answers.
//
// The provider-level `api:` stays as the default, so a file that predates
// per-model wires keeps loading unchanged — the third model below declares none
// and inherits it.
func TestPatchLoadsOneProviderWithTwoWires(t *testing.T) {
	catalog, err := LoadPatch(writePatch(t, `
- id: llm-pi-ai
  config:
    providers:
      llm-proxy-compass-api:
        displayName: compass-api
        api: anthropic-messages
        baseURL: http://127.0.0.1:8890/v1
        reasoning: high
        models:
          - id: claude-opus-5
            api: anthropic-messages
            name: Claude Opus 5
          - id: dola-seed-evolving
            api: openai-responses
            name: Seed Evolving
          - id: inherits
            name: Inherits The Route Default
- id: agent-default-model
  config:
    provider: llm-proxy-compass-api
    model: claude-opus-5
`))
	if err != nil {
		t.Fatalf("load patch: %v", err)
	}
	if len(catalog.Failures) != 0 {
		t.Fatalf("failures = %#v, want none", catalog.Failures)
	}
	if len(catalog.Providers) != 1 {
		t.Fatalf("providers = %d, want the one route", len(catalog.Providers))
	}
	provider := catalog.Providers[0]
	if provider.Protocol != "anthropic-messages" {
		t.Fatalf("route protocol = %q, want the default anthropic-messages", provider.Protocol)
	}
	perModel := map[string]string{}
	for _, model := range provider.Models {
		perModel[model.ID] = model.Protocol
	}
	if perModel["claude-opus-5"] != "anthropic-messages" {
		t.Fatalf("claude-opus-5 = %q", perModel["claude-opus-5"])
	}
	if perModel["dola-seed-evolving"] != "openai-responses" {
		t.Fatalf("dola-seed-evolving = %q, want its own openai-responses", perModel["dola-seed-evolving"])
	}
	if perModel["inherits"] != "anthropic-messages" {
		t.Fatalf("inherits = %q, want the route default", perModel["inherits"])
	}
	// Resolution reports the model's wire, which is what the client is built from.
	route, err := catalog.Resolve(Selection{Provider: "llm-proxy-compass-api", Model: "dola-seed-evolving"})
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if route.Protocol != "openai-responses" {
		t.Fatalf("resolved protocol = %q, want openai-responses", route.Protocol)
	}
	route, err = catalog.Resolve(Selection{Provider: "llm-proxy-compass-api", Model: "inherits"})
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if route.Protocol != "anthropic-messages" {
		t.Fatalf("inherited protocol = %q, want anthropic-messages", route.Protocol)
	}
}

// TestPatchRefusesAModelWithNoWire pins the one mistake left: a model that names
// no protocol under a provider that names none either. It is reported per model
// so the siblings that did declare one stay servable, instead of the whole route
// disappearing on a technicality.
func TestPatchRefusesAModelWithNoWire(t *testing.T) {
	catalog, err := LoadPatch(writePatch(t, `
- id: llm-pi-ai
  config:
    providers:
      gw:
        displayName: gw
        baseURL: http://127.0.0.1:8890/v1
        models:
          - id: declared
            api: openai-responses
          - id: silent
- id: agent-default-model
  config:
    provider: gw
    model: declared
`))
	if err != nil {
		t.Fatalf("load patch: %v", err)
	}
	if len(catalog.Providers) != 1 || len(catalog.Providers[0].Models) != 1 {
		t.Fatalf("providers = %#v, want the declared model served", catalog.Providers)
	}
	if catalog.Providers[0].Models[0].ID != "declared" {
		t.Fatalf("served model = %q", catalog.Providers[0].Models[0].ID)
	}
	found := false
	for _, failure := range catalog.Failures {
		if failure.ID == "gw/silent" {
			found = true
			if !strings.Contains(failure.Message, "wire protocol") {
				t.Fatalf("failure message = %q", failure.Message)
			}
		}
	}
	if !found {
		t.Fatalf("the silent model was not reported: %#v", catalog.Failures)
	}
}

// TestPatchLoadsPerModelAPIOverUnsupported is the pair of the test above: a wire
// this build cannot speak is still refused per model, and the message names it.
func TestPatchLoadsPerModelAPIOverUnsupported(t *testing.T) {
	catalog, err := LoadPatch(writePatch(t, `
- id: llm-pi-ai
  config:
    providers:
      gw:
        api: openai-responses
        baseURL: http://127.0.0.1:8890/v1
        models:
          - id: gemini
            api: google-generative-ai
          - id: kept
- id: agent-default-model
  config:
    provider: gw
    model: kept
`))
	if err != nil {
		t.Fatalf("load patch: %v", err)
	}
	if len(catalog.Providers[0].Models) != 1 || catalog.Providers[0].Models[0].ID != "kept" {
		t.Fatalf("models = %#v, want only kept", catalog.Providers[0].Models)
	}
	if len(catalog.Failures) != 1 || catalog.Failures[0].ID != "gw/gemini" {
		t.Fatalf("failures = %#v", catalog.Failures)
	}
}
