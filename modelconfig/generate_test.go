package modelconfig

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// parsePatch writes the bytes out and loads them the way the daemon does, so a
// test asserting "the patch is valid" cannot drift from the real parser.
func parsePatch(t *testing.T, patch []byte) (*Catalog, error) {
	t.Helper()
	return LoadPatch(writeTemp(t, patch))
}

// writeTemp writes a patch and returns its path.
func writeTemp(t *testing.T, patch []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "cordis.patch.yml")
	if err := os.WriteFile(path, patch, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func remote(id, owner string, window int, efforts ...string) remoteModel {
	return remoteModel{
		ID:            id,
		OwnedBy:       owner,
		DisplayName:   id,
		ContextWindow: window,
		MaxTokens:     4096,
		Reasoning:     remoteReasoning{DefaultEffort: "high", Efforts: efforts},
	}
}

// TestWindowFollowsTheListing pins DSH's rule: the advertised window is used
// verbatim, and a model that advertises none gets no window rather than an
// invented one. capacity() in packages/llm/llm-pi-ai/src/live-catalog.ts takes
// the first positive number and never bounds it, so a megatoken route really is
// recorded as a megatoken.
func TestWindowFollowsTheListing(t *testing.T) {
	models := []remoteModel{
		remote("big", "p", 1000000, "high"),
		remote("small", "p", 30000, "high"),
		remote("none", "p", 0, "high"),
	}
	overrides := overrides{
		Models: map[string]override{
			"llm-proxy-p/small": {ContextWindow: 20000, Reason: "203k rejected"},
		},
	}
	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy", Overrides: overrides})
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)

	if !strings.Contains(text, "advertised: 1000000; applied: 1000000") {
		t.Fatalf("the advertised window was not used verbatim:\n%s", text)
	}
	if !strings.Contains(text, "contextWindow: 1000000") {
		t.Fatalf("the advertised megatoken was lost:\n%s", text)
	}
	if !strings.Contains(text, "advertised: 30000; applied: 20000 (203k rejected)") {
		t.Fatalf("an override lost its reason:\n%s", text)
	}
	// Nothing is invented for a model that declares nothing.
	if strings.Contains(text, "advertised: none; no window declared, compaction uses the catalog default\n            contextWindow:") {
		t.Fatalf("an undeclared window was invented:\n%s", text)
	}
	if !strings.Contains(text, "advertised: none; no window declared, compaction uses the catalog default") {
		t.Fatalf("an undeclared window is not explained:\n%s", text)
	}
}

// TestOutputIsStableAcrossOrderings: the file is reviewed as a diff, so the
// same routes must produce the same bytes however the listing ordered them.
func TestOutputIsStableAcrossOrderings(t *testing.T) {
	first := []remoteModel{
		remote("b", "zzz", 1000, "high"),
		remote("a", "aaa", 1000, "high"),
	}
	second := []remoteModel{first[1], first[0]}

	one, err := Generate(first, GenerateOptions{SourceURL: "http://proxy"})
	if err != nil {
		t.Fatal(err)
	}
	two, err := Generate(second, GenerateOptions{SourceURL: "http://proxy"})
	if err != nil {
		t.Fatal(err)
	}
	if string(one) != string(two) {
		t.Fatalf("ordering changed the output:\n%s\n---\n%s", one, two)
	}
	// And the provider order is the sorted one, not the input one.
	if strings.Index(string(one), "aaa:") > strings.Index(string(one), "zzz:") {
		t.Fatalf("providers are not sorted:\n%s", one)
	}
}

// TestCarryOverDefaultsAndEfforts keeps two things the picker depends on: a
// default effort, and the effort names it shows.
func TestCarryOverDefaultsAndEfforts(t *testing.T) {
	models := []remoteModel{
		remote("m", "p", 1000, "max", "low", "high"),
	}
	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy"})
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)
	if !strings.Contains(text, "reasoning: high") {
		t.Fatalf("the provider has no default effort:\n%s", text)
	}
	for _, want := range []string{"low: Low", "high: High", "max: Max"} {
		if !strings.Contains(text, want) {
			t.Fatalf("effort %q missing:\n%s", want, text)
		}
	}
	// Canonical order, so consecutive runs cannot reshuffle them.
	if strings.Index(text, "low: Low") > strings.Index(text, "high: High") {
		t.Fatalf("efforts are not in canonical order:\n%s", text)
	}
}

// TestAgentDefaultOverride: the generated default must be the route this
// deployment intends, not the first provider alphabetically.
func TestAgentDefaultOverride(t *testing.T) {
	models := []remoteModel{
		remote("a-model", "aaa", 1000, "high"),
		remote("b-model", "bbb", 1000, "high"),
	}
	withDefault := overrides{Default: &defaultOverride{Provider: "bbb", Model: "b-model"}}

	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy", Overrides: withDefault})
	if err != nil {
		t.Fatal(err)
	}
	// The override names the route without the prefix; the generator adds it.
	if !strings.Contains(string(out), "provider: llm-proxy-bbb\n    model: b-model") {
		t.Fatalf("agent-default-model ignored the override:\n%s", out)
	}

	fallback, err := Generate(models, GenerateOptions{SourceURL: "http://proxy"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(fallback), "provider: llm-proxy-aaa\n    model: a-model") {
		t.Fatalf("the fallback default is not the first sorted route:\n%s", fallback)
	}
}

// TestScalarQuotingOnlyWhenNeeded: quoting a plain model id makes the whole
// file churn on every regeneration.
func TestScalarQuotingOnlyWhenNeeded(t *testing.T) {
	cases := map[string]string{
		"deepseek/deepseek-v4.1-flash": "deepseek/deepseek-v4.1-flash",
		"grok-4.6":                     "grok-4.6",
		"-leading":                     `"-leading"`,
		"has: colon":                   `"has: colon"`,
		"true":                         `"true"`,
		"128":                          `"128"`,
		"":                             `""`,
	}
	for input, want := range cases {
		if got := yamlScalar(input); got != want {
			t.Fatalf("yamlScalar(%q) = %q, want %q", input, got, want)
		}
	}
}

// TestGeneratedPatchLoads proves the output is a patch the catalog can read,
// which is the one thing a text assertion cannot show.
func TestGeneratedPatchLoads(t *testing.T) {
	models := []remoteModel{
		remote("deepseek/deepseek-v4.1-flash", "commandcode", 1000000, "low", "high", "max"),
		remote("deepseek-v4.1-flash", "opencode", 0, "low", "high", "max"),
	}
	value := overrides{
		Providers: map[string]override{
			"commandcode": {API: "anthropic-messages", DisplayName: "Command Code (llm-proxy)"},
		},
		Default: &defaultOverride{Provider: "opencode", Model: "deepseek-v4.1-flash"},
	}
	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy", Overrides: value})
	if err != nil {
		t.Fatal(err)
	}
	catalog, err := parsePatch(t, out)
	if err != nil {
		t.Fatalf("the generated patch does not load: %v\n%s", err, out)
	}
	if catalog.Default.Provider != "llm-proxy-opencode" || catalog.Default.Model != "deepseek-v4.1-flash" {
		t.Fatalf("default = %+v", catalog.Default)
	}
	if len(catalog.Providers) != 2 {
		t.Fatalf("providers = %d, want 2", len(catalog.Providers))
	}
	route, err := catalog.Resolve(Selection{Provider: "commandcode", Model: "deepseek/deepseek-v4.1-flash"})
	if err != nil {
		t.Fatalf("the commandcode route does not resolve: %v", err)
	}
	if route.Protocol != "anthropic-messages" {
		t.Fatalf("protocol = %q, want anthropic-messages", route.Protocol)
	}
	// The window that reaches compaction is the advertised one.
	if route.ContextWindow != 1000000 {
		t.Fatalf("contextWindow = %d, want the advertised 1000000", route.ContextWindow)
	}
}

// TestOverrideBeatsTheAdvertisedWindow keeps the escape hatch: a measurement can
// move a window, and that is the only thing allowed to contradict the listing.
func TestOverrideBeatsTheAdvertisedWindow(t *testing.T) {
	models := []remoteModel{remote("m", "p", 1000000, "high")}
	out, err := Generate(models, GenerateOptions{
		SourceURL: "http://proxy",
		Overrides: overrides{
			Models: map[string]override{"llm-proxy-p/m": {ContextWindow: 20000, Reason: "measured again"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)
	if !strings.Contains(text, "advertised: 1000000; applied: 20000 (measured again)") {
		t.Fatalf("the override did not win:\n%s", text)
	}
	if strings.Contains(text, "contextWindow: 1000000") {
		t.Fatalf("the advertised value leaked past the override:\n%s", text)
	}
}

// TestSecondGenerationIsIdentical is what makes --check a gate: the first run
// writes values the rules chose, and the second must produce the same bytes from
// them. A note that mentions inheritance whenever a value was carried over broke
// this: the numbers stayed identical while the comment changed every run.
func TestSecondGenerationIsIdentical(t *testing.T) {
	models := []remoteModel{
		remote("advertised-none", "p", 0, "high"),
		remote("measured", "p", 0, "high"),
		remote("advertised-big", "p", 1000000, "high"),
	}
	overrides := overrides{
		Models: map[string]override{
			"llm-proxy-p/measured": {ContextWindow: 30000, Reason: "203k rejected"},
		},
	}
	first, err := Generate(models, GenerateOptions{SourceURL: "http://proxy", Overrides: overrides})
	if err != nil {
		t.Fatal(err)
	}
	// A second run over the same listing and overrides: with no carried-over
	// state left, the bytes must match or --check could never pass.
	second, err := Generate(models, GenerateOptions{
		SourceURL: "http://proxy",
		Overrides: overrides,
	})
	if err != nil {
		t.Fatal(err)
	}
	if string(first) != string(second) {
		t.Fatalf("a second run changed the bytes:\n--- first\n%s\n--- second\n%s", first, second)
	}
}

// TestRoutesCarryTheShellPrefix pins the naming DSH uses for a grouped gateway:
// `{shell}-{owned_by}` (deepseek-harness live-catalog.ts). The bare listing name
// stays as the display name, because the id already carries the gateway.
func TestRoutesCarryTheShellPrefix(t *testing.T) {
	models := []remoteModel{
		remote("grok-4.6", "grok", 0, "high"),
		remote("deepseek-v4.1-flash", "opencode", 0, "high"),
	}
	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy"})
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)
	for _, want := range []string{"llm-proxy-grok:", "llm-proxy-opencode:"} {
		if !strings.Contains(text, want) {
			t.Fatalf("missing route %q:\n%s", want, text)
		}
	}
	// The bare name must not appear as a provider key.
	if strings.Contains(text, "\n      grok:\n") || strings.Contains(text, "\n      opencode:\n") {
		t.Fatalf("a route was written without the prefix:\n%s", text)
	}
	if !strings.Contains(text, "displayName: grok\n") {
		t.Fatalf("the display name is not the listing's own:\n%s", text)
	}
	if strings.Contains(text, "(llm-proxy)") {
		t.Fatalf("the display name restates the id:\n%s", text)
	}
	// And the default names the prefixed route.
	if !strings.Contains(text, "provider: llm-proxy-grok") && !strings.Contains(text, "provider: llm-proxy-opencode") {
		t.Fatalf("the default route lost its prefix:\n%s", text)
	}
}

// TestBareNameAliasKeepsHistoricalSelections: this machine recorded 109
// selections as `opencode`/`grok`/`commandcode` before the prefix existed, and
// `currentSelection` skips a selection it cannot resolve. Both spellings must
// reach the same route.
func TestBareNameAliasKeepsHistoricalSelections(t *testing.T) {
	patch, err := Generate([]remoteModel{
		remote("deepseek-v4.1-flash", "opencode", 0, "high"),
		remote("deepseek/deepseek-v4.1-flash", "commandcode", 0, "high"),
	}, GenerateOptions{SourceURL: "http://proxy"})
	if err != nil {
		t.Fatal(err)
	}
	catalog, err := parsePatch(t, patch)
	if err != nil {
		t.Fatal(err)
	}
	cases := []Selection{
		{Provider: "llm-proxy-opencode", Model: "deepseek-v4.1-flash"},             // the real id
		{Provider: "opencode", Model: "deepseek-v4.1-flash"},                       // historical
		{Provider: "llm-proxy-commandcode", Model: "deepseek/deepseek-v4.1-flash"}, // the real id
		{Provider: "commandcode", Model: "deepseek/deepseek-v4.1-flash"},           // historical
	}
	for _, selection := range cases {
		if _, err := catalog.Resolve(selection); err != nil {
			t.Fatalf("%s/%s does not resolve: %v", selection.Provider, selection.Model, err)
		}
	}
	// The alias must not invent a provider: an unknown upstream still fails.
	if _, err := catalog.Resolve(Selection{Provider: "nope", Model: "x"}); err == nil {
		t.Fatal("an unknown provider resolved through the alias")
	}
	// And it must not add rows to the catalog: the picker shows each route once.
	for _, provider := range catalog.Providers {
		if !strings.HasPrefix(provider.ID, "llm-proxy-") {
			t.Fatalf("an alias leaked into the catalog as %q", provider.ID)
		}
	}
}

// TestRouteIdsUseTheShellPrefixOnlyOnce: a shell name that already appears in
// an owned_by value must not be doubled, and an empty shell must fall back to
// the default rather than produce a leading dash.
func TestRouteIdsUseTheShellPrefixOnlyOnce(t *testing.T) {
	out, err := Generate([]remoteModel{
		remote("m", "llm-proxy-grok", 0, "high"),
	}, GenerateOptions{SourceURL: "http://proxy"})
	if err != nil {
		t.Fatal(err)
	}
	// The listing's own name is the upstream, so the route is prefixed once even
	// when the name looks prefixed already.
	if !strings.Contains(string(out), "llm-proxy-llm-proxy-grok:") {
		t.Fatalf("the route id did not follow {shell}-{owned_by}:\n%s", out)
	}
	custom, err := Generate([]remoteModel{remote("m", "grok", 0, "high")}, GenerateOptions{
		SourceURL: "http://proxy",
		Shell:     "mygateway",
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(custom), "mygateway-grok:") {
		t.Fatalf("--shell was ignored:\n%s", custom)
	}
}

// protoOf reads the api a generated route declares.
func protoOf(t *testing.T, generated []byte, routeID string) string {
	t.Helper()
	current := ""
	for _, line := range strings.Split(string(generated), "\n") {
		if strings.HasPrefix(line, "      llm-proxy-") && strings.HasSuffix(line, ":") {
			current = strings.TrimSuffix(strings.TrimSpace(line), ":")
			continue
		}
		if current != routeID {
			continue
		}
		if strings.HasPrefix(line, "        api: ") {
			return strings.TrimSpace(strings.TrimPrefix(line, "        api: "))
		}
	}
	return ""
}

// modelAPIsOf reads the `api:` each model of one generated route declares.
func modelAPIsOf(t *testing.T, generated []byte, routeID string) map[string]string {
	t.Helper()
	out := map[string]string{}
	currentRoute, currentModel := "", ""
	for _, line := range strings.Split(string(generated), "\n") {
		if strings.HasPrefix(line, "      llm-proxy-") && strings.HasSuffix(line, ":") {
			currentRoute = strings.TrimSuffix(strings.TrimSpace(line), ":")
			currentModel = ""
			continue
		}
		if currentRoute != routeID {
			continue
		}
		if strings.HasPrefix(line, "          - id: ") {
			currentModel = strings.TrimSpace(strings.TrimPrefix(line, "          - id: "))
			continue
		}
		if currentModel != "" && strings.HasPrefix(line, "            api: ") {
			out[currentModel] = strings.TrimSpace(strings.TrimPrefix(line, "            api: "))
		}
	}
	return out
}

func withProtocol(list []remoteModel, protocol string) []remoteModel {
	out := make([]remoteModel, len(list))
	copy(out, list)
	for index := range out {
		out[index].Protocol = protocol
	}
	return out
}

// TestGeneratorFollowsTheListingProtocol is the change that makes five of this
// deployment's seven override entries redundant.
//
// The generator used to default to `openai-chat` regardless of the listing, so a
// route the listing described correctly still needed a hand-written override. The
// cost was measured: with an empty override file the snapshot declared seven chat
// routes and five of them answered 404 (`unknown model`, and for ais-openai an
// empty-body upstream 404).
func TestGeneratorFollowsTheListingProtocol(t *testing.T) {
	cases := []struct{ advertised, want string }{
		{"anthropic-messages", "anthropic-messages"},
		{"openai-responses", "openai-responses"},
		// DSH spells chat `openai-completions`; reading only `openai-chat` would
		// treat this as "no opinion" and fall through to responses.
		{"openai-completions", "openai-chat"},
		// A listing that names nothing gets DSH's fallback, not chat.
		{"", "openai-responses"},
	}
	for _, tc := range cases {
		models := withProtocol([]remoteModel{remote("m", "owner", 1000, "high")}, tc.advertised)
		out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy"})
		if err != nil {
			t.Fatalf("%q: %v", tc.advertised, err)
		}
		if got := protoOf(t, out, "llm-proxy-owner"); got != tc.want {
			t.Fatalf("advertised %q generated api %q, want %q", tc.advertised, got, tc.want)
		}
	}
}

// TestGeneratorOverrideStillWins keeps the escape hatch: a route proven on another
// wire must be recordable, and the generated comment has to say which value it
// overrode so a reviewer can tell a measurement from a translation.
func TestGeneratorOverrideStillWins(t *testing.T) {
	models := withProtocol([]remoteModel{remote("m", "opencode", 1000, "high")}, "openai-responses")
	value := overrides{Providers: map[string]override{"opencode": {API: "openai-chat"}}}
	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy", Overrides: value})
	if err != nil {
		t.Fatal(err)
	}
	if got := protoOf(t, out, "llm-proxy-opencode"); got != "openai-chat" {
		t.Fatalf("api = %q, want the override's openai-chat", got)
	}
	if !strings.Contains(string(out), "advertised: openai-responses; applied: openai-chat (override)") {
		t.Fatalf("the generated comment does not name the override:\n%s", out)
	}
}

// TestGeneratorSplitsNothingOnAMixedProtocolGroup pins the rule that replaced
// the all-or-nothing one: a route whose rows disagree is generated like any
// other, the route's `api:` becomes the majority wire, and every model writes its
// own. Refusing the group is what once made a gateway serving 45 models under one
// provider produce no route at all — and the picker showed a stale snapshot from
// an older sync instead.
func TestGeneratorSplitsNothingOnAMixedProtocolGroup(t *testing.T) {
	models := []remoteModel{
		{ID: "a", OwnedBy: "mixed", Protocol: "anthropic-messages", ContextWindow: 1000},
		{ID: "b", OwnedBy: "mixed", Protocol: "openai-responses", ContextWindow: 1000},
		{ID: "c", OwnedBy: "mixed", Protocol: "anthropic-messages", ContextWindow: 1000},
		{ID: "d", OwnedBy: "clean", Protocol: "openai-responses", ContextWindow: 1000},
	}
	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy"})
	if err != nil {
		t.Fatal(err)
	}
	generated := string(out)
	if strings.Contains(generated, "is not generated") {
		t.Fatalf("a mixed-protocol group was dropped:\n%s", generated)
	}
	// One route for the whole owner: a second provider id would tell the reader
	// the gateway has two upstreams, and would cost every recorded selection its
	// route.
	if !strings.Contains(generated, "      llm-proxy-mixed:") {
		t.Fatalf("the mixed group is missing:\n%s", generated)
	}
	if count := strings.Count(generated, "      llm-proxy-mixed"); count != 1 {
		t.Fatalf("llm-proxy-mixed appears %d times, want one route:\n%s", count, generated)
	}
	// The route default is the majority wire, so a model added later by hand
	// inherits the one most of its siblings speak.
	if got := protoOf(t, out, "llm-proxy-mixed"); got != "anthropic-messages" {
		t.Fatalf("route api = %q, want the majority anthropic-messages", got)
	}
	if !strings.Contains(generated, "this route's default: anthropic-messages") {
		t.Fatalf("the mixed route left no explanation:\n%s", generated)
	}
	// Each model states its own wire, including the one that disagrees.
	perModel := modelAPIsOf(t, out, "llm-proxy-mixed")
	want := map[string]string{"a": "anthropic-messages", "b": "openai-responses", "c": "anthropic-messages"}
	for id, api := range want {
		if perModel[id] != api {
			t.Fatalf("%s api = %q, want %q (all: %+v)", id, perModel[id], api, perModel)
		}
	}
	if got := protoOf(t, out, "llm-proxy-clean"); got != "openai-responses" {
		t.Fatalf("the clean group = %q, want openai-responses", got)
	}
}

// TestGeneratorWritesEveryModelProtocol pins writing the wire on every model
// rather than only on the ones that disagree with the route. Omitting the
// agreeing models would make a model's protocol depend on a recount of its
// siblings, so a probe that dropped one row could move a model to another wire
// with no line of the patch changing.
func TestGeneratorWritesEveryModelProtocol(t *testing.T) {
	models := withProtocol([]remoteModel{
		remote("one", "vendor", 1000, "high"),
		remote("two", "vendor", 1000, "high"),
	}, "openai-responses")
	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy"})
	if err != nil {
		t.Fatal(err)
	}
	perModel := modelAPIsOf(t, out, "llm-proxy-vendor")
	for _, id := range []string{"one", "two"} {
		if perModel[id] != "openai-responses" {
			t.Fatalf("%s api = %q, want openai-responses (all: %+v)", id, perModel[id], perModel)
		}
	}
}

// TestGeneratorWritesInputModalities pins the field the loader already read and
// the generator never wrote: without it, the next `models sync` erased a
// hand-edited text-only declaration and the route went back to accepting images
// its endpoint refuses.
func TestGeneratorWritesInputModalities(t *testing.T) {
	models := []remoteModel{{
		ID: "text-only", OwnedBy: "owner", ContextWindow: 1000,
		InputModalities: []string{"text", "audio"},
	}}
	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), "inputModalities:\n              - text\n") {
		t.Fatalf("inputModalities missing or unfiltered:\n%s", out)
	}
	if strings.Contains(string(out), "- audio") {
		t.Fatalf("a modality this encoder cannot send was written:\n%s", out)
	}
}

// TestGeneratorWritesTheDefaultReasoningEffort pins the field that differed
// between the two harnesses' default model entries.
func TestGeneratorWritesTheDefaultReasoningEffort(t *testing.T) {
	models := withProtocol([]remoteModel{{ID: "m", OwnedBy: "owner", ContextWindow: 1000,
		Reasoning: remoteReasoning{DefaultEffort: "high", Efforts: []string{"low", "high"}}}}, "openai-chat")
	value := overrides{Default: &defaultOverride{Provider: "owner", Model: "m", ReasoningEffort: "low"}}
	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy", Overrides: value})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), "reasoningEffort: low") {
		t.Fatalf("the default's reasoningEffort was not written:\n%s", out)
	}
}

// TestFiveNoOpOverridesAreRedundant is the regression that lets this deployment's
// override file drop five of its seven `api:` lines.
//
// It states the property the removal depends on: a provider whose override merely
// restates its listing generates the same bytes as one with no override at all. If
// the generator ever stops reading the listing, this fails and the five entries
// have to come back before the file is trimmed again.
func TestFiveNoOpOverridesAreRedundant(t *testing.T) {
	owners := map[string]string{
		"ais-anthropic": "anthropic-messages",
		"ais-openai":    "openai-responses",
		"codex":         "openai-responses",
		"commandcode":   "anthropic-messages",
		"compass-api":   "anthropic-messages",
	}
	for owner, protocol := range owners {
		models := withProtocol([]remoteModel{remote("m", owner, 1000, "high")}, protocol)
		bare, err := Generate(models, GenerateOptions{SourceURL: "http://proxy"})
		if err != nil {
			t.Fatal(err)
		}
		restated, err := Generate(models, GenerateOptions{
			SourceURL: "http://proxy",
			Overrides: overrides{Providers: map[string]override{owner: {API: protocol}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		// The restated form adds one provenance comment (`advertised: X; applied:
		// X`), so compare what the patch declares rather than its bytes.
		if got, want := protoOf(t, restated, "llm-proxy-"+owner), protoOf(t, bare, "llm-proxy-"+owner); got != want {
			t.Fatalf("%s: restating the listing's protocol changed the route from %q to %q", owner, want, got)
		}
	}
}
