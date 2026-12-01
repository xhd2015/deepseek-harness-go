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
	path := filepath.Join(t.TempDir(), "cordis.patch.yml")
	if err := os.WriteFile(path, patch, 0o644); err != nil {
		t.Fatal(err)
	}
	return LoadPatch(path)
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

// TestWindowIsNotCopiedFromTheListing pins the rule that keeps compaction
// honest: a route can advertise a megatoken and still reject a 203k request, so
// the declared window is capped unless an override says otherwise.
func TestWindowIsNotCopiedFromTheListing(t *testing.T) {
	models := []remoteModel{
		remote("big", "p", 1000000, "high"),
		remote("small", "p", 30000, "high"),
		remote("none", "p", 0, "high"),
	}
	overrides := overrides{
		Cap: 128000,
		Models: map[string]override{
			"p/small": {ContextWindow: 20000, Reason: "203k rejected"},
		},
	}
	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy", Overrides: overrides})
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)

	if !strings.Contains(text, "advertised: 1000000; applied: 128000") {
		t.Fatalf("the capped route does not say what it advertises:\n%s", text)
	}
	if !strings.Contains(text, "contextWindow: 128000") {
		t.Fatalf("the advertised megatoken survived the cap:\n%s", text)
	}
	if !strings.Contains(text, "advertised: 30000; applied: 20000 (203k rejected)") {
		t.Fatalf("an override lost its reason:\n%s", text)
	}
	if !strings.Contains(text, "advertised: none; applied: 128000") {
		t.Fatalf("an undeclared window did not fall back to the assumption:\n%s", text)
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
	withDefault := overrides{Default: &struct {
		Provider string `yaml:"provider"`
		Model    string `yaml:"model"`
	}{Provider: "bbb", Model: "b-model"}}

	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy", Overrides: withDefault})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), "provider: bbb\n    model: b-model") {
		t.Fatalf("agent-default-model ignored the override:\n%s", out)
	}

	fallback, err := Generate(models, GenerateOptions{SourceURL: "http://proxy"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(fallback), "provider: aaa\n    model: a-model") {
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
		Cap: 128000,
		Providers: map[string]override{
			"commandcode": {API: "anthropic-messages", DisplayName: "Command Code (llm-proxy)"},
		},
		Default: &struct {
			Provider string `yaml:"provider"`
			Model    string `yaml:"model"`
		}{Provider: "opencode", Model: "deepseek-v4.1-flash"},
	}
	out, err := Generate(models, GenerateOptions{SourceURL: "http://proxy", Overrides: value})
	if err != nil {
		t.Fatal(err)
	}
	catalog, err := parsePatch(t, out)
	if err != nil {
		t.Fatalf("the generated patch does not load: %v\n%s", err, out)
	}
	if catalog.Default.Provider != "opencode" || catalog.Default.Model != "deepseek-v4.1-flash" {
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
	// The window that reaches compaction is the capped one, not the advertised.
	if route.ContextWindow != 128000 {
		t.Fatalf("contextWindow = %d, want the capped 128000", route.ContextWindow)
	}
}

// TestRegenerationNeverRaisesADeclaredWindow is the rule that stops a sync from
// undoing a measured choice. The opencode route declares 30000 because a 203k
// request was rejected on it; the listing says nothing for that route, so the
// old cap rule would have written 128000 and quadrupled the compaction window.
func TestRegenerationNeverRaisesADeclaredWindow(t *testing.T) {
	models := []remoteModel{
		remote("declared-small", "p", 0, "high"),
		remote("declared-big", "p", 1000000, "high"),
		remote("brand-new", "p", 0, "high"),
	}
	declared := map[string]int{
		"p/declared-small": 30000,
		// A declared value larger than the cap is still the declared value: the
		// rule is "do not raise", not "quietly lower".
		"p/declared-big": 200000,
	}
	out, err := Generate(models, GenerateOptions{
		SourceURL:       "http://proxy",
		Overrides:       overrides{Cap: 128000},
		DeclaredWindows: declared,
	})
	if err != nil {
		t.Fatal(err)
	}
	text := string(out)
	if !strings.Contains(text, "applied: 30000 (kept from the previous patch)") {
		t.Fatalf("the declared 30000 was not kept:\n%s", text)
	}
	if strings.Contains(text, "applied: 128000 (dsh-go's undeclared-window assumption)\n            contextWindow: 128000\n            reasoningEfforts:\n              low: Low\n              medium: Medium\n              high: High\n              xhigh: Xhigh\n              max: Max\n          - id: claude") {
		t.Fatalf("a declared route was overwritten:\n%s", text)
	}
	// A model with nothing declared still falls back to the cap.
	if !strings.Contains(text, "applied: 128000 (dsh-go's undeclared-window assumption)") {
		t.Fatalf("the new route lost its fallback:\n%s", text)
	}
	// An override still wins over a declared value.
	if !strings.Contains(text, "applied: 200000 (kept from the previous patch)") {
		t.Fatalf("the declared large value was lowered or lost:\n%s", text)
	}
}

// TestOverrideBeatsDeclared keeps the escape hatch: a measurement can move a
// window, and that is the only thing allowed to.
func TestOverrideBeatsDeclared(t *testing.T) {
	models := []remoteModel{remote("m", "p", 0, "high")}
	out, err := Generate(models, GenerateOptions{
		SourceURL:       "http://proxy",
		DeclaredWindows: map[string]int{"p/m": 30000},
		Overrides: overrides{
			Cap:    128000,
			Models: map[string]override{"p/m": {ContextWindow: 20000, Reason: "measured again"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), "applied: 20000 (measured again)") {
		t.Fatalf("the override did not win:\n%s", out)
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
		Cap: 128000,
		Models: map[string]override{
			"p/measured": {ContextWindow: 30000, Reason: "203k rejected"},
		},
	}
	first, err := Generate(models, GenerateOptions{SourceURL: "http://proxy", Overrides: overrides})
	if err != nil {
		t.Fatal(err)
	}
	// Feed the first output back as the declared windows, the way the next run
	// reads the file it just wrote.
	declared := map[string]int{}
	for key, window := range map[string]int{"p/advertised-none": 128000, "p/measured": 30000, "p/advertised-big": 128000} {
		declared[key] = window
	}
	second, err := Generate(models, GenerateOptions{
		SourceURL:       "http://proxy",
		Overrides:       overrides,
		DeclaredWindows: declared,
	})
	if err != nil {
		t.Fatal(err)
	}
	if string(first) != string(second) {
		t.Fatalf("a second run changed the bytes:\n--- first\n%s\n--- second\n%s", first, second)
	}
}
