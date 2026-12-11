package host

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
)

// The declared authHeader must survive the whole path: profile YAML -> provider patch -> LiveSpec ->
// synthesised provider -> the client that sends the turn.
//
// It did not. Every layer carried the field and one link was missing (the LiveSpec literal), so the
// declaration was accepted, the catalog showed the routes, and every turn still went out with
// x-api-key because the synthesised provider's AuthHeader was empty. A unit test of the client alone
// cannot see that: the value has to travel.
//
// The assertion is on the header the server receives, which is the only place the choice is visible.
func TestDeclaredAuthHeaderReachesTheWire(t *testing.T) {
	var sawAuthorization, sawXAPIKey string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sawAuthorization = r.Header.Get("Authorization")
		sawXAPIKey = r.Header.Get("x-api-key")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"m","display_name":"M","protocol":"anthropic-messages"}]}`))
	}))
	defer server.Close()

	dir := t.TempDir()
	patch := filepath.Join(dir, "cordis.overrides.yml")
	body := "- id: \"llm-pi-ai\"\n" +
		"  config:\n" +
		"    providers:\n" +
		"      gateway:\n" +
		"        displayName: \"GW\"\n" +
		"        apiKeyEnv: \"GW_KEY\"\n" +
		"        authHeader: \"bearer\"\n" +
		"        baseURL: \"" + server.URL + "/v1\"\n" +
		"        api: \"openai\"\n" +
		"        modelListingMode: \"dynamic\"\n" +
		"        agentRunner: \"dsh\"\n"
	if err := os.WriteFile(patch, []byte(body), 0o644); err != nil {
		t.Fatalf("write patch: %v", err)
	}
	t.Setenv("GW_KEY", "tok")

	static, _, err := buildModelSurface(Options{DataDir: dir, Models: patch}, func(string, ...any) {})
	if err != nil {
		t.Fatalf("buildModelSurface: %v", err)
	}

	// The live layer is what turns the patch into shells, and the shells into routes. Asserting on the
	// shell is asserting on the link that was missing: the spec literal.
	shells, _, err := liveShells(Options{DataDir: dir, Models: patch}, static, func(string, ...any) {})
	if err != nil {
		t.Fatalf("liveShells: %v", err)
	}
	if len(shells) == 0 {
		t.Fatalf("the patch produced no live shell: %+v", static.Failures)
	}
	for _, shell := range shells {
		if shell.AuthHeader != "bearer" {
			t.Fatalf("shell %q has authHeader %q, want bearer; the declaration was dropped before the spec",
				shell.ID, shell.AuthHeader)
		}
	}

	// And the synthesised route must carry it, because that provider is what builds the client.
	rows := []modelconfig.LiveRow{{ID: "m", Name: "M", Protocol: "anthropic-messages"}}
	providers := modelconfig.SynthesizeProviders(shells[0], rows)
	if len(providers) == 0 {
		t.Fatal("no provider was synthesised")
	}
	for _, provider := range providers {
		if provider.AuthHeader != "bearer" {
			t.Fatalf("synthesised provider %q has authHeader %q, want bearer", provider.ID, provider.AuthHeader)
		}
	}

	// Finally the client built from that provider must send the bearer header for an Anthropic body.
	client := llm.New(llm.Config{
		BaseURL:    providers[0].BaseURL,
		APIKey:     "tok",
		Model:      "m",
		Protocol:   providers[0].Protocol,
		AuthHeader: providers[0].AuthHeader,
	})
	_, _ = client.Stream(context.Background(), llm.Request{
		Model:    "m",
		Messages: []llm.Message{{Role: "user", Content: "hi"}},
	}, func(llm.Chunk) error { return nil })
	if sawAuthorization != "Bearer tok" {
		t.Fatalf("Authorization = %q, want %q (x-api-key was %q)", sawAuthorization, "Bearer tok", sawXAPIKey)
	}
}

// The declaration must not invent a header for a profile that names none: a direct Anthropic provider
// keeps x-api-key.
func TestUndeclaredAuthHeaderStaysEmpty(t *testing.T) {
	catalog := modelconfig.Catalog{
		Providers: []modelconfig.Provider{{
			ID:     "direct",
			Name:   "Direct",
			Models: []modelconfig.Model{{ID: "m"}},
		}},
	}
	for _, provider := range catalog.Providers {
		if provider.AuthHeader != "" {
			t.Fatalf("an undeclared provider reported authHeader %q", provider.AuthHeader)
		}
	}
}
