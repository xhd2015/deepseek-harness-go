package main

import (
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/config"
)

func TestResolvePlatforms(t *testing.T) {
	got, err := resolvePlatforms("")
	if err != nil || len(got) != len(platforms) {
		t.Fatalf("default = %v, %v", got, err)
	}
	got, err = resolvePlatforms("linux-amd64, darwin-arm64")
	if err != nil || len(got) != 2 || got[0] != "linux-amd64" {
		t.Fatalf("explicit = %v, %v", got, err)
	}
	for _, bad := range []string{"windows-amd64", "linux", ","} {
		if _, err := resolvePlatforms(bad); err == nil {
			t.Fatalf("resolvePlatforms(%q) accepted it", bad)
		}
	}
}

func TestParseModels(t *testing.T) {
	models, err := parseModels("m-1:Model One, m-2")
	if err != nil {
		t.Fatal(err)
	}
	if len(models) != 2 || models[0].ID != "m-1" || models[0].Name != "Model One" || models[1].Name != "" {
		t.Fatalf("models = %+v", models)
	}
	for _, bad := range []string{"", ",", ":name"} {
		if _, err := parseModels(bad); err == nil {
			t.Fatalf("parseModels(%q) accepted it", bad)
		}
	}
}

// The linker splits -ldflags on spaces, so a document with one would be cut in
// half and the binary would start with a broken JSON string.
func TestPackedDocumentStaysCompact(t *testing.T) {
	doc := config.LLMProxyConfig{Addr: "https://proxy.example.com"}
	doc.Auth.File = "~/.eluc-packed/auth.json"
	doc.Listing.Mode = config.ListingDynamic
	raw := []byte(`{"addr":"https://proxy.example.com","auth":{"file":"~/.eluc-packed/auth.json"},"listing":{"mode":"dynamic"}}`)
	flags := ldflagsFor("0.1.87", raw)
	if strings.ContainsAny(string(raw), " \n\t") {
		t.Fatalf("fixture is not compact: %s", raw)
	}
	for _, want := range []string{"version.Version=0.1.87", "config.IS_PACKED=true", "config.LLM_PROXY_CONFIG=" + string(raw)} {
		if !strings.Contains(flags, want) {
			t.Fatalf("ldflags is missing %q:\n%s", want, flags)
		}
	}
	if _, err := config.ParseLLMProxyConfig(string(raw)); err != nil {
		t.Fatalf("the binary would reject its own document: %v", err)
	}
}
