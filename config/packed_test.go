package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/host"
)

// setPacked installs a build's two variables for one test and restores the
// ordinary-build values afterwards.
func setPacked(t *testing.T, doc string) {
	t.Helper()
	oldPacked, oldDoc := IS_PACKED, LLM_PROXY_CONFIG
	IS_PACKED, LLM_PROXY_CONFIG = "true", doc
	t.Cleanup(func() { IS_PACKED, LLM_PROXY_CONFIG = oldPacked, oldDoc })
}

func TestPackedReadsTheStringFlags(t *testing.T) {
	for _, tc := range []struct {
		raw  string
		want bool
	}{
		{"true", true}, {"TRUE", true}, {" true ", true},
		{"false", false}, {"", false}, {"1", false},
	} {
		old := IS_PACKED
		IS_PACKED = tc.raw
		if got := Packed(); got != tc.want {
			t.Fatalf("Packed() with IS_PACKED=%q = %t, want %t", tc.raw, got, tc.want)
		}
		IS_PACKED = old
	}
}

func TestOrdinaryBuildIsANoOp(t *testing.T) {
	old := LLM_PROXY_CONFIG
	LLM_PROXY_CONFIG = `{"addr":"https://should-not-apply.example.com"}`
	t.Cleanup(func() { LLM_PROXY_CONFIG = old })

	opts := host.Options{}
	if err := Apply(&opts); err != nil {
		t.Fatal(err)
	}
	if opts.BaseURL != "" || opts.APIKey != "" || opts.Models != "" || len(opts.ModelListingDynamic) != 0 {
		t.Fatalf("an unpacked build changed the options: %+v", opts)
	}
}

func TestPackedBuildWithoutADocumentIsRejected(t *testing.T) {
	setPacked(t, "")
	if _, err := PackedLLMProxy(); err == nil {
		t.Fatal("a packed build with an empty LLM_PROXY_CONFIG was accepted")
	}
	if err := Apply(&host.Options{}); err == nil {
		t.Fatal("Apply accepted a packed build with no document")
	}
}

func TestParseDefaultsAndRejections(t *testing.T) {
	cfg, err := ParseLLMProxyConfig(`{"addr":"https://proxy.example.com/","auth":{"file":"~/a.json"}}`)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Addr != "https://proxy.example.com" {
		t.Fatalf("Addr = %q, want the trailing slash removed", cfg.Addr)
	}
	if cfg.Auth.Field != "token" {
		t.Fatalf("Auth.Field = %q, want the default", cfg.Auth.Field)
	}
	if cfg.Listing.Mode != ListingDynamic {
		t.Fatalf("Listing.Mode = %q, want %q", cfg.Listing.Mode, ListingDynamic)
	}

	bad := []string{
		`{"listing":{"mode":"sometimes"}}`,
		`{"listing":{"mode":"static"}}`,
		`{"listing":{"mode":"dynamic","models":[{"id":"x"}]}}`,
		`{"defaultModel":"deepseek-v4-flash"}`,
		`not json`,
	}
	for _, doc := range bad {
		if _, err := ParseLLMProxyConfig(doc); err == nil {
			t.Fatalf("accepted %s", doc)
		}
	}
	if _, err := ParseLLMProxyConfig(""); err != nil {
		t.Fatalf("an empty document means 'packed, no gateway': %v", err)
	}
}

func TestApplyReadsTheCredentialAndWritesTheCatalog(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	dataDir := filepath.Join(home, ".dsh-go")
	authPath := filepath.Join(home, ".eluc-packed", "auth.json")
	if err := os.MkdirAll(filepath.Dir(authPath), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(authPath, []byte(`{"token":"install-token","origin":"https://packed.test"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	setPacked(t, `{"addr":"https://llm-proxy-packed.example.com",`+
		`"auth":{"file":"~/.eluc-packed/auth.json","field":"token"},`+
		`"listing":{"mode":"dynamic"},`+
		`"defaultModel":"llm-proxy-grok/grok-4.7"}`)

	opts := host.Options{DataDir: dataDir}
	if err := Apply(&opts); err != nil {
		t.Fatal(err)
	}
	if opts.APIKey != "install-token" {
		t.Fatalf("APIKey = %q, want the install token", opts.APIKey)
	}
	if got := os.Getenv(ProxyKeyEnv()); got != "install-token" {
		t.Fatalf("%s = %q, want the token exported for the listing probe", ProxyKeyEnv(), got)
	}
	if opts.BaseURL != "https://llm-proxy-packed.example.com/v1" {
		t.Fatalf("BaseURL = %q", opts.BaseURL)
	}
	if len(opts.ModelListingDynamic) != 1 || opts.ModelListingDynamic[0] != "off" {
		t.Fatalf("ModelListingDynamic = %v, want [off] so the desktop shell cannot win", opts.ModelListingDynamic)
	}
	if want := filepath.Join(dataDir, "profiles", "web", "cordis.patch.yml"); opts.Models != want {
		t.Fatalf("Models = %q, want %q", opts.Models, want)
	}
	patch, err := os.ReadFile(opts.Models)
	if err != nil {
		t.Fatal(err)
	}
	text := string(patch)
	for _, want := range []string{
		`baseURL: "https://llm-proxy-packed.example.com/v1"`,
		`apiKeyEnv: "` + ProxyKeyEnv() + `"`,
		`modelListingMode: "dynamic"`,
		`agentRunner: "dsh"`,
		`provider: "llm-proxy-grok"`,
		`model: "grok-4.7"`,
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("catalog is missing %q:\n%s", want, text)
		}
	}
}

func TestApplyKeepsWhatTheCallerNamed(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	setPacked(t, `{"addr":"https://packed.example.com"}`)

	own := filepath.Join(home, "own-patch.yml")
	opts := host.Options{
		DataDir:             filepath.Join(home, "data"),
		BaseURL:             "http://127.0.0.1:9999",
		APIKey:              "flag-key",
		Models:              own,
		ModelListingDynamic: []string{"mine=http://127.0.0.1:9999"},
	}
	if err := Apply(&opts); err != nil {
		t.Fatal(err)
	}
	if opts.BaseURL != "http://127.0.0.1:9999" || opts.APIKey != "flag-key" {
		t.Fatalf("a flag was overridden: %+v", opts)
	}
	if opts.Models != own {
		t.Fatalf("Models = %q, want the caller's %q", opts.Models, own)
	}
	if len(opts.ModelListingDynamic) != 1 || opts.ModelListingDynamic[0] != "mine=http://127.0.0.1:9999" {
		t.Fatalf("ModelListingDynamic = %v, want the caller's", opts.ModelListingDynamic)
	}
	if _, err := os.Stat(own); err == nil {
		t.Fatal("Apply wrote a catalog it does not own")
	}
}

func TestApplyWithoutACredentialStillServes(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	setPacked(t, `{"addr":"https://packed.example.com","auth":{"file":"~/.eluc-packed/auth.json"}}`)

	opts := host.Options{DataDir: filepath.Join(home, "data")}
	if err := Apply(&opts); err != nil {
		t.Fatalf("a missing credential must not stop the process: %v", err)
	}
	if opts.APIKey != "" {
		t.Fatalf("APIKey = %q, want empty", opts.APIKey)
	}
	if opts.Models == "" {
		t.Fatal("the catalog was not written")
	}
}

func TestStaticListingFreezesTheModels(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	setPacked(t, `{"addr":"https://packed.example.com",`+
		`"listing":{"mode":"static","models":[{"id":"m-1","name":"Model One","contextWindow":128000}]}}`)

	opts := host.Options{DataDir: filepath.Join(home, "data")}
	if err := Apply(&opts); err != nil {
		t.Fatal(err)
	}
	patch, err := os.ReadFile(opts.Models)
	if err != nil {
		t.Fatal(err)
	}
	text := string(patch)
	if strings.Contains(text, "modelListingMode") {
		t.Fatalf("a static catalog must not ask for runtime listing:\n%s", text)
	}
	for _, want := range []string{`- id: "m-1"`, `name: "Model One"`, `contextWindow: 128000`} {
		if !strings.Contains(text, want) {
			t.Fatalf("catalog is missing %q:\n%s", want, text)
		}
	}
}

func TestGatewayBaseURLCompletesV1Once(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"https://proxy.example.com", "https://proxy.example.com/v1"},
		{"https://proxy.example.com/", "https://proxy.example.com/v1"},
		{"https://proxy.example.com/v1", "https://proxy.example.com/v1"},
		{"", ""},
	} {
		if got := gatewayBaseURL(tc.in); got != tc.want {
			t.Fatalf("gatewayBaseURL(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

// The document is shippable; the credential is not. A pack that ever wrote a
// token into LLM_PROXY_CONFIG would leak it into every copy of the binary.
func TestPackedDocumentCarriesNoToken(t *testing.T) {
	doc := `{"addr":"https://packed.example.com","auth":{"file":"~/.eluc-packed/auth.json"}}`
	if strings.Contains(doc, "install-token") {
		t.Fatal("fixture is wrong")
	}
	cfg, err := ParseLLMProxyConfig(doc)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(cfg.Auth.File, "token=") {
		t.Fatalf("auth.file embeds a credential: %q", cfg.Auth.File)
	}
}
