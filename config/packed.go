package config

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/host"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/version"
)

// The packed llm-proxy document.
//
// A packed build reaches models through one gateway, and the pieces it needs are
// the same on every machine of that deployment: the address, how routes are
// listed, and where the per-install credential lives. Only the credential
// differs per machine, which is why this document names a file instead of
// carrying a token.

// LLMProxyConfig is LLM_PROXY_CONFIG after parsing.
type LLMProxyConfig struct {
	Addr string `json:"addr,omitempty"`
	Auth struct {
		// File is a JSON file holding the credential; ~ is expanded against the
		// installing user's home.
		File string `json:"file,omitempty"`
		// Field is the file's top-level key holding the token. Empty means
		// "token".
		Field string `json:"field,omitempty"`
	} `json:"auth,omitempty"`
	Listing struct {
		// Mode is dynamic (list from the gateway, the default) or static (use
		// Models, frozen at build time).
		Mode   string     `json:"mode,omitempty"`
		Models []LLMModel `json:"models,omitempty"`
	} `json:"listing,omitempty"`
	// DefaultModel is "provider/model", the route sessions start on. Empty
	// leaves the first listed route.
	DefaultModel string `json:"defaultModel,omitempty"`
}

// LLMModel is one pinned route, used when listing.mode is static.
type LLMModel struct {
	ID            string `json:"id"`
	Name          string `json:"name,omitempty"`
	ContextWindow int    `json:"contextWindow,omitempty"`
	MaxTokens     int    `json:"maxTokens,omitempty"`
}

// Listing modes.
const (
	ListingDynamic = "dynamic"
	ListingStatic  = "static"
)

// ProxyProviderID is the route-id the generated catalog uses for the gateway.
// It is the id DSH's own launcher gives it, so a packed deployment and a
// desktop DSH see the same provider name.
const ProxyProviderID = "llm-proxy"

// ProxyKeyEnv is the environment variable the generated catalog reads the
// credential from: modelconfig.DefaultAPIKeyEnv("llm-proxy"). The packed
// document has no field for it because there is only one correct name.
func ProxyKeyEnv() string { return modelconfig.DefaultAPIKeyEnv(ProxyProviderID) }

// ParseLLMProxyConfig decodes a packed document. An empty document is not an
// error: it means "packed, but no gateway", which is a build that keeps its
// routes in a profile.
func ParseLLMProxyConfig(raw string) (LLMProxyConfig, error) {
	var cfg LLMProxyConfig
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return cfg, nil
	}
	if err := json.Unmarshal([]byte(raw), &cfg); err != nil {
		return LLMProxyConfig{}, fmt.Errorf("LLM_PROXY_CONFIG is not JSON: %w", err)
	}
	cfg.Addr = strings.TrimRight(strings.TrimSpace(cfg.Addr), "/")
	cfg.Auth.File = strings.TrimSpace(cfg.Auth.File)
	cfg.Auth.Field = strings.TrimSpace(cfg.Auth.Field)
	if cfg.Auth.Field == "" {
		cfg.Auth.Field = "token"
	}
	cfg.Listing.Mode = strings.ToLower(strings.TrimSpace(cfg.Listing.Mode))
	if cfg.Listing.Mode == "" {
		cfg.Listing.Mode = ListingDynamic
	}
	switch cfg.Listing.Mode {
	case ListingDynamic:
		if len(cfg.Listing.Models) > 0 {
			return LLMProxyConfig{}, fmt.Errorf("LLM_PROXY_CONFIG: listing.models is only meaningful with listing.mode %q", ListingStatic)
		}
	case ListingStatic:
		if len(cfg.Listing.Models) == 0 {
			return LLMProxyConfig{}, fmt.Errorf("LLM_PROXY_CONFIG: listing.mode %q needs listing.models", ListingStatic)
		}
	default:
		return LLMProxyConfig{}, fmt.Errorf("LLM_PROXY_CONFIG: unknown listing.mode %q (want %q or %q)", cfg.Listing.Mode, ListingDynamic, ListingStatic)
	}
	cfg.DefaultModel = strings.TrimSpace(cfg.DefaultModel)
	if cfg.DefaultModel != "" && !strings.Contains(cfg.DefaultModel, "/") {
		return LLMProxyConfig{}, fmt.Errorf("LLM_PROXY_CONFIG: defaultModel %q must be provider/model", cfg.DefaultModel)
	}
	return cfg, nil
}

// PackedLLMProxy is the document this binary was linked with.
//
// A packed build with an empty document is rejected rather than ignored: the two
// variables are written by one pack command, so a build that has one and not the
// other is a mistake that would otherwise look like "the gateway silently does
// nothing".
func PackedLLMProxy() (LLMProxyConfig, error) {
	if !Packed() {
		return LLMProxyConfig{}, nil
	}
	if strings.TrimSpace(LLM_PROXY_CONFIG) == "" {
		return LLMProxyConfig{}, fmt.Errorf("this is a packed build but LLM_PROXY_CONFIG is empty; pack it with a gateway address")
	}
	return ParseLLMProxyConfig(LLM_PROXY_CONFIG)
}

// LLMProxyAddr is the packed gateway's address, or "" when this build is not
// packed or names no gateway. It is the one accessor a launcher (eluc) uses
// instead of carrying its own copy of the address.
func LLMProxyAddr() string {
	cfg, err := PackedLLMProxy()
	if err != nil {
		return ""
	}
	return cfg.Addr
}

// Apply installs the packed document on one launch's options.
//
// It runs before host.NewServer and fills only what the caller left empty, so a
// flag or an environment variable still wins: an operator debugging a packed
// machine must not have to rebuild it. When the build is not packed this is a
// no-op, and the host's own defaults (including its desktop gateway) stand.
func Apply(opts *host.Options) error {
	if opts == nil || !Packed() {
		return nil
	}
	cfg, err := PackedLLMProxy()
	if err != nil {
		return err
	}
	if cfg.Addr == "" {
		return nil
	}

	token, tokenErr := readCredential(cfg.Auth.File, cfg.Auth.Field)
	if tokenErr != nil {
		// A packed machine that was never installed still serves its pages; the
		// gateway will answer 401, which is a better clue than a dead process.
		fmt.Fprintf(stderrOf(opts), "dsh-go: packed credential: %v\n", tokenErr)
	}
	if token != "" {
		if err := os.Setenv(ProxyKeyEnv(), token); err != nil {
			return fmt.Errorf("set %s: %w", ProxyKeyEnv(), err)
		}
		if strings.TrimSpace(opts.APIKey) == "" {
			opts.APIKey = token
		}
	}
	if strings.TrimSpace(opts.BaseURL) == "" {
		opts.BaseURL = gatewayBaseURL(cfg.Addr)
	}

	// Only the catalog this function owns is written: a caller that named its
	// own patch (--models) keeps it, and then the packed listing stays out of
	// the way.
	if strings.TrimSpace(opts.Models) == "" {
		patch, err := renderCatalog(cfg)
		if err != nil {
			return err
		}
		path := filepath.Join(dataDirOf(opts), "profiles", "web", "cordis.patch.yml")
		if existing, readErr := os.ReadFile(path); readErr != nil || string(existing) != patch {
			if err := writeFile(path, []byte(patch)); err != nil {
				return err
			}
		}
		opts.Models = path
		// No gateway default may compete with the packed catalog: the host fills
		// an empty ModelListingDynamic with its desktop shell, and a shell with
		// this provider's id wins over the patch (host/live.go).
		if len(opts.ModelListingDynamic) == 0 {
			opts.ModelListingDynamic = []string{"off"}
		}
	}
	return nil
}

// gatewayBaseURL is the prefix every request is built on. dsh-go's clients
// expect the /v1 suffix (llm.Config.BaseURL), so a bare origin is completed here.
func gatewayBaseURL(addr string) string {
	addr = strings.TrimRight(strings.TrimSpace(addr), "/")
	if addr == "" || strings.HasSuffix(addr, "/v1") {
		return addr
	}
	return addr + "/v1"
}

// readCredential reads the token out of the install's credential file. It is a
// file rather than a field here because the document is per-build and the token
// is per-install.
func readCredential(path, field string) (string, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return "", nil
	}
	expanded, err := expandHome(path)
	if err != nil {
		return "", err
	}
	data, err := os.ReadFile(expanded)
	if err != nil {
		return "", fmt.Errorf("read %s: %w", expanded, err)
	}
	var doc map[string]any
	if err := json.Unmarshal(data, &doc); err != nil {
		return "", fmt.Errorf("%s is not JSON: %w", expanded, err)
	}
	raw, ok := doc[field]
	if !ok {
		return "", fmt.Errorf("%s has no %q field", expanded, field)
	}
	token, ok := raw.(string)
	if !ok {
		return "", fmt.Errorf("%s field %q is not a string", expanded, field)
	}
	if strings.TrimSpace(token) == "" {
		return "", fmt.Errorf("%s field %q is empty", expanded, field)
	}
	return strings.TrimSpace(token), nil
}

func expandHome(path string) (string, error) {
	switch {
	case path == "~":
		return os.UserHomeDir()
	case strings.HasPrefix(path, "~/"):
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		return filepath.Join(home, path[2:]), nil
	default:
		return path, nil
	}
}

// dataDirOf mirrors the host's own default so the catalog lands where the host
// will look for it, even though Apply runs before ApplyDefaults.
func dataDirOf(opts *host.Options) string {
	if dir := strings.TrimSpace(opts.DataDir); dir != "" {
		return dir
	}
	if dir := strings.TrimSpace(os.Getenv(host.EnvHome)); dir != "" {
		return dir
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return filepath.Join(os.TempDir(), "dsh-go")
	}
	return filepath.Join(home, ".dsh-go")
}

// stderrOf is where warnings go. Apply runs before ApplyDefaults, so the host
// has not filled this field yet.
func stderrOf(opts *host.Options) io.Writer {
	if opts.Stderr != nil {
		return opts.Stderr
	}
	return os.Stderr
}

// Version is the dsh-go version this binary reports.
func Version() string { return strings.TrimSpace(version.Version) }

func writeFile(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o600)
}
