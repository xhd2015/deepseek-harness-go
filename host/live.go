package host

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
)

// liveSurface is the runtime listing half of a model surface.
type liveSurface struct {
	controller *modelconfig.LiveController
	// overridesPath is the file the shells were built from, empty when none. A
	// refresh re-reads it: a person who edits cordis.overrides.yml expects the
	// next refresh to apply the edit, not the next restart.
	overridesPath string
	// logf reports a refresh failure once instead of on every request.
	logf func(format string, args ...any)
}

// liveShells builds the shells this host probes.
//
// Two sources feed it, and both end up as the same shape:
//
//   - `--model-listing-dynamic` tokens, which are empty for a host that names
//     none and filled by ApplyDefaults with this deployment's own gateway;
//   - a patch provider that declares `modelListingMode: dynamic`.
//
// A route id claimed by both is probed once, and the flag wins: it is the more
// explicit statement, and two shells under one id would each delete the other's
// routes on every refresh.
func liveShells(opts Options, static *modelconfig.Catalog, logf func(string, ...any)) ([]modelconfig.LiveShell, string, error) {
	specs, err := modelconfig.ParseLiveSpecs(opts.ModelListingDynamic)
	if err != nil {
		return nil, "", err
	}
	overridesPath, overrideLayer := loadOverrideLayer(opts)
	logf("models: overrides from %s", overridesPath)

	shells := make([]modelconfig.LiveShell, 0, len(specs)+1)
	claimed := make(map[string]bool, len(specs))
	for _, spec := range specs {
		claimed[spec.ID] = true
		shells = append(shells, newLiveShell(spec, overrideLayer))
	}
	if static != nil {
		for _, provider := range static.Providers {
			if provider.ModelListingMode != "dynamic" {
				continue
			}
			if claimed[provider.ID] {
				logf("models: %s declares modelListingMode dynamic, which %s already names; the flag wins",
					provider.ID, "--model-listing-dynamic")
				continue
			}
			spec := modelconfig.LiveSpec{
				ID:               provider.ID,
				BaseURL:          provider.BaseURL,
				GroupByProviders: provider.GroupByProviders,
				APIKeyEnv:        provider.APIKeyEnv,
				// The routes this gateway lists are synthesised from this spec, so a missing field here
				// leaves every turn presenting the protocol's default header instead of the one the
				// profile declared — which is how a bearer gateway answered 401 to x-api-key long after
				// the declaration was added.
				AuthHeader:  provider.AuthHeader,
				AgentRunner: provider.AgentRunner,
			}
			shell := newLiveShell(spec, overrideLayer)
			shell.DisplayName = provider.Name
			shell.TimeoutMs = provider.ModelsTimeoutMs
			shell.MaxAgeMs = provider.ModelsMaxAgeMs
			shell.DefaultContextWindow = provider.DefaultContextWindow
			shell.DefaultMaxTokens = provider.DefaultMaxTokens
			shells = append(shells, shell)
		}
	}
	if len(shells) == 0 {
		return nil, overridesPath, nil
	}
	for _, shell := range shells {
		logf("models: live shell %s → %s (grouped=%t, agent-runner=%q, refresh %dms)",
			shell.ID, shell.BaseURL, shell.GroupByProviders, shell.AgentRunner, shell.MaxAgeMs)
	}
	return shells, overridesPath, nil
}

// newLiveShell fills one shell from the parsed spec and the override layer.
func newLiveShell(spec modelconfig.LiveSpec, layer modelconfig.OverrideLayer) modelconfig.LiveShell {
	shell := modelconfig.LiveShell{
		LiveSpec:             spec,
		TimeoutMs:            modelconfig.DefaultLiveTimeoutMs,
		MaxAgeMs:             modelconfig.DefaultLiveMaxAgeMs,
		RetryMs:              modelconfig.DefaultLiveRetryMs,
		DefaultContextWindow: modelconfig.DefaultLiveContextWindow,
		DefaultMaxTokens:     modelconfig.DefaultLiveMaxTokens,
		ProviderOverrides:    layer.Providers,
		ModelOverrides:       layer.Models,
	}
	if strings.TrimSpace(shell.APIKeyEnv) == "" {
		// The flag derives the env name from the id, the way DSH's launcher does;
		// a shell that names one keeps it.
		shell.APIKeyEnv = modelconfig.DefaultAPIKeyEnv(spec.ID)
	}
	if strings.TrimSpace(layer.BaseURL) != "" && strings.TrimSpace(shell.BaseURL) == "" {
		shell.BaseURL = layer.BaseURL
	}
	shell.APIKey = strings.TrimSpace(layer.APIKey)
	return shell
}

// loadOverrideLayer reads the hand-written override file beside the patch.
//
// The path is the one `models sync` already uses for the same file
// (run/models.go derives it as `filepath.Dir(outPath)/cordis.overrides.yml`), so
// a person edits one file and both the generator and the runtime see it.
//
// The directory is dsh-go's own first, and DSH's shared home only when dsh-go has
// nothing. Following the patch's own fallback would read `~/.dsh`'s overrides for
// a deployment that never had a dsh-go patch — borrowing another application's
// measurements because this one was unconfigured.
func loadOverrideLayer(opts Options) (string, modelconfig.OverrideLayer) {
	if models := strings.TrimSpace(opts.Models); models == "off" || models == "none" {
		return "", modelconfig.OverrideLayer{}
	}
	path := filepath.Join(overrideDir(opts), modelconfig.DefaultOverridesName)
	layer, err := modelconfig.LoadOverrideLayer(path)
	if err != nil {
		// A malformed override file must not take the server down: the static
		// patch is still a working catalog, and the warning names the file to fix.
		return path, modelconfig.OverrideLayer{}
	}
	return path, layer
}

// overrideDir names the directory holding this deployment's patch and overrides.
//
// An explicitly named patch wins, because its directory is the one the operator
// pointed at. Otherwise dsh-go's data directory is preferred, and DSH's home is
// used only when dsh-go holds neither file — which is the one case where the two
// applications really are reading the same catalog.
func overrideDir(opts Options) string {
	if models := strings.TrimSpace(opts.Models); models != "" && models != "off" && models != "none" {
		return filepath.Dir(models)
	}
	own := filepath.Join(opts.DataDir, "profiles", "web")
	if fileExists(filepath.Join(own, "cordis.patch.yml")) || fileExists(filepath.Join(own, modelconfig.DefaultOverridesName)) {
		return own
	}
	shared := filepath.Join(opts.UserHome, ".dsh", "profiles", "web")
	if shared != own && fileExists(filepath.Join(shared, "cordis.patch.yml")) {
		return shared
	}
	return own
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// startLiveOverlay builds the controller without probing.
//
// The callback is installed separately (install) and the first probe starts after
// that (Start), because the caller needs the controller in hand before it can
// describe what a change means. A controller that started inside this function
// could finish its first probe before the caller assigned the value it reads.
func startLiveOverlay(opts Options, shells []modelconfig.LiveShell, overridesPath string,
	logf func(string, ...any),
) *liveSurface {
	if len(shells) == 0 {
		return nil
	}
	return &liveSurface{
		controller:    modelconfig.NewLiveController(shells, logf, nil),
		overridesPath: overridesPath,
		logf:          logf,
	}
}

// awaitReady blocks until the first probe has answered or ctx expires.
//
// DSH waits on every path that touches a route: `awaitLiveCatalog` is called from
// listModels, resolveModel and prepareCall
// (packages/llm/llm-pi-ai/src/live-catalog.ts). This host waited only in the
// catalog reader, so a turn that began right after boot could resolve against the
// static snapshot while the probe was still in flight and fail with "no client
// configured" for a model the picker had just offered.
//
// Expiry is not an error: the static routes stay served, which is what a gateway
// that never answers leaves behind. The caller logs and continues.
func (l *liveSurface) awaitReady(ctx context.Context) error {
	if l == nil || l.controller == nil {
		return nil
	}
	return l.controller.Ready(ctx)
}

// install wires the change callback and starts the first probe.
func (l *liveSurface) install(onChange func([]modelconfig.Provider)) {
	if l == nil || l.controller == nil {
		return
	}
	l.controller.SetOnChange(onChange)
	l.controller.Start()
	// Report the outcome of the first probe. "0 routes" at startup is a snapshot taken before this
	// goroutine can have finished, so without a line here a run cannot distinguish "the gateway
	// listed 87 routes and they arrived late" from "the gateway listed nothing" — the difference
	// between a working packed client and a broken one.
	go func() {
		if err := l.controller.Ready(context.Background()); err != nil {
			l.logf("models: live probe did not settle: %v", err)
			return
		}
		providers := l.controller.Routes()
		total := 0
		for _, provider := range providers {
			total += len(provider.Models)
		}
		l.logf("models: live probe settled with %d route(s) across %d provider(s)", total, len(providers))
		for _, provider := range providers {
			l.logf("models: live provider %s has %d route(s)", provider.ID, len(provider.Models))
		}
	}()
}

// refresh re-probes every shell, ignoring max-age, after re-reading the override
// file so an edit applies on the next refresh instead of the next restart.
func (l *liveSurface) refresh(ctx context.Context) error {
	if l == nil || l.controller == nil {
		return nil
	}
	if l.overridesPath != "" {
		layer, err := modelconfig.LoadOverrideLayer(l.overridesPath)
		if err != nil {
			l.logf("models: %s: %v; refresh keeps the previous overrides", l.overridesPath, err)
		} else {
			// Installed through the controller so the swap is serialized with the
			// probes that read the shells; editing a local copy and assigning it
			// afterwards raced the first probe.
			l.controller.WithShells(func(shells []modelconfig.LiveShell) {
				for index := range shells {
					shells[index].ProviderOverrides = layer.Providers
					shells[index].ModelOverrides = layer.Models
					if strings.TrimSpace(layer.APIKey) != "" {
						shells[index].APIKey = strings.TrimSpace(layer.APIKey)
					}
				}
			})
		}
	}
	return l.controller.Refresh(ctx)
}

// mergeLive applies the overlay to the static catalog, DSH's rule and only that
// rule: a static provider stays served, a live provider with the same id replaces
// it, and nothing removes a static route.
//
// The replacement is announced for the same reason DSH announces it: a route that
// silently stops coming from the file it was hand-tuned in is a route whose next
// surprise has no explanation. The warning is per id, once per process.
//
// listingFailures are the rows the probe could not serve. They travel with the
// catalog so `models/catalog` reports them: a probe that answers 200 while
// dropping half its rows otherwise looks exactly like a gateway that serves less.
func mergeLive(static *modelconfig.Catalog, providers []modelconfig.Provider,
	listingFailures []modelconfig.Failure, logf func(string, ...any), warned map[string]bool,
) *modelconfig.Catalog {
	if len(providers) == 0 && len(listingFailures) == 0 {
		return static
	}
	merged := &modelconfig.Catalog{}
	if static != nil {
		merged.Default = static.Default
		merged.DefaultContextWindow = static.DefaultContextWindow
		merged.DefaultMaxTokens = static.DefaultMaxTokens
		merged.Failures = append([]modelconfig.Failure(nil), static.Failures...)
		merged.Providers = append([]modelconfig.Provider(nil), static.Providers...)
	}
	byID := make(map[string]int, len(merged.Providers))
	for index, provider := range merged.Providers {
		byID[provider.ID] = index
	}
	for _, provider := range providers {
		if index, ok := byID[provider.ID]; ok {
			if !warned[provider.ID] {
				warned[provider.ID] = true
				logf("models: live catalog replaces static provider %q from the patch", provider.ID)
			}
			merged.Providers[index] = provider
			continue
		}
		byID[provider.ID] = len(merged.Providers)
		merged.Providers = append(merged.Providers, provider)
	}
	merged.Failures = append(merged.Failures, listingFailures...)
	// The static default may name a route the overlay replaced; re-resolve so the
	// selection survives rather than pointing at a provider that no longer exists.
	//
	// A patch that names only `agent-default-model` is the case this ordering has
	// to keep: its selection is the only thing the file says, and Normalize would
	// replace it with whichever route the listing happens to sort first. So a
	// resolvable selection is kept as-is, and only an unresolvable one falls back
	// to the catalog's own order.
	if merged.Default.Provider == "" && merged.Default.Model == "" {
		merged.Normalize()
		return merged
	}
	if _, err := merged.Resolve(merged.Default); err != nil {
		merged.Default = modelconfig.Selection{}
		merged.Normalize()
	}
	return merged
}

// liveProviderIDs names the providers a live overlay currently serves, for the
// one log line that says what the runtime, not the file, decided.
func liveProviderIDs(providers []modelconfig.Provider) []string {
	out := make([]string, 0, len(providers))
	for _, provider := range providers {
		out = append(out, fmt.Sprintf("%s(%d)", provider.ID, len(provider.Models)))
	}
	return out
}

// routeProtocolOf names the wire a route ended up on, for the startup line that
// makes a silent protocol switch impossible to miss.
func routeProtocolOf(catalog *modelconfig.Catalog, providerID string) string {
	if catalog == nil {
		return ""
	}
	for _, provider := range catalog.Providers {
		if provider.ID == providerID {
			return provider.Protocol
		}
	}
	return ""
}

var _ = llm.ProtocolOpenAIChat

// liveProviders is the overlay currently in effect, or nil when no shell runs.
func liveProviders(live *liveSurface) []modelconfig.Provider {
	if live == nil || live.controller == nil {
		return nil
	}
	return live.controller.Routes()
}

// stop ends background refreshes.
func (l *liveSurface) stop() {
	if l == nil || l.controller == nil {
		return
	}
	l.controller.Dispose()
}
