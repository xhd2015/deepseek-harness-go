package modelconfig

// This file generates the cordis patch that LoadPatch reads.
//
// Why a generator rather than runtime discovery: the proxy already publishes
// every route it serves (GET /v1/models, with owned_by, protocol,
// context_window, max_tokens and reasoning efforts), but the catalog dsh-go
// serves comes from one YAML file. Writing that file by hand is how this
// machine ended up declaring two of the proxy's seven providers — every other
// route was unreachable and a stale selection looked like a backend bug.
//
// Two things the generator deliberately does NOT take from the listing:
//
//   - protocol. The listing says openai-responses for the opencode routes while
//     the patch in use says openai-chat, so the advertised value is not what
//     this deployment talks. Overrides decide, and the wire is proven by a real
//     prompt (see docs/models-sync.md).
//   - context_window. A route can advertise 1000000 and still reject a 203k
//     request; compaction sizes the window it is given, so copying the
//     advertised number reintroduces over-window requests. Overrides decide,
//     otherwise the value is capped.
//
// The output is sorted and free of timestamps so two runs over the same input
// produce identical bytes — `--check` can then be a CI gate instead of a diff
// nobody reads.

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

// DefaultProxyURL is where llm-proxy serves its aggregate catalog.
const DefaultProxyURL = "http://127.0.0.1:8890"

// DefaultWindowCap bounds a window the listing advertises. dsh-go compacts
// against the declared number, and an optimistic one is the bug that limit was
// meant to prevent; the routes here have rejected requests well under a
// megatoken.
const DefaultWindowCap = 128000

// DefaultOverridesName is the hand-written file merged into the generated
// patch, beside it.
const DefaultOverridesName = "cordis.overrides.yml"

// DefaultShell is the route prefix the generated providers carry.
//
// DSH synthesizes a grouped gateway's routes as `{shell}-{owned_by}`
// (deepseek-harness: packages/llm/llm-pi-ai/src/live-catalog.ts), and the shell
// is named by whoever launches it. `llm-proxy` is the name this deployment uses
// and the one every historical session already recorded, so it is the default
// rather than a hard-coded string elsewhere.
const DefaultShell = "llm-proxy"

// override replaces or annotates one generated field. Reason is written into
// the generated comment: a reviewer has to see why a value differs from what
// the proxy advertises.
type override struct {
	DisplayName   string `yaml:"displayName"`
	API           string `yaml:"api"`
	Reasoning     string `yaml:"reasoning"`
	ContextWindow int    `yaml:"contextWindow"`
	MaxTokens     int    `yaml:"maxTokens"`
	Reason        string `yaml:"reason"`
}

// overrides is the hand-written half of the patch.
type overrides struct {
	Cap       int                 `yaml:"cap"`
	BaseURL   string              `yaml:"baseURL"`
	APIKey    string              `yaml:"apiKey"`
	Providers map[string]override `yaml:"providers"`
	// Models is keyed "<provider>/<model id>".
	Models map[string]override `yaml:"models"`
	// Default is the agent-default-model entry; absent keeps the first provider
	// and its first model, in sorted order.
	Default *struct {
		Provider string `yaml:"provider"`
		Model    string `yaml:"model"`
	} `yaml:"agentDefault"`
}

// LoadOverrides reads the hand-written file. A missing file is not an error:
// the generator then runs with defaults only.
func LoadOverrides(path string) (overrides, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return overrides{}, nil
		}
		return overrides{}, err
	}
	var value overrides
	if err := yaml.Unmarshal(raw, &value); err != nil {
		return overrides{}, fmt.Errorf("%s: %w", path, err)
	}
	return value, nil
}

type remoteReasoning struct {
	DefaultEffort string   `json:"default_effort"`
	Disabled      bool     `json:"disabled"`
	Efforts       []string `json:"efforts"`
}

type remoteModel struct {
	ID            string          `json:"id"`
	OwnedBy       string          `json:"owned_by"`
	DisplayName   string          `json:"display_name"`
	Protocol      string          `json:"protocol"`
	ContextWindow int             `json:"context_window"`
	MaxTokens     int             `json:"max_tokens"`
	Reasoning     remoteReasoning `json:"reasoning"`
}

// FetchModels reads the proxy's aggregate listing.
func FetchModels(ctx context.Context, baseURL string, client *http.Client) ([]remoteModel, error) {
	if client == nil {
		client = &http.Client{Timeout: 20 * time.Second}
	}
	endpoint := strings.TrimRight(baseURL, "/") + "/v1/models"
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, err
	}
	response, err := client.Do(request)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", endpoint, err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(response.Body, 512))
		return nil, fmt.Errorf("read %s: %s: %s", endpoint, response.Status, strings.TrimSpace(string(body)))
	}
	var payload struct {
		Data []remoteModel `json:"data"`
	}
	if err := json.NewDecoder(response.Body).Decode(&payload); err != nil {
		return nil, fmt.Errorf("decode %s: %w", endpoint, err)
	}
	if len(payload.Data) == 0 {
		return nil, fmt.Errorf("%s returned no models", endpoint)
	}
	return payload.Data, nil
}

// GenerateOptions is one generation run.
type GenerateOptions struct {
	SourceURL   string
	Overrides   overrides
	OverridesAt string
	// DeclaredWindows is what the patch on disk already declares, keyed
	// "<provider>/<model>". A regeneration never raises one of these.
	DeclaredWindows map[string]int
	// Shell prefixes every generated provider id. Empty means DefaultShell.
	Shell string
}

// effortNames is the display name for an effort id. The listing gives ids only;
// the picker shows names.
var effortOrder = []string{"low", "medium", "high", "xhigh", "max"}

func effortName(id string) string {
	switch id {
	case "low":
		return "Low"
	case "medium":
		return "Medium"
	case "high":
		return "High"
	case "xhigh":
		return "Xhigh"
	case "max":
		return "Max"
	}
	if id == "" {
		return ""
	}
	return strings.ToUpper(id[:1]) + id[1:]
}

func sortedEfforts(ids []string) []string {
	seen := map[string]bool{}
	out := make([]string, 0, len(ids))
	for _, id := range ids {
		if id == "" || seen[id] {
			continue
		}
		seen[id] = true
		out = append(out, id)
	}
	sort.Slice(out, func(i, j int) bool {
		return effortRank(out[i]) < effortRank(out[j])
	})
	return out
}

func effortRank(id string) int {
	for index, known := range effortOrder {
		if id == known {
			return index
		}
	}
	return len(effortOrder)
}

// Generate renders the patch for one listing.
func Generate(models []remoteModel, opts GenerateOptions) ([]byte, error) {
	if len(models) == 0 {
		return nil, fmt.Errorf("no models to write")
	}
	cap := opts.Overrides.Cap
	if cap <= 0 {
		cap = DefaultWindowCap
	}
	baseURL := strings.TrimSpace(opts.Overrides.BaseURL)
	if baseURL == "" {
		source := strings.TrimRight(opts.SourceURL, "/")
		baseURL = source + "/v1"
	}
	apiKey := strings.TrimSpace(opts.Overrides.APIKey)
	if apiKey == "" {
		apiKey = "local-proxy"
	}
	shell := resolveShell(opts.Shell)

	// Group by provider, ignoring a model with no owner: the patch keys
	// providers by name and an unnamed one cannot be selected.
	byProvider := map[string][]remoteModel{}
	for _, model := range models {
		owner := strings.TrimSpace(model.OwnedBy)
		if owner == "" || strings.TrimSpace(model.ID) == "" {
			continue
		}
		byProvider[owner] = append(byProvider[owner], model)
	}
	if len(byProvider) == 0 {
		return nil, fmt.Errorf("no model declared an owned_by provider")
	}
	providers := make([]string, 0, len(byProvider))
	for id := range byProvider {
		providers = append(providers, id)
	}
	sort.Strings(providers)

	var out strings.Builder
	fmt.Fprintf(&out, "# Generated by `dsh-go models sync` from %s/v1/models.\n", strings.TrimRight(opts.SourceURL, "/"))
	fmt.Fprintf(&out, "# %d providers, %d models. Do not edit by hand: edit %s and re-run.\n",
		len(providers), len(models), filepathBaseOr(opts.OverridesAt, DefaultOverridesName))
	out.WriteString("#\n")
	out.WriteString("# contextWindow is the number compaction sizes itself against, so it is not\n")
	out.WriteString("# copied from the listing: a route can advertise far more than it accepts.\n")
	fmt.Fprintf(&out, "# Cap: %d. A route that advertises less keeps its own value.\n", cap)

	out.WriteString("- id: llm-pi-ai\n  config:\n    providers:\n")
	for _, providerID := range providers {
		list := byProvider[providerID]
		sort.Slice(list, func(i, j int) bool { return list[i].ID < list[j].ID })
		providerOverride := opts.Overrides.Providers[providerID]
		// The route id carries the shell, the way DSH names a grouped gateway's
		// routes: `{shell}-{owned_by}`. The listing's own name for the upstream
		// is what a reader recognizes, so it is the display name -- repeating
		// "(llm-proxy)" there would only restate the id.
		routeID := shell + "-" + providerID

		displayName := strings.TrimSpace(providerOverride.DisplayName)
		if displayName == "" {
			displayName = providerID
		}
		api := strings.TrimSpace(providerOverride.API)
		if api == "" {
			api = "openai-chat"
		}
		reasoning := strings.TrimSpace(providerOverride.Reasoning)
		if reasoning == "" {
			reasoning = majorityDefaultEffort(list)
		}

		fmt.Fprintf(&out, "      %s:\n", routeID)
		fmt.Fprintf(&out, "        displayName: %s\n", yamlScalar(displayName))
		if providerOverride.Reason != "" {
			fmt.Fprintf(&out, "        # %s\n", providerOverride.Reason)
		}
		fmt.Fprintf(&out, "        api: %s\n", api)
		fmt.Fprintf(&out, "        baseURL: %s\n", yamlScalar(baseURL))
		fmt.Fprintf(&out, "        apiKey: %s\n", yamlScalar(apiKey))
		if reasoning != "" {
			fmt.Fprintf(&out, "        reasoning: %s\n", reasoning)
		}
		out.WriteString("        models:\n")

		for _, model := range list {
			key := routeID + "/" + model.ID
			modelOverride := opts.Overrides.Models[key]

			// Keyed by the listing's provider name, not the route id: the patch
			// being replaced may predate the shell prefix, and a miss here would
			// let a migration sync raise a window it was supposed to inherit.
			window, note := windowFor(model, modelOverride, cap, opts.DeclaredWindows[providerID+"/"+model.ID])
			maxTokens := model.MaxTokens
			if modelOverride.MaxTokens > 0 {
				maxTokens = modelOverride.MaxTokens
			}
			name := strings.TrimSpace(model.DisplayName)
			if name == "" {
				name = model.ID
			}

			fmt.Fprintf(&out, "          - id: %s\n", yamlScalar(model.ID))
			fmt.Fprintf(&out, "            name: %s\n", yamlScalar(name))
			if note != "" {
				fmt.Fprintf(&out, "            # %s\n", note)
			}
			if window > 0 {
				fmt.Fprintf(&out, "            contextWindow: %d\n", window)
			}
			if maxTokens > 0 {
				fmt.Fprintf(&out, "            maxTokens: %d\n", maxTokens)
			}
			efforts := sortedEfforts(model.Reasoning.Efforts)
			if len(efforts) > 0 {
				out.WriteString("            reasoningEfforts:\n")
				for _, effort := range efforts {
					fmt.Fprintf(&out, "              %s: %s\n", effort, effortName(effort))
				}
			}
		}
	}

	defaultProvider, defaultModel := resolveDefault(opts.Overrides, providers, byProvider, shell)
	if defaultProvider != "" && defaultModel != "" {
		fmt.Fprintf(&out, "- id: agent-default-model\n  config:\n    provider: %s\n    model: %s\n",
			yamlScalar(defaultProvider), yamlScalar(defaultModel))
	}
	return []byte(out.String()), nil
}

// windowFor decides the declared window and the comment that explains it.
//
// The rule is: an override wins; otherwise the advertised value is capped. A
// route that advertises nothing gets the cap, because the catalog needs some
// number and dsh-go's own assumption for an undeclared window is exactly this.
func windowFor(model remoteModel, modelOverride override, cap, declared int) (int, string) {
	advertised := model.ContextWindow
	advertisedText := "none"
	if advertised > 0 {
		advertisedText = strconv.Itoa(advertised)
	}
	if modelOverride.ContextWindow > 0 {
		note := fmt.Sprintf("advertised: %s; applied: %d", advertisedText, modelOverride.ContextWindow)
		if modelOverride.Reason != "" {
			note += " (" + modelOverride.Reason + ")"
		}
		return modelOverride.ContextWindow, note
	}
	// A value the patch already declares is never raised by a regeneration.
	// The number is what compaction sizes itself against, and it was chosen
	// against measurements (see the opencode entry: 30000, after a 203k request
	// was rejected). Leaving it to "someone remembers to write an override" is
	// how a sync silently turned 30000 into 128000.
	//
	// The note only mentions inheritance when inheritance actually decided
	// something. A file that already holds what the rule would write must keep
	// its wording, or every regeneration rewrites the same numbers with a
	// different comment and --check can never pass.
	if declared > 0 && declared != ruleWindow(model, cap) {
		return declared, fmt.Sprintf("advertised: %s; applied: %d (kept from the previous patch)", advertisedText, declared)
	}
	if advertised > 0 && advertised <= cap {
		return advertised, fmt.Sprintf("advertised: %d; applied: %d", advertised, advertised)
	}
	if advertised > cap {
		return cap, fmt.Sprintf("advertised: %d; applied: %d (capped; the route may accept less)", advertised, cap)
	}
	return cap, fmt.Sprintf("advertised: none; applied: %d (dsh-go's undeclared-window assumption)", cap)
}

// majorityDefaultEffort picks the effort most of a provider's models start on.
//
// The patch holds one effort per provider, while the listing reports one per
// model. Taking the majority keeps the common case right; a model that does not
// offer that effort keeps no default, which is what the catalog already does
// with an effort outside its list.
func majorityDefaultEffort(list []remoteModel) string {
	counts := map[string]int{}
	for _, model := range list {
		if model.Reasoning.Disabled {
			continue
		}
		effort := strings.ToLower(strings.TrimSpace(model.Reasoning.DefaultEffort))
		if effort != "" {
			counts[effort]++
		}
	}
	best, bestCount := "", 0
	for effort, count := range counts {
		if count > bestCount || (count == bestCount && effortRank(effort) < effortRank(best)) {
			best, bestCount = effort, count
		}
	}
	return best
}

func resolveDefault(value overrides, providers []string, byProvider map[string][]remoteModel, shell string) (string, string) {
	// An override may name the route with or without the shell prefix: the
	// prefix is this generator's business, and a hand-written file should not
	// have to know how routes are spelled.
	if value.Default != nil {
		provider := strings.TrimPrefix(strings.TrimSpace(value.Default.Provider), shell+"-")
		model := strings.TrimSpace(value.Default.Model)
		if provider != "" && model != "" {
			return shell + "-" + provider, model
		}
	}
	for _, provider := range providers {
		list := byProvider[provider]
		if len(list) == 0 {
			continue
		}
		sort.Slice(list, func(i, j int) bool { return list[i].ID < list[j].ID })
		return shell + "-" + provider, list[0].ID
	}
	return "", ""
}

// yamlScalar quotes a scalar only when a bare value would change its meaning.
//
// Quoting everything is not harmless: the patch is reviewed as a diff, and a
// file where a model id gains quotes has changed for no reason. YAML only needs
// them for a leading indicator, a colon-space, a hash after a space, control
// characters, or a value that would read as another type.
func yamlScalar(value string) string {
	if value == "" {
		return `""`
	}
	if value != strings.TrimSpace(value) {
		return strconv.Quote(value)
	}
	if strings.ContainsAny(value, "\n\t\r") || strings.Contains(value, ": ") || strings.Contains(value, " #") {
		return strconv.Quote(value)
	}
	if strings.ContainsAny(value[:1], "-?:,[]{}#&*!|>'\"%@`") {
		return strconv.Quote(value)
	}
	switch strings.ToLower(value) {
	case "true", "false", "yes", "no", "on", "off", "null", "~":
		return strconv.Quote(value)
	}
	if _, err := strconv.ParseFloat(value, 64); err == nil {
		return strconv.Quote(value)
	}
	return value
}

func filepathBaseOr(path, fallback string) string {
	if strings.TrimSpace(path) == "" {
		return fallback
	}
	index := strings.LastIndexAny(path, "/\\")
	if index < 0 {
		return path
	}
	return path[index+1:]
}

// SyncOptions is one `models sync` run.
type SyncOptions struct {
	SourceURL string
	OutPath   string
	// OverridesPath is read when it exists; its absence means defaults only.
	OverridesPath string
	// Check reports whether the file on disk already matches, without writing.
	Check bool
	// DryRun prints the generated patch without writing it.
	DryRun bool
	// Shell prefixes every generated route id. Empty means DefaultShell.
	Shell  string
	Client *http.Client
}

// SyncResult reports what a run produced.
type SyncResult struct {
	Changed   bool
	Providers int
	Models    int
	Bytes     []byte
	// Existing is the file that was on disk, when there was one.
	Existing []byte
}

// Sync fetches the listing, renders the patch and writes it unless asked to
// only check or dry-run.
func Sync(ctx context.Context, opts SyncOptions) (SyncResult, error) {
	if strings.TrimSpace(opts.SourceURL) == "" {
		opts.SourceURL = DefaultProxyURL
	}
	value, err := LoadOverrides(opts.OverridesPath)
	if err != nil {
		return SyncResult{}, err
	}
	models, err := FetchModels(ctx, opts.SourceURL, opts.Client)
	if err != nil {
		return SyncResult{}, err
	}
	rendered, err := Generate(models, GenerateOptions{
		SourceURL:       opts.SourceURL,
		Overrides:       value,
		OverridesAt:     opts.OverridesPath,
		Shell:           opts.Shell,
		DeclaredWindows: declaredWindows(opts.OutPath, resolveShell(opts.Shell)),
	})
	if err != nil {
		return SyncResult{}, err
	}
	existing, readErr := os.ReadFile(opts.OutPath)
	if readErr != nil && !os.IsNotExist(readErr) {
		return SyncResult{}, readErr
	}
	providers := map[string]bool{}
	for _, model := range models {
		if owner := strings.TrimSpace(model.OwnedBy); owner != "" {
			providers[owner] = true
		}
	}
	result := SyncResult{
		Changed:   !bytesEqual(existing, rendered),
		Providers: len(providers),
		Models:    len(models),
		Bytes:     rendered,
		Existing:  existing,
	}
	if opts.Check || opts.DryRun {
		return result, nil
	}
	if err := os.MkdirAll(filepathDir(opts.OutPath), 0o755); err != nil {
		return SyncResult{}, err
	}
	if err := os.WriteFile(opts.OutPath, rendered, 0o644); err != nil {
		return SyncResult{}, err
	}
	return result, nil
}

func bytesEqual(a, b []byte) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func filepathDir(path string) string {
	index := strings.LastIndexAny(path, "/\\")
	if index <= 0 {
		return "."
	}
	return path[:index]
}

// declaredWindows reads the windows the patch on disk already declares.
//
// A missing or unreadable patch is not an error: it means there is nothing to
// preserve, and the first generation is exactly when there is not.
// Keys are the listing's own provider name, with any shell prefix removed, so a
// patch written before the prefix existed still matches what the listing calls
// the same upstream.
func declaredWindows(path, shell string) map[string]int {
	catalog, err := LoadPatch(path)
	if err != nil || catalog == nil {
		return nil
	}
	out := map[string]int{}
	for _, provider := range catalog.Providers {
		bare := strings.TrimPrefix(provider.ID, shell+"-")
		for _, model := range provider.Models {
			if model.ContextWindow > 0 {
				out[bare+"/"+model.ID] = model.ContextWindow
			}
		}
	}
	return out
}

// ruleWindow is the window the rules would choose with nothing carried over.
func ruleWindow(model remoteModel, cap int) int {
	if model.ContextWindow > 0 && model.ContextWindow <= cap {
		return model.ContextWindow
	}
	return cap
}

// resolveShell returns the route prefix for a run.
func resolveShell(value string) string {
	if shell := strings.TrimSpace(value); shell != "" {
		return shell
	}
	return DefaultShell
}
