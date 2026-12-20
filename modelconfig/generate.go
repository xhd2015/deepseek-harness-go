package modelconfig

// This file generates the cordis patch that LoadPatch reads.
//
// Why a snapshot at all, now that the server discovers routes at runtime: the
// proxy publishes every route it serves (GET /v1/models, with owned_by, protocol,
// context_window, max_tokens and reasoning efforts), and a runtime probe answers
// with all of them. What a probe cannot do is answer before it has run, or while
// the gateway is down. The file covers exactly those two spans. Writing it by
// hand is also how this machine ended up declaring two of the proxy's seven
// providers — every other route was unreachable and a stale selection looked
// like a backend bug.
//
// What this generator is, after the runtime listing landed: a snapshot. The
// server discovers routes at runtime (modelconfig/live.go, host/live.go) and the
// patch is the floor it serves before the first probe answers and whenever the
// gateway is unreachable. `--check` therefore stays a CI gate on the snapshot's
// agreeing with the listing, not a statement that the listing is the only truth.
//
// Two things the generator deliberately does NOT take from the listing:
//
//   - protocol. The listing says openai-responses for the opencode routes while
//     the snapshot in use says openai-chat, and sessions on it work. Overrides
//     decide here; the runtime route follows the listing and is proven by a real
//     prompt (see docs/models-sync.md).
//   - context_window, in the sense of bounding it. The advertised value is
//     copied verbatim, the way DSH's capacity() reads it, and an override is the
//     only thing that may contradict the listing.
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
	"net/url"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/xhd2015/deepseek-harness-go/llm"
)

// DefaultProxyURL is where llm-proxy serves its aggregate catalog.
const DefaultProxyURL = "http://127.0.0.1:8890"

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
	BaseURL   string              `yaml:"baseURL"`
	APIKey    string              `yaml:"apiKey"`
	Providers map[string]override `yaml:"providers"`
	// Models is keyed "<provider>/<model id>".
	Models map[string]override `yaml:"models"`
	// Default is the agent-default-model entry; absent keeps the first provider
	// and its first model, in sorted order.
	Default *defaultOverride `yaml:"agentDefault"`
}

// defaultOverride is the agent-default-model half of the hand-written file.
type defaultOverride struct {
	Provider string `yaml:"provider"`
	Model    string `yaml:"model"`
	// ReasoningEffort is the level a new session starts on, DSH's
	// `agent-default-model` field of the same name. It was missing here, so a
	// deployment whose DSH profile names `high` started every dsh-go session on
	// the model's own default instead — the same model, two harnesses, two
	// different levels, and nothing on either side said so.
	ReasoningEffort string `yaml:"reasoningEffort"`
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

// OverrideLayer is the hand-written override file in the shape the runtime
// listing needs.
//
// It is the same file `models sync` reads (`cordis.overrides.yml`, beside the
// patch). The generator applies it once, when it writes the snapshot; the
// runtime has to apply it again on every probe, because a successful listing
// replaces the whole provider it names — the snapshot's numbers go with it.
type OverrideLayer struct {
	BaseURL   string
	APIKey    string
	Providers map[string]override
	Models    map[string]override
}

// LoadOverrideLayer reads the override file for the runtime listing.
//
// A missing file yields an empty layer rather than an error: an operator who
// never wrote one gets the listing and the built-in defaults.
func LoadOverrideLayer(path string) (OverrideLayer, error) {
	value, err := LoadOverrides(path)
	if err != nil {
		return OverrideLayer{}, err
	}
	return OverrideLayer{
		BaseURL:   strings.TrimSpace(value.BaseURL),
		APIKey:    strings.TrimSpace(value.APIKey),
		Providers: value.Providers,
		Models:    value.Models,
	}, nil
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
	// InputModalities is what the endpoint accepts. It was read by the patch
	// loader and by the runtime listing but never written by this generator, so a
	// hand-edited modality survived until the next `models sync` erased it — and a
	// text-only route kept being offered images it cannot take.
	InputModalities []string `json:"input_modalities"`
}

// FetchModels reads the proxy's aggregate listing.
//
// `agentRunner` narrows the answer to one client's variants, the same query the
// runtime probe sends (modelconfig/live.go). Passing it here keeps the snapshot
// describing the same route set the server will serve; without it the snapshot
// carries `-from-codex` and `-from-grok` variants this client never selects.
func FetchModels(ctx context.Context, baseURL, agentRunner string, client *http.Client) ([]remoteModel, error) {
	if client == nil {
		client = &http.Client{Timeout: 20 * time.Second}
	}
	endpoint := strings.TrimRight(baseURL, "/") + "/v1/models"
	if runner := strings.TrimSpace(agentRunner); runner != "" {
		endpoint += "?agent-runner=" + url.QueryEscape(runner)
	}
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
	out.WriteString("# contextWindow is the listing's own value, verbatim, the way DSH reads it\n")
	out.WriteString("# (packages/llm/llm-pi-ai/src/live-catalog.ts capacity() takes the first\n")
	out.WriteString("# positive number and does not bound it). A model that advertises none gets no\n")
	out.WriteString("# line, and compaction falls back to the catalog default window.\n")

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
		// One route per owned_by, whatever wires its models speak. The route's
		// `api:` is the default its silent models inherit; each model writes its
		// own below, so a gateway serving an Anthropic-shaped route beside an
		// OpenAI Responses route stays one provider -- the truth about the
		// upstream, not a second id invented for a data model.
		api, apiNote := providerProtocol(list, providerOverride)
		reasoning := strings.TrimSpace(providerOverride.Reasoning)
		if reasoning == "" {
			reasoning = majorityDefaultEffort(list)
		}

		fmt.Fprintf(&out, "      %s:\n", routeID)
		fmt.Fprintf(&out, "        displayName: %s\n", yamlScalar(displayName))
		if providerOverride.Reason != "" {
			fmt.Fprintf(&out, "        # %s\n", providerOverride.Reason)
		}
		if apiNote != "" {
			fmt.Fprintf(&out, "        # %s\n", apiNote)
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
			window, note := windowFor(model, modelOverride)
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
			// Written for every model rather than only for the ones that disagree
			// with the route: the file is generated, and "read this model's line and
			// you know its wire" is worth 136 lines that never drift. Leaving it off
			// the majority would make each model's protocol depend on a recount of
			// the listing, so a probe that dropped one row could move a model from
			// one wire to another without a line of the patch changing.
			if modelAPI := modelProtocol(model, providerOverride, api); modelAPI != "" {
				fmt.Fprintf(&out, "            api: %s\n", modelAPI)
			}
			if note != "" {
				fmt.Fprintf(&out, "            # %s\n", note)
			}
			if window > 0 {
				fmt.Fprintf(&out, "            contextWindow: %d\n", window)
			}
			if maxTokens > 0 {
				fmt.Fprintf(&out, "            maxTokens: %d\n", maxTokens)
			}
			// Written whenever the listing states it, so a route that accepts only
			// text stops being offered images. A listing that says nothing leaves
			// the line out, which the loader reads as "undeclared" and treats as
			// capable — the same split DSH draws between its static default
			// (`['text']`) and a live row's `['text','image']`.
			if modalities := model.Modalities(); len(modalities) > 0 {
				out.WriteString("            inputModalities:\n")
				for _, modality := range modalities {
					fmt.Fprintf(&out, "              - %s\n", yamlScalar(modality))
				}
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
		fmt.Fprintf(&out, "- id: agent-default-model\n  config:\n    provider: %s\n    model: %s",
			yamlScalar(defaultProvider), yamlScalar(defaultModel))
		if effort := defaultReasoningEffort(opts.Overrides, byProvider, defaultProvider, defaultModel, shell); effort != "" {
			fmt.Fprintf(&out, "\n    reasoningEffort: %s", yamlScalar(effort))
		}
		out.WriteString("\n")
	}
	return []byte(out.String()), nil
}

// defaultReasoningEffort is the level a new session starts on.
//
// An explicit `agentDefault.reasoningEffort` wins. Absent one, the model's
// majority effort is written out, which is the same level the route would apply
// anyway — writing it makes the choice visible in the snapshot instead of living
// only in the generator's head, and it is what lets a reader compare the two
// harnesses' defaults without running either.
func defaultReasoningEffort(value overrides, byProvider map[string][]remoteModel, providerID, modelID, shell string) string {
	if value.Default != nil {
		if effort := normalizeEffort(value.Default.ReasoningEffort); effort != "" {
			return effort
		}
	}
	owner := strings.TrimPrefix(providerID, shell+"-")
	for _, model := range byProvider[owner] {
		if model.ID != modelID {
			continue
		}
		for _, effort := range sortedEfforts(model.Reasoning.Efforts) {
			if effort == strings.ToLower(strings.TrimSpace(model.Reasoning.DefaultEffort)) {
				return effort
			}
		}
	}
	return ""
}

// windowFor decides the declared window and the comment that explains it.
//
// The rule is DSH's: an override wins, otherwise the advertised value is used
// verbatim. capacity() in packages/llm/llm-pi-ai/src/live-catalog.ts takes the
// first positive number and does not bound it, so a route that advertises a
// megatoken is recorded as one.
//
// A model that advertises nothing gets no window rather than an invented one.
// Compaction then falls back to the catalog default window, the nearest thing to
// DSH's behavior: DSH refuses a model without a window when compaction is
// configured, instead of guessing one.
func windowFor(model remoteModel, modelOverride override) (int, string) {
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
	if advertised > 0 {
		return advertised, fmt.Sprintf("advertised: %d; applied: %d", advertised, advertised)
	}
	return 0, "advertised: none; no window declared, compaction uses the catalog default"
}

// providerProtocol decides the wire one generated route declares as its default.
//
// The order is DSH's, and it is the reverse of what this generator used to do:
//
//	an override, then the listing, then openai-responses.
//
// The old order put `openai-chat` ahead of the listing, which meant every route
// the listing described correctly still needed a hand-written override to avoid
// being generated on the wrong wire. Five of this deployment's seven providers
// carried one for exactly that reason, and an empty override file generated seven
// routes where five answered 404. Reading the listing first makes those overrides
// redundant instead of load-bearing.
//
// An override still wins: the routes this deployment has proven on another wire
// are a measurement, not a translation, and the snapshot has to record one.
//
// `openai-responses` is the fallback because that is DSH's
// (`?? 'openai-responses'` in live-catalog.ts): a gateway that left protocols
// unlabelled is the Responses-speaking one, and defaulting to chat would be a
// guess in the other direction.
//
// This is the route's default, not a constraint on its models: each model writes
// its own `api:` beside its id, and a group whose rows disagree is generated like
// any other. Refusing it here is what once made a gateway serving 45 models
// produce no route at all.
//
// The second return carries a comment line: which value won, and why it is not
// the listing's. A reviewer asking "did the listing move or did someone pin this"
// finds the answer in the file instead of in a commit.
func providerProtocol(list []remoteModel, providerOverride override) (string, string) {
	advertised, mixed := listingProtocol(list)
	advertisedText := "none"
	if mixed {
		advertisedText = "mixed"
	} else if advertised != "" {
		advertisedText = advertised
	}
	if override := strings.TrimSpace(providerOverride.API); override != "" {
		normalized := normalizeProtocol(override)
		if normalized == "" {
			// A hand-written value the encoder cannot speak is a configuration
			// mistake; writing it through would produce a route that nothing can
			// call.
			return llm.ProtocolOpenAIResponses, fmt.Sprintf("api %q is not a protocol this build speaks; applied: openai-responses", override)
		}
		if normalized != advertised {
			return normalized, fmt.Sprintf("advertised: %s; applied: %s (override)", advertisedText, normalized)
		}
		return normalized, fmt.Sprintf("advertised: %s; applied: %s", advertisedText, normalized)
	}
	dominant := dominantListingProtocol(list)
	if advertised != "" && !mixed {
		return advertised, ""
	}
	if mixed {
		return dominant, fmt.Sprintf("advertised: %s; this route's default: %s (each model writes its own api)", advertisedText, dominant)
	}
	return dominant, "advertised: none; applied: openai-responses (DSH's fallback)"
}

// modelProtocol is the wire one generated model line declares: the override, then
// the listing's, then the route default.
//
// Written on every model so the file states each model's wire where a reader
// looks for it. The alternative — omitting the models that agree with the route —
// makes a model's protocol depend on a recount of its siblings, so a probe that
// dropped one row could move a model to another wire with no line of the patch
// changing.
func modelProtocol(model remoteModel, providerOverride override, routeDefault string) string {
	if modelOverride := providerOverride; strings.TrimSpace(modelOverride.API) != "" {
		if normalized := normalizeProtocol(modelOverride.API); normalized != "" {
			return normalized
		}
	}
	if normalized := normalizeProtocol(model.Protocol); normalized != "" {
		return normalized
	}
	return routeDefault
}

// listingProtocol is the one wire a provider's rows agree on, or empty when they
// disagree. It decides the comment the generated route carries, not whether the
// route is written.
//
// A row that names no protocol has no opinion and does not count as disagreement,
// which is DSH's rule: it filters the set to the rows that do name one. An
// unsupported wire is reported and treated as no opinion, because the alternative
// is generating a route that cannot answer.
func listingProtocol(list []remoteModel) (string, bool) {
	protocol := ""
	for _, model := range list {
		raw := strings.TrimSpace(model.Protocol)
		if raw == "" {
			continue
		}
		current := normalizeProtocol(raw)
		if current == "" {
			continue
		}
		if protocol == "" {
			protocol = current
			continue
		}
		if current != protocol {
			return "", true
		}
	}
	return protocol, false
}

// dominantListingProtocol is the wire most of a provider's rows name: the route's
// default for the models that name none, and DSH's fallback when none does.
//
// It replaces the "one wire or nothing" answer, which refused to describe a
// gateway that serves two. Ties break on the protocol name so a listing that
// reorders its rows does not reorder the patch.
func dominantListingProtocol(list []remoteModel) string {
	counts := make(map[string]int, 3)
	for _, model := range list {
		if current := normalizeProtocol(model.Protocol); current != "" {
			counts[current]++
		}
	}
	if len(counts) == 0 {
		return llm.ProtocolOpenAIResponses
	}
	best, bestCount := "", -1
	for protocol, count := range counts {
		if count > bestCount || (count == bestCount && protocol < best) {
			best, bestCount = protocol, count
		}
	}
	return best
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
	Shell string
	// AgentRunner narrows the listing to one client's variants, the query the
	// runtime probe sends. Empty lists every variant.
	AgentRunner string
	Client      *http.Client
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
	models, err := FetchModels(ctx, opts.SourceURL, opts.AgentRunner, opts.Client)
	if err != nil {
		return SyncResult{}, err
	}
	rendered, err := Generate(models, GenerateOptions{
		SourceURL:   opts.SourceURL,
		Overrides:   value,
		OverridesAt: opts.OverridesPath,
		Shell:       opts.Shell,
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

// resolveShell returns the route prefix for a run.
func resolveShell(value string) string {
	if shell := strings.TrimSpace(value); shell != "" {
		return shell
	}
	return DefaultShell
}

// Modalities is the declared set of input modalities, filtered to what the
// encoder can actually send.
//
// The filter mirrors the runtime listing's: a gateway that names a modality this
// build cannot carry (audio, video) must not make the route claim it. An empty
// result means the listing said nothing usable, and the model keeps the loader's
// "undeclared" treatment rather than an invented list.
func (m remoteModel) Modalities() []string {
	out := make([]string, 0, len(m.InputModalities))
	seen := make(map[string]bool, len(m.InputModalities))
	for _, raw := range m.InputModalities {
		switch strings.ToLower(strings.TrimSpace(raw)) {
		case "text":
			if !seen["text"] {
				seen["text"] = true
				out = append(out, "text")
			}
		case "image":
			if !seen["image"] {
				seen["image"] = true
				out = append(out, "image")
			}
		}
	}
	return out
}
