// Runtime model listing, the Go half of DSH's `--model-listing-dynamic`.
//
// DSH discovers a gateway's routes at runtime (packages/llm/llm-pi-ai/src/
// live-catalog.ts): it fetches `GET {origin}/v1/models`, splits the rows by
// `owned_by` into `{shell}-{owned_by}` providers, refreshes them in the
// background, and keeps the last successful answer when a probe fails. dsh-go
// used to do this only offline, in `models sync`, so every difference between
// the listing and the deployment had to be hand-encoded in the generated patch —
// and a hand-encoded number was invisible to the listing that produced it.
//
// The merge rule is DSH's and only DSH's: providers read from the patch stay
// served, a successful listing overlays the providers whose ids it names, a
// failed probe keeps the previous overlay, and a listing that answers with no
// rows clears its own overlay. There is no third "fall back to the file" branch:
// the patch is already the static layer, and it never stopped being served.
package modelconfig

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/xhd2015/deepseek-harness-go/llm"
)

// Defaults DSH ships for a live shell.
//
// The first-load wait bounds one probe rather than the boot: the server starts
// answering immediately and only a request that needs a route waits.
const (
	DefaultLiveTimeoutMs = 30_000
	// DefaultLiveMaxAgeMs matches DSH's DEFAULT_MODELS_MAX_AGE_MS
	// (packages/llm/llm-pi-ai/src/live-catalog.ts: 3_600_000). This build used
	// thirty minutes, so the same gateway was re-probed twice as often here as
	// under DSH with nothing gained: the listing changes when the deployment
	// changes it, not on a half-hour boundary.
	DefaultLiveMaxAgeMs = 3_600_000

	// DefaultLiveRetryMs is the first retry delay after a probe fails before
	// its shell has ever succeeded. DSH reschedules a background probe at
	// max-age whether it succeeded or not, which leaves a gateway that was not
	// up yet unlisted until max-age (an hour by default). A shell that has
	// never produced a listing retries on this shorter budget, doubling up to
	// DefaultLiveRetryMaxMs, until its first success; once a shell has
	// succeeded, its failures keep the last-known-good overlay and wait
	// max-age as DSH does.
	DefaultLiveRetryMs = 1_000
	// DefaultLiveRetryMaxMs caps the first-success retry backoff.
	DefaultLiveRetryMaxMs = 30_000

	// DefaultLiveAgentRunner narrows a gateway that serves one upstream model per
	// client variant. llm-proxy keeps a `-from-codex`, `-from-grok` and
	// `-from-dsh` variant of several routes, and DSH asks for its own.
	DefaultLiveAgentRunner = "dsh"

	// livePlaceholderCredential is what DSH sends for a launcher-derived `keyEnv`
	// that resolves to nothing (packages/llm/llm-pi-ai/src/index.ts
	// LIVE_CATALOG_CREDENTIAL). A gateway that ignores client credentials never
	// reads it; one that authenticates answers 401 instead of silently picking up
	// an unrelated ambient key such as OPENAI_API_KEY.
	livePlaceholderCredential = "dsh-live-listing"
)

// LiveSpec is one `--model-listing-dynamic` shell before the probe settings and
// the override layer are attached.
type LiveSpec struct {
	ID               string
	BaseURL          string
	GroupByProviders bool
	APIKeyEnv        string
	// AuthHeader is how the synthesised routes present their credential. The routes a gateway lists
	// are its own; an Anthropic-shaped body sent back to an OpenAI-style gateway must still carry a
	// bearer token, and only the profile knows that.
	AuthHeader  string
	AgentRunner string
}

// ParseLiveSpecs reads `id=url[,groupByProviders=true|false][,keyEnv=ENV][,agent-runner=NAME]`
// tokens, the same grammar DSH's launcher accepts.
//
// The suffix defaults are the flag's, not the profile's: an explicit
// `groupByProviders=true` is what makes a grouped gateway produce
// `{shell}-{owned_by}` route ids, and a shell that omitted it would name one
// provider `llm-proxy` and orphan every session that selected a grouped id.
func ParseLiveSpecs(tokens []string) ([]LiveSpec, error) {
	specs := make([]LiveSpec, 0, len(tokens))
	seen := make(map[string]bool, len(tokens))
	for _, raw := range tokens {
		spec, err := parseLiveSpec(raw)
		if err != nil {
			return nil, err
		}
		if seen[spec.ID] {
			return nil, fmt.Errorf("duplicate id %q", spec.ID)
		}
		seen[spec.ID] = true
		specs = append(specs, spec)
	}
	return specs, nil
}

func parseLiveSpec(raw string) (LiveSpec, error) {
	trimmed := strings.TrimSpace(raw)
	eq := strings.Index(trimmed, "=")
	if eq <= 0 {
		return LiveSpec{}, fmt.Errorf("needs id=url")
	}
	spec := LiveSpec{ID: strings.TrimSpace(trimmed[:eq])}
	if spec.ID == "" {
		return LiveSpec{}, fmt.Errorf("needs id=url")
	}
	rest := trimmed[eq+1:]
	// Suffixes are peeled from the right so a URL containing a comma-free path
	// still parses; DSH's parser does the same.
	grouped := false
	for {
		lower := strings.ToLower(rest)
		switch {
		case strings.HasSuffix(lower, ",groupbyproviders=true"):
			grouped = true
			rest = rest[:len(rest)-len(",groupByProviders=true")]
			continue
		case strings.HasSuffix(lower, ",groupbyproviders=false"):
			rest = rest[:len(rest)-len(",groupByProviders=false")]
			continue
		}
		if value, ok := trimSuffixOption(rest, ",keyEnv="); ok {
			spec.APIKeyEnv = strings.TrimSpace(value.value)
			rest = value.rest
			if spec.APIKeyEnv == "" {
				return LiveSpec{}, fmt.Errorf("keyEnv needs a value")
			}
			continue
		}
		if value, ok := trimSuffixOption(rest, ",agent-runner="); ok {
			spec.AgentRunner = strings.TrimSpace(value.value)
			rest = value.rest
			if spec.AgentRunner == "" {
				return LiveSpec{}, fmt.Errorf("agent-runner needs a value")
			}
			if !validRunnerName(spec.AgentRunner) {
				return LiveSpec{}, fmt.Errorf("agent-runner %q must match [A-Za-z0-9._-]+", spec.AgentRunner)
			}
			continue
		}
		break
	}
	if !grouped && !strings.Contains(strings.ToLower(trimmed), ",groupbyproviders=") {
		// The flag's own default. Only an explicit `false` turns grouping off.
		grouped = true
	}
	spec.GroupByProviders = grouped
	spec.BaseURL = strings.TrimSpace(rest)
	if spec.BaseURL == "" {
		return LiveSpec{}, fmt.Errorf("needs id=url")
	}
	lower := strings.ToLower(spec.BaseURL)
	if !strings.HasPrefix(lower, "http://") && !strings.HasPrefix(lower, "https://") {
		return LiveSpec{}, fmt.Errorf("invalid url %s: put options after the url as comma suffixes: groupByProviders, keyEnv, agent-runner", spec.BaseURL)
	}
	if strings.ContainsAny(spec.BaseURL, "?#") {
		return LiveSpec{}, fmt.Errorf("invalid url %s: put options after the url as comma suffixes: groupByProviders, keyEnv, agent-runner", spec.BaseURL)
	}
	return spec, nil
}

type trimmedOption struct {
	value string
	rest  string
}

// trimSuffixOption peels one `,name=value` suffix off the right edge.
func trimSuffixOption(raw, prefix string) (trimmedOption, bool) {
	lowerRaw := strings.ToLower(raw)
	lowerPrefix := strings.ToLower(prefix)
	index := strings.LastIndex(lowerRaw, lowerPrefix)
	if index < 0 || (index+len(prefix) >= len(raw)) {
		return trimmedOption{}, false
	}
	value := raw[index+len(prefix):]
	if strings.Contains(value, ",") {
		return trimmedOption{}, false
	}
	return trimmedOption{value: value, rest: raw[:index]}, true
}

func validRunnerName(value string) bool {
	for _, char := range value {
		switch {
		case char >= 'a' && char <= 'z',
			char >= 'A' && char <= 'Z',
			char >= '0' && char <= '9',
			char == '.', char == '_', char == '-':
		default:
			return false
		}
	}
	return value != ""
}

// LiveShell is one probe source with everything a synthesis needs.
type LiveShell struct {
	LiveSpec
	DisplayName string
	// APIKey is the credential from the hand-written override file, when the
	// shell names no `keyEnv` of its own.
	APIKey string
	// TimeoutMs bounds one probe. MaxAgeMs is how long a success is reused before
	// the background refresh runs again.
	TimeoutMs int
	MaxAgeMs  int
	// RetryMs is the first retry delay for a probe of a shell that has not
	// succeeded yet. Zero uses DefaultLiveRetryMs; MaxAgeMs <= 0 still disables
	// every background probe, retries included.
	RetryMs int
	// DefaultContextWindow and DefaultMaxTokens size a model that declares
	// neither, at synthesis time.
	DefaultContextWindow int
	DefaultMaxTokens     int
	// ProviderOverrides is keyed by `owned_by`; ModelOverrides is keyed by route
	// id, then `owned_by`/id, then the bare listing id.
	ProviderOverrides map[string]override
	ModelOverrides    map[string]override
}

// LiveRow is one listing row after the aliases are folded.
type LiveRow struct {
	ID            string
	Name          string
	OwnedBy       string
	Protocol      string
	ContextWindow int
	MaxTokens     int
	Input         []string
	Efforts       []string
	// ReasoningDisabled carries `reasoning.disabled: true`, which declares the
	// model runs without a thinking ladder.
	ReasoningDisabled bool
}

// ListingFetchError reports a probe that produced no rows.
type ListingFetchError struct {
	URL    string
	Status int
	Detail string
}

func (e *ListingFetchError) Error() string {
	if e.Status >= 400 && e.Status < 500 {
		return fmt.Sprintf("%s answered %d%s", e.URL, e.Status,
			"; the gateway rejected the credential, so supply one with ,keyEnv=NAME or apiKeyEnv")
	}
	return fmt.Sprintf("%s: %s", e.URL, e.Detail)
}

// ListingOrigin strips a trailing slash and one trailing `/v1`, so an OpenAI-style
// base and a bare origin reach the same `/v1/models`.
func ListingOrigin(baseURL string) string {
	trimmed := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if len(trimmed) >= 3 && strings.EqualFold(trimmed[len(trimmed)-3:], "/v1") {
		trimmed = trimmed[:len(trimmed)-3]
	}
	return trimmed
}

// RequestBaseURLForProtocol is the prefix a request is built on: every protocol
// posts under `/v1`.
//
// This deliberately differs from DSH's function of the same name, which returns
// the bare origin for anthropic-messages
// (packages/llm/llm-pi-ai/src/live-catalog.ts:113). DSH can afford that because
// the Anthropic SDK it drives appends the whole `/v1/messages`
// (@anthropic-ai/sdk resources/messages/messages.js: `post('/v1/messages')`).
// This encoder appends only `/messages` (llm/stream.go:71), so copying DSH's
// baseURL without copying the SDK's path convention produced
// `http://gateway/messages` — a path the gateway does not route, answered with
// Go's bare `404 page not found`.
//
// The failure was invisible from the gateway's logs: an unrouted path never
// reaches it, so the proxy log showed only the traffic that worked while every
// anthropic turn failed. It also only appeared after the runtime listing replaced
// the static patch, because the generated snapshot already writes
// `baseURL: .../v1` for those same routes — which is why they worked before.
//
// Do not "restore parity" here without also changing llm/stream.go's path table.
func RequestBaseURLForProtocol(origin, protocol string) string {
	return strings.TrimRight(origin, "/") + "/v1"
}

// LiveListingURL is the endpoint one probe reads.
func LiveListingURL(shell LiveShell) string {
	url := ListingOrigin(shell.BaseURL) + "/v1/models"
	if shell.AgentRunner != "" {
		url += "?agent-runner=" + shell.AgentRunner
	}
	return url
}

// FetchLiveRows probes one shell and folds the rows.
//
// An empty listing is not an error: it is the gateway saying it serves nothing,
// and DSH clears the shell's routes on it rather than keeping stale ones.
func FetchLiveRows(ctx context.Context, shell LiveShell, client *http.Client) ([]LiveRow, error) {
	if client == nil {
		client = &http.Client{}
	}
	timeout := time.Duration(shell.TimeoutMs) * time.Millisecond
	if timeout <= 0 {
		timeout = DefaultLiveTimeoutMs * time.Millisecond
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	url := LiveListingURL(shell)
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	request.Header.Set("accept", "application/json")
	if credential := liveCredential(shell); credential != "" {
		request.Header.Set("authorization", "Bearer "+credential)
	}
	response, err := client.Do(request)
	if err != nil {
		return nil, fmt.Errorf("could not reach %s: %w", url, err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(response.Body, 512))
		return nil, &ListingFetchError{URL: url, Status: response.StatusCode, Detail: strings.TrimSpace(string(body))}
	}
	raw, err := io.ReadAll(response.Body)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", url, err)
	}
	return ParseLiveListing(raw)
}

// liveCredential resolves the probe's bearer token.
//
// A shell whose `keyEnv` was derived from its id is the launcher case: the
// environment usually holds nothing, and the placeholder keeps the probe from
// falling through to whatever ambient key the HTTP client would otherwise find.
func liveCredential(shell LiveShell) string {
	if shell.APIKeyEnv != "" {
		if value := strings.TrimSpace(osGetenv(shell.APIKeyEnv)); value != "" {
			return value
		}
		if strings.TrimSpace(shell.APIKey) != "" {
			return strings.TrimSpace(shell.APIKey)
		}
		return livePlaceholderCredential
	}
	return strings.TrimSpace(shell.APIKey)
}

// ParseLiveListing folds a `GET /models` body into rows, DSH's field aliases
// included: a gateway that spells a field differently is still readable.
func ParseLiveListing(raw []byte) ([]LiveRow, error) {
	var payload struct {
		Data []map[string]any `json:"data"`
	}
	if err := json.Unmarshal(raw, &payload); err != nil {
		return nil, fmt.Errorf("listing is not JSON: %w", err)
	}
	rows := make([]LiveRow, 0, len(payload.Data))
	for _, entry := range payload.Data {
		row := foldLiveRow(entry)
		if row.ID == "" {
			continue
		}
		rows = append(rows, row)
	}
	return rows, nil
}

func foldLiveRow(entry map[string]any) LiveRow {
	row := LiveRow{
		ID:            liveLabel(entry["id"]),
		Name:          liveLabel(entry["display_name"], entry["displayName"], entry["name"], entry["id"]),
		OwnedBy:       liveLabel(entry["owned_by"]),
		Protocol:      liveLabel(entry["protocol"]),
		ContextWindow: liveCapacity(entry["context_window"], entry["contextWindow"], entry["context_length"]),
		MaxTokens:     liveCapacity(entry["max_tokens"], entry["maxTokens"], entry["max_output_tokens"]),
		Input:         liveModalities(entry["input_modalities"]),
	}
	if reasoning, ok := entry["reasoning"].(map[string]any); ok {
		if disabled, ok := reasoning["disabled"].(bool); ok && disabled {
			row.ReasoningDisabled = true
		}
		if raw, ok := reasoning["efforts"].([]any); ok {
			for _, item := range raw {
				if effort := liveLabel(item); effort != "" && isThinkingLevel(effort) {
					row.Efforts = append(row.Efforts, effort)
				}
			}
			row.Efforts = sortedEfforts(row.Efforts)
		}
	}
	return row
}

func liveLabel(candidates ...any) string {
	for _, candidate := range candidates {
		if value, ok := candidate.(string); ok && strings.TrimSpace(value) != "" {
			return strings.TrimSpace(value)
		}
	}
	return ""
}

// liveCapacity takes the first positive integer, DSH's capacity().
func liveCapacity(candidates ...any) int {
	for _, candidate := range candidates {
		switch value := candidate.(type) {
		case float64:
			if value > 0 && value == float64(int(value)) {
				return int(value)
			}
		case int:
			if value > 0 {
				return value
			}
		}
	}
	return 0
}

// liveModalities keeps the modalities dsh-go can send. An absent or empty list
// means the live default, which is text plus image — the *static* default is
// text alone, and copying that one here would refuse screenshots on every live
// route.
func liveModalities(raw any) []string {
	list, ok := raw.([]any)
	if !ok {
		return []string{"text", "image"}
	}
	out := make([]string, 0, len(list))
	for _, item := range list {
		value, ok := item.(string)
		if !ok {
			continue
		}
		switch strings.ToLower(strings.TrimSpace(value)) {
		case "text":
			out = append(out, "text")
		case "image":
			out = append(out, "image")
		}
	}
	if len(out) == 0 {
		return []string{"text", "image"}
	}
	return out
}

func isThinkingLevel(value string) bool {
	switch value {
	case "off", "minimal", "low", "medium", "high", "xhigh", "max":
		return true
	}
	return false
}

// liveDefaultEfforts is what a listing that names no ladder offers, DSH's
// DEFAULT_EFFORTS.
var liveDefaultEfforts = []string{"low", "medium", "high", "xhigh", "max"}

// SynthesizeProviders turns rows into routes for one shell.
//
// The overrides are applied here and not only at `models sync` time: a successful
// probe replaces the whole provider it names, so a window the hand-written file
// asked for would otherwise disappear the moment the gateway answered. The lookup
// tries the generator's key first, then the documented one, then DSH's bare id.
func SynthesizeProviders(shell LiveShell, rows []LiveRow) []Provider {
	providers, _ := SynthesizeShell(shell, rows)
	return providers
}

// SynthesizeShell is SynthesizeProviders plus the rows it could not serve.
//
// One `owned_by` becomes one route, whatever wires its models speak. A gateway
// that serves an Anthropic-shaped route beside an OpenAI Responses route under
// one provider name is describing one upstream, and inventing a second provider
// id for it would make the catalog say something untrue about the thing it
// describes — and would cost every recorded selection its route.
//
// The second return names the rows that did not become models. They used to
// disappear without a word: the listing answered 200, the picker showed six of
// seven providers, and nothing anywhere said which rows had been thrown away.
func SynthesizeShell(shell LiveShell, rows []LiveRow) ([]Provider, []Failure) {
	if !shell.GroupByProviders {
		return synthesizeUngrouped(shell, rows)
	}
	groups := make(map[string][]LiveRow)
	failures := make([]Failure, 0)
	for _, row := range rows {
		if row.OwnedBy == "" {
			failures = append(failures, Failure{
				ID:      row.ID,
				Name:    firstNonEmpty(row.Name, row.ID),
				Message: "listing row names no owned_by, so a grouped shell has no route to put it on",
			})
			continue
		}
		groups[row.OwnedBy] = append(groups[row.OwnedBy], row)
	}
	owners := make([]string, 0, len(groups))
	for owner := range groups {
		owners = append(owners, owner)
	}
	sort.Strings(owners)

	providers := make([]Provider, 0, len(owners))
	for _, owner := range owners {
		provider, dropped := synthesizeProvider(shell, shell.ID+"-"+owner, owner, groups[owner])
		providers = append(providers, provider)
		failures = append(failures, dropped...)
	}
	return providers, failures
}

// synthesizeUngrouped serves a shell whose listing is not split by `owned_by`:
// one route under the shell id, still one protocol per model.
func synthesizeUngrouped(shell LiveShell, rows []LiveRow) ([]Provider, []Failure) {
	if len(rows) == 0 {
		return nil, nil
	}
	provider, failures := synthesizeProvider(shell, shell.ID, shell.DisplayName, rows)
	return []Provider{provider}, failures
}

// dominantProtocol is the wire a row inherits when it names none: the one most
// of its siblings name, and openai-responses when none of them names any.
//
// It is a default, not a constraint. A route that once answered "no single wire"
// here answered it by refusing to serve the group at all, which is how a gateway
// serving 45 models ended up offering none of them.
func dominantProtocol(rows []LiveRow) string {
	counts := make(map[string]int, 3)
	for _, row := range rows {
		if current := normalizeProtocol(row.Protocol); current != "" {
			counts[current]++
		}
	}
	if len(counts) == 0 {
		// DSH's fallback for a listing that names no protocol at all. It is not
		// openai-chat: the gateway that publishes this catalog speaks Responses on
		// the routes it left unlabelled.
		return llm.ProtocolOpenAIResponses
	}
	best, bestCount := "", -1
	for protocol, count := range counts {
		// Ties break on the protocol name so a probe that reorders its rows does
		// not reorder the patch.
		if count > bestCount || (count == bestCount && protocol < best) {
			best, bestCount = protocol, count
		}
	}
	return best
}

// synthesizeProvider builds one route. Every model carries the protocol the
// listing declared for it; the route's own protocol is only the default its
// silent models inherit.
func synthesizeProvider(shell LiveShell, routeID, owner string, rows []LiveRow) (Provider, []Failure) {
	overrides := shell.ProviderOverrides[owner]
	displayName := strings.TrimSpace(overrides.DisplayName)
	if displayName == "" {
		displayName = owner
	}
	if shell.DisplayName != "" && routeID == shell.ID {
		displayName = shell.DisplayName
	}
	forced := normalizeProtocol(overrides.API)
	protocol := forced
	if protocol == "" {
		protocol = dominantProtocol(rows)
	}
	provider := Provider{
		ID:                   routeID,
		Name:                 displayName,
		Protocol:             protocol,
		BaseURL:              RequestBaseURLForProtocol(ListingOrigin(shell.BaseURL), protocol),
		APIKey:               liveCredential(shell),
		AuthHeader:           shell.AuthHeader,
		DefaultContextWindow: shell.DefaultContextWindow,
		DefaultMaxTokens:     shell.DefaultMaxTokens,
		Models:               make([]Model, 0, len(rows)),
	}
	sorted := append([]LiveRow(nil), rows...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].ID < sorted[j].ID })
	failures := make([]Failure, 0)
	for _, row := range sorted {
		// A wire this build has no encoder for is dropped by name rather than
		// served on the route default: sending a Google-shaped route to an
		// OpenAI endpoint fails at the first request with nothing pointing back
		// here. An unrecognized spelling counts as no opinion, which is DSH's own
		// rule, so a gateway inventing a word for a protocol still works when its
		// siblings say what they speak.
		if reason := UnsupportedProtocolReason(row.Protocol); reason != "" {
			failures = append(failures, Failure{
				ID:      row.ID,
				Name:    firstNonEmpty(row.Name, row.ID),
				Message: reason,
			})
			continue
		}
		provider.Models = append(provider.Models, liveModel(shell, routeID, owner, row, forced))
	}
	return provider, failures
}

func liveModel(shell LiveShell, routeID, owner string, row LiveRow, forced string) Model {
	override, _ := lookupModelOverride(shell.ModelOverrides, routeID, owner, row.ID)
	protocol := forced
	if protocol == "" {
		protocol = normalizeProtocol(row.Protocol)
	}
	if protocol == "" {
		protocol = normalizeProtocol(override.API)
	}
	model := Model{
		ID:              row.ID,
		Name:            firstNonEmpty(override.DisplayName, row.Name, row.ID),
		ContextWindow:   row.ContextWindow,
		MaxTokens:       row.MaxTokens,
		InputModalities: row.Input,
		// Empty here means "inherit the route's", which resolution applies. A row
		// that named no protocol and has no sibling opinion keeps the route
		// default rather than a guess made at synthesis time.
		Protocol: protocol,
	}
	if override.ContextWindow > 0 {
		model.ContextWindow = override.ContextWindow
	}
	if override.MaxTokens > 0 {
		model.MaxTokens = override.MaxTokens
	}
	efforts := row.Efforts
	if len(efforts) == 0 && !row.ReasoningDisabled {
		efforts = liveDefaultEfforts
	}
	for _, effort := range sortedEfforts(efforts) {
		model.Efforts = append(model.Efforts, Effort{ID: effort, Name: effortDisplayName(effort)})
	}
	// DSH does not invent a default effort for a live model: a request that names
	// none runs at the provider's own default. Only an override that states one
	// fills this in.
	model.DefaultEffort = normalizeEffort(override.Reasoning)
	if model.DefaultEffort != "" && !hasEffort(model.Efforts, model.DefaultEffort) {
		model.DefaultEffort = ""
	}
	return model
}

// lookupModelOverride tries the three spellings a hand-written file may use,
// most specific first. The first is what `models sync` writes and what the
// existing files contain; the second is what docs/models-sync.md documents; the
// third is DSH's `modelOverrides[row.id]`.
func lookupModelOverride(overrides map[string]override, routeID, owner, listingID string) (override, bool) {
	for _, key := range []string{
		routeID + "/" + listingID,
		owner + "/" + listingID,
		listingID,
	} {
		if value, ok := overrides[key]; ok {
			return value, true
		}
	}
	return override{}, false
}

// LiveController keeps one overlay per shell and refreshes it in the background.
type LiveController struct {
	shells []LiveShell
	client *http.Client
	logf   func(format string, args ...any)
	// onChange runs after a probe changes the overlay, so the host can rebuild.
	// Guarded because it is installed after construction: a host builds its surface,
	// wires the callback and only then starts the first probe.
	onChangeMu sync.Mutex
	onChange   func([]Provider)

	mu       sync.RWMutex
	routes   map[string]Provider
	failures map[string][]Failure
	started  bool
	first    chan struct{}
	ready    chan struct{}
	// timers holds at most one pending background probe per shell id. A probe
	// that fails before the shell has ever succeeded retries on the short
	// first-success backoff; a success, and a failure after a success, waits
	// max-age.
	timers    map[string]*time.Timer
	succeeded map[string]bool
	retryNext map[string]time.Duration
	// lastFailure records the failure each shell last logged, so a retry loop
	// reports a stable failure once instead of on every attempt.
	lastFailure map[string]string
	disposed    bool
}

// NewLiveController builds a controller over the given shells.
//
// `onChange` is a construction-time convenience; a host that needs to hand the
// callback the controller's own routes installs it with SetOnChange before Start.
func NewLiveController(shells []LiveShell, logf func(format string, args ...any), onChange func()) *LiveController {
	if logf == nil {
		logf = func(string, ...any) {}
	}
	controller := &LiveController{
		shells:      shells,
		client:      &http.Client{},
		logf:        logf,
		routes:      map[string]Provider{},
		failures:    map[string][]Failure{},
		timers:      map[string]*time.Timer{},
		succeeded:   map[string]bool{},
		retryNext:   map[string]time.Duration{},
		lastFailure: map[string]string{},
		ready:       make(chan struct{}),
	}
	if onChange != nil {
		controller.onChange = func([]Provider) { onChange() }
	}
	return controller
}

// SetOnChange installs the callback that runs after a probe changes the overlay.
//
// The callback receives the routes in effect, so a host does not have to reach
// back through a variable it may not have assigned yet: the first probe can finish
// before the constructor returns.
func (c *LiveController) SetOnChange(callback func([]Provider)) {
	if c == nil {
		return
	}
	c.onChangeMu.Lock()
	defer c.onChangeMu.Unlock()
	c.onChange = callback
}

// notify runs the installed callback, if any.
func (c *LiveController) notify(providers []Provider) {
	c.onChangeMu.Lock()
	callback := c.onChange
	c.onChangeMu.Unlock()
	if callback != nil {
		callback(providers)
	}
}

// Start launches the first probe without waiting for it. The server must answer
// as soon as it is listening; a request that needs a live route waits in Ready.
func (c *LiveController) Start() {
	if c == nil {
		return
	}
	c.mu.Lock()
	if c.started || len(c.shells) == 0 {
		empty := len(c.shells) == 0
		c.mu.Unlock()
		if empty {
			c.markReady()
		}
		return
	}
	c.started = true
	// Copied under the lock: a refresh may replace the slice while these probes
	// run, and reading c.shells from the goroutine would race that write.
	shells := append([]LiveShell(nil), c.shells...)
	c.mu.Unlock()
	go func() {
		defer c.markReady()
		var wait sync.WaitGroup
		for _, shell := range shells {
			wait.Add(1)
			go func(shell LiveShell) {
				defer wait.Done()
				c.probe(context.Background(), shell, true)
			}(shell)
		}
		wait.Wait()
	}()
}

func (c *LiveController) markReady() {
	c.mu.Lock()
	defer c.mu.Unlock()
	select {
	case <-c.ready:
	default:
		close(c.ready)
	}
}

// Ready waits until every shell finished its first probe.
func (c *LiveController) Ready(ctx context.Context) error {
	if c == nil {
		return nil
	}
	select {
	case <-c.ready:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Refresh re-probes every shell now, ignoring max-age. A failed probe keeps the
// previous overlay. Pending background probes are cancelled first, and each
// shell schedules its next probe once this round settles: max-age after a
// success (or after a failure once the shell has succeeded), the short retry
// backoff while its first probe has not succeeded yet.
func (c *LiveController) Refresh(ctx context.Context) error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	shells := append([]LiveShell(nil), c.shells...)
	for id, timer := range c.timers {
		if timer != nil {
			timer.Stop()
		}
		delete(c.timers, id)
	}
	c.mu.Unlock()
	if len(shells) == 0 {
		return nil
	}
	var wait sync.WaitGroup
	for _, shell := range shells {
		wait.Add(1)
		go func(shell LiveShell) {
			defer wait.Done()
			c.probe(ctx, shell, true)
		}(shell)
	}
	wait.Wait()
	c.markReady()
	return nil
}

// Routes returns the current overlay. Providers named by a successful probe
// replace static ones with the same id; nothing else is touched.
func (c *LiveController) Routes() []Provider {
	if c == nil {
		return nil
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	out := make([]Provider, 0, len(c.routes))
	for _, provider := range c.routes {
		out = append(out, provider)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

// Failures returns the listing rows the current overlay could not serve.
//
// A probe that answers 200 while dropping rows is the failure mode this exists
// for: without it a gateway serving 45 models under one provider shows none of
// them, and the catalog reports an empty failures array because nothing was
// wrong with the file.
func (c *LiveController) Failures() []Failure {
	if c == nil {
		return nil
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if len(c.failures) == 0 {
		return nil
	}
	shells := make([]string, 0, len(c.failures))
	for shellID := range c.failures {
		shells = append(shells, shellID)
	}
	sort.Strings(shells)
	out := make([]Failure, 0)
	for _, shellID := range shells {
		out = append(out, c.failures[shellID]...)
	}
	return out
}

// Dispose stops refreshes.
func (c *LiveController) Dispose() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.disposed = true
	for id, timer := range c.timers {
		if timer != nil {
			timer.Stop()
		}
		delete(c.timers, id)
	}
}

// probe fetches one shell and swaps its overlay in.
//
// Every background probe leaves one pending probe behind: a failure before the
// shell has ever succeeded retries on the short first-success backoff, while a
// success — and a failure once the shell has succeeded — waits max-age. A
// failed probe keeps the last successful overlay, so the static layer stays
// served.
func (c *LiveController) probe(ctx context.Context, shell LiveShell, background bool) {
	rows, err := FetchLiveRows(ctx, shell, c.client)
	if err != nil {
		c.noteFailedProbe(shell.ID, err)
		if background {
			c.scheduleAfterFailure(shell)
		}
		return
	}
	next, failures := SynthesizeShell(shell, rows)
	if len(failures) > 0 {
		// Said out loud, once per probe: a route that quietly serves fewer models
		// than the gateway advertised is the one failure nobody can see.
		c.logf("models: %s served %d of %d row(s); %d could not be served",
			shell.ID, countModels(next), len(rows), len(failures))
		for _, failure := range failures {
			c.logf("models: %s dropped %q: %s", shell.ID, failure.ID, failure.Message)
		}
	}

	recovered := false
	c.mu.Lock()
	if c.disposed {
		c.mu.Unlock()
		return
	}
	for id := range c.routes {
		if id == shell.ID || strings.HasPrefix(id, shell.ID+"-") {
			delete(c.routes, id)
		}
	}
	for _, provider := range next {
		c.routes[provider.ID] = provider
	}
	// Keyed by shell so one gateway's refresh cannot erase another's rejects: the
	// failure ids are listing row ids, which carry no shell.
	if len(failures) == 0 {
		delete(c.failures, shell.ID)
	} else {
		c.failures[shell.ID] = failures
	}
	c.succeeded[shell.ID] = true
	delete(c.retryNext, shell.ID)
	if _, failed := c.lastFailure[shell.ID]; failed {
		delete(c.lastFailure, shell.ID)
		recovered = true
	}
	c.mu.Unlock()

	if recovered {
		c.logf("models: live listing for %s recovered after a failed probe", shell.ID)
	}
	c.notify(next)
	if background {
		c.scheduleAfterSuccess(shell)
	}
}

// noteFailedProbe logs one shell's probe failure once per distinct failure, so
// the first-success retry loop does not print the same sentence every second.
func (c *LiveController) noteFailedProbe(shellID string, err error) {
	detail := err.Error()
	c.mu.Lock()
	if c.disposed {
		c.mu.Unlock()
		return
	}
	if previous, ok := c.lastFailure[shellID]; ok && previous == detail {
		c.mu.Unlock()
		return
	}
	c.lastFailure[shellID] = detail
	c.mu.Unlock()
	c.logf("models: live listing for %s failed: %v", shellID, err)
}

// countModels totals the routes a shell serves, for the one log line that says
// whether a probe delivered the models the gateway advertised.
func countModels(providers []Provider) int {
	total := 0
	for _, provider := range providers {
		total += len(provider.Models)
	}
	return total
}

// scheduleAfterSuccess puts the next background probe at the shell's max-age.
// MaxAgeMs <= 0 disables background probes entirely, retries included.
func (c *LiveController) scheduleAfterSuccess(shell LiveShell) {
	maxAge := time.Duration(shell.MaxAgeMs) * time.Millisecond
	if maxAge <= 0 {
		return
	}
	c.schedule(shell.ID, maxAge)
}

// scheduleAfterFailure puts the next background probe after a failed one: the
// short backoff while the shell has never succeeded (doubling up to the retry
// cap or max-age, whichever is smaller), else max-age, with the previous
// overlay still served.
func (c *LiveController) scheduleAfterFailure(shell LiveShell) {
	maxAge := time.Duration(shell.MaxAgeMs) * time.Millisecond
	if maxAge <= 0 {
		return
	}
	delay := maxAge
	c.mu.Lock()
	if c.disposed {
		c.mu.Unlock()
		return
	}
	if !c.succeeded[shell.ID] {
		limit := time.Duration(DefaultLiveRetryMaxMs) * time.Millisecond
		if maxAge < limit {
			limit = maxAge
		}
		base := time.Duration(shell.RetryMs) * time.Millisecond
		if base <= 0 {
			base = time.Duration(DefaultLiveRetryMs) * time.Millisecond
		}
		if base > limit {
			base = limit
		}
		next := c.retryNext[shell.ID]
		if next <= 0 || next > limit {
			next = base
		}
		delay = next
		doubled := next * 2
		if doubled > limit {
			doubled = limit
		}
		if doubled < base {
			doubled = base
		}
		c.retryNext[shell.ID] = doubled
	}
	c.mu.Unlock()
	c.schedule(shell.ID, delay)
}

// schedule installs the one pending background probe for one shell, replacing
// any earlier timer. The callback reads the shell by ID when it fires, so an
// override edit installed through WithShells reaches the next probe instead of
// a stale copy captured here.
func (c *LiveController) schedule(shellID string, delay time.Duration) {
	if delay <= 0 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.disposed {
		return
	}
	if _, ok := c.shellLocked(shellID); !ok {
		return
	}
	if previous := c.timers[shellID]; previous != nil {
		previous.Stop()
	}
	var timer *time.Timer
	timer = time.AfterFunc(delay, func() {
		c.mu.Lock()
		if c.timers[shellID] == timer {
			delete(c.timers, shellID)
		}
		disposed := c.disposed
		shell, ok := c.shellLocked(shellID)
		c.mu.Unlock()
		if disposed || !ok {
			return
		}
		c.probe(context.Background(), shell, true)
	})
	c.timers[shellID] = timer
}

// shellLocked returns the current shell for an id, for a timer that must use
// the shells as they are now.
func (c *LiveController) shellLocked(shellID string) (LiveShell, bool) {
	for _, shell := range c.shells {
		if shell.ID == shellID {
			return shell, true
		}
	}
	return LiveShell{}, false
}

// osGetenv is a seam so a test can supply credentials without the environment.
var osGetenv = func(name string) string {
	return envLookup(name)
}

// envLookup reads the process environment, kept separate so the credential path
// has one named dependency.
func envLookup(name string) string {
	return os.Getenv(name)
}

// DefaultAPIKeyEnv derives a shell's credential name from its id, DSH's
// `defaultApiKeyEnv`: `llm-proxy` → `LLM_PROXY_API_KEY`.
func DefaultAPIKeyEnv(id string) string {
	var builder strings.Builder
	lastSeparator := true
	for _, char := range id {
		switch {
		case char >= 'A' && char <= 'Z', char >= 'a' && char <= 'z', char >= '0' && char <= '9':
			if char >= 'a' && char <= 'z' {
				builder.WriteRune(char - 'a' + 'A')
			} else {
				builder.WriteRune(char)
			}
			lastSeparator = false
		default:
			if !lastSeparator {
				builder.WriteByte('_')
				lastSeparator = true
			}
		}
	}
	return strings.TrimSuffix(builder.String(), "_") + "_API_KEY"
}

// SetShells replaces the probe sources before a refresh, so an edited override
// file reaches the next probe instead of the next restart.
func (c *LiveController) SetShells(shells []LiveShell) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.replaceShellsLocked(shells)
}

// replaceShellsLocked installs the next shell slice and drops the pending
// probe and first-success state of shells it no longer names.
func (c *LiveController) replaceShellsLocked(shells []LiveShell) {
	c.shells = append([]LiveShell(nil), shells...)
	live := make(map[string]bool, len(c.shells))
	for _, shell := range c.shells {
		live[shell.ID] = true
	}
	for id, timer := range c.timers {
		if live[id] {
			continue
		}
		if timer != nil {
			timer.Stop()
		}
		delete(c.timers, id)
	}
	for id := range c.succeeded {
		if !live[id] {
			delete(c.succeeded, id)
		}
	}
	for id := range c.retryNext {
		if !live[id] {
			delete(c.retryNext, id)
		}
	}
	for id := range c.lastFailure {
		if !live[id] {
			delete(c.lastFailure, id)
		}
	}
}

// WithShells applies one edit to a copy of the current shells and installs it.
//
// The edit runs under the controller's lock, so a probe that is reading the slice
// still sees the shells it started with instead of a half-rewritten one. A caller
// that mutated its own copy and then called SetShells would race the first probe,
// which is exactly what the race detector caught.
func (c *LiveController) WithShells(edit func([]LiveShell)) {
	if c == nil || edit == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	next := append([]LiveShell(nil), c.shells...)
	edit(next)
	c.replaceShellsLocked(next)
}
