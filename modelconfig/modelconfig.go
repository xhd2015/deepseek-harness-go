// Package modelconfig turns the DeepSeek Harness cordis patch into the model
// catalog dsh-go serves.
//
// The web client builds its model picker from the catalog advertised by the
// backend, so a Go backend that only knows one route would hide every other
// llm-proxy model. Reading the same patch as the Node profile keeps the two
// implementations on one source of truth without copying model lists around.
package modelconfig

import (
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/xhd2015/deepseek-harness-go/llm"
)

// Selection names one model route and, optionally, its reasoning effort.
type Selection struct {
	Provider        string `json:"provider"`
	Model           string `json:"model"`
	ReasoningEffort string `json:"reasoningEffort,omitempty"`
}

// Effort is one reasoning effort the client may pick.
type Effort struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
}

// Model is one selectable model.
type Model struct {
	ID            string   `json:"id"`
	Name          string   `json:"name"`
	Description   string   `json:"description,omitempty"`
	ContextWindow int      `json:"contextWindow,omitempty"`
	MaxTokens     int      `json:"maxTokens,omitempty"`
	Efforts       []Effort `json:"efforts,omitempty"`
	// Protocol is the wire this model speaks. Empty inherits the provider's,
	// which is what a route whose models agree keeps declaring.
	//
	// The protocol belongs here and not on the provider: a gateway such as
	// llm-proxy serves an Anthropic-shaped route and an OpenAI Responses route
	// under one owned_by, and pi-ai — the engine DSH drives — already dispatches
	// per model (`api: single | byApi[model.api]`, @earendil-works/pi-ai
	// dist/models.js). One route per protocol was this backend's own narrowing,
	// not the gateway's shape: a second provider id for the same upstream is a
	// fact about a data model, never about the thing being described.
	Protocol string `json:"protocol,omitempty"`
	// ImageBudget overrides the per-request image allowance for this model. Empty
	// (all zero) means the route uses llm.DefaultImageBudget().
	ImageBudget   llm.ImageBudget `json:"images,omitempty"`
	DefaultEffort string          `json:"defaultEffort,omitempty"`
	// InputModalities is the declared set of accepted modalities, e.g. ["text","image"].
	InputModalities []string `json:"inputModalities,omitempty"`
	// Compat carries the provider-compatibility declarations DSH keeps on a
	// model. Absent (the zero value) means the conservative default.
	Compat ModelCompat `json:"compat,omitempty"`
	// RetryPolicy overrides the deployment retry policy for this route.
	RetryPolicy *RetryPolicy `json:"retryPolicy,omitempty"`
}

// ModelCompat is the model's declared provider quirks, DSH's `compat` block.
type ModelCompat struct {
	// SupportsFinishReason says the provider always names a chat completion's
	// finish_reason, so a stream ending without one was cut short.
	SupportsFinishReason bool `json:"supportsFinishReason,omitempty"`
}

// RetryPolicy is a per-route retry override, DSH's `retryPolicy`.
type RetryPolicy struct {
	Mode           string   `json:"mode,omitempty"`
	MaxRetries     int      `json:"maxRetries,omitempty"`
	InitialDelayMs int      `json:"initialDelayMs,omitempty"`
	MaxDelayMs     int      `json:"maxDelayMs,omitempty"`
	JitterRatio    float64  `json:"jitterRatio,omitempty"`
	RetryableCodes []string `json:"retryableCodes,omitempty"`
}

// retryPolicy renders the catalog override as the llm policy, or the zero value
// when the catalog names none for this route.
func (m Model) retryPolicy() llm.RetryPolicy {
	if m.RetryPolicy == nil {
		return llm.RetryPolicy{}
	}
	return llm.RetryPolicy{
		Mode:           m.RetryPolicy.Mode,
		MaxRetries:     m.RetryPolicy.MaxRetries,
		InitialDelayMs: m.RetryPolicy.InitialDelayMs,
		MaxDelayMs:     m.RetryPolicy.MaxDelayMs,
		JitterRatio:    m.RetryPolicy.JitterRatio,
		RetryableCodes: m.RetryPolicy.RetryableCodes,
	}
}

// Provider groups models served from one endpoint under one credential.
//
// Protocol is the default wire for the models that declare none; each model may
// name its own. A provider no longer promises that all its models speak one
// protocol, because a real gateway does not: llm-proxy serves
// anthropic-messages and openai-responses routes under the same owned_by, and
// pi-ai models that shape natively.
type Provider struct {
	ID   string `json:"id"`
	Name string `json:"name"`
	// Protocol is the wire a model on this route inherits when it declares none.
	// Empty means every model declares its own, which the loader refuses when a
	// model leaves it blank too.
	Protocol string  `json:"protocol,omitempty"`
	BaseURL  string  `json:"baseURL"`
	APIKey   string  `json:"-"`
	Models   []Model `json:"models"`
	// DefaultContextWindow and DefaultMaxTokens size a model on this route that
	// declares neither. DSH keeps them per route (`defaultContextWindow` /
	// `defaultMaxTokens` on a provider profile); zero defers to the catalog.
	DefaultContextWindow int `json:"defaultContextWindow,omitempty"`
	DefaultMaxTokens     int `json:"defaultMaxTokens,omitempty"`
	// The runtime-listing knobs, DSH's provider profile fields of the same names.
	// A route that sets ModelListingMode to "dynamic" is discovered at runtime
	// instead of read from this file; `models sync` never writes it.
	ModelListingMode string `json:"modelListingMode,omitempty"`
	GroupByProviders bool   `json:"groupByProviders,omitempty"`
	APIKeyEnv        string `json:"apiKeyEnv,omitempty"`
	// AuthHeader is how the route presents its credential; empty means the protocol's own convention.
	AuthHeader      string `json:"authHeader,omitempty"`
	AgentRunner     string `json:"agentRunner,omitempty"`
	ModelsTimeoutMs int    `json:"modelsTimeoutMs,omitempty"`
	ModelsMaxAgeMs  int    `json:"modelsMaxAgeMs,omitempty"`
}

// Failure reports a provider that could not be loaded.
type Failure struct {
	ID      string `json:"id"`
	Name    string `json:"name"`
	Message string `json:"message"`
}

// Catalog is the whole model surface served by one dsh-go process.
type Catalog struct {
	Default   Selection  `json:"default"`
	Providers []Provider `json:"providers"`
	Failures  []Failure  `json:"failures"`
	// DefaultContextWindow and DefaultMaxTokens are the route-level fallbacks a
	// model inherits when it declares neither. DSH resolves these per model
	// (`packages/llm/llm-pi-ai/src/catalog.ts`: entry, then installed catalog,
	// then the route's default), never by borrowing the default model's number —
	// borrowing it is what made 65 undeclared routes compact against a 30,000
	// window that one unrelated route had asked for.
	DefaultContextWindow int `json:"defaultContextWindow,omitempty"`
	DefaultMaxTokens     int `json:"defaultMaxTokens,omitempty"`
	// TimeContext is the clock row's configuration, when the profile declares one.
	// It is read from the same place DSH reads it: a top-level `time-context` row,
	// or the same row nested in an agent preset's `config.plugins` list, which is
	// where the shipped presets put it.
	TimeContext *TimeContextPatch `json:"timeContext,omitempty"`
}

// TimeContextPatch is DSH's `@deepseek-ai/dsh-time-context` row configuration.
type TimeContextPatch struct {
	// RefreshIntervalMs is the minimum gap between readings. Nil keeps DSH's
	// default of 600000; zero reads the clock at every step.
	RefreshIntervalMs *int   `yaml:"refreshIntervalMs" json:"refreshIntervalMs,omitempty"`
	TimeZone          string `yaml:"timeZone" json:"timeZone,omitempty"`
}

// timeContextRowID is the plugin row id the clock's configuration lives under.
const timeContextRowID = "time-context"

// Route is a resolved provider/model pair ready for a client call.
type Route struct {
	Selection
	ProviderName  string
	ModelName     string
	Protocol      string
	BaseURL       string
	APIKey        string
	ContextWindow int
	MaxTokens     int
	// ContextWindowInherited says the window came from the route's default rather
	// than from this model's own declaration. A budget recorded against an
	// assumed capacity is a different claim from one recorded against a declared
	// one, and a compaction that later fails should say which it used.
	ContextWindowInherited bool
	// MaxTokensInherited says the output cap came from the route's default.
	MaxTokensInherited bool
	// InputModalities is what the resolved route declared it accepts. Empty means
	// undeclared, which callers treat as capable.
	InputModalities []string
	// ImageBudget is this route's per-request image allowance. Zero fields mean the
	// caller applies llm.DefaultImageBudget().
	ImageBudget llm.ImageBudget
	// Efforts is the model's declared reasoning ladder, lowest first. An auxiliary
	// call that does not need depth (a session title) picks the first entry.
	Efforts []Effort
	// RetryPolicy is this route's declared retry override, DSH's per-model
	// `retryPolicy`; zero fields fall back to the deployment default.
	RetryPolicy llm.RetryPolicy
}

// LoadPatch reads a cordis patch file. A missing file or a patch without any
// llm-pi-ai provider yields (nil, nil) so callers can fall back to the
// single-route configuration.
func LoadPatch(path string) (*Catalog, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	var entries []patchEntry
	if err := yaml.Unmarshal(data, &entries); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	catalog := &Catalog{}
	for _, entry := range entries {
		config := derefNode(&entry.Config)
		if config == nil {
			continue
		}
		switch entry.ID {
		case "llm-pi-ai":
			if err := catalog.parseLLMPlugin(config); err != nil {
				return nil, fmt.Errorf("parse %s: %w", path, err)
			}
		case timeContextRowID:
			var value TimeContextPatch
			if err := config.Decode(&value); err != nil {
				return nil, fmt.Errorf("parse %s time-context: %w", path, err)
			}
			catalog.TimeContext = &value
		case "agent-default-model":
			var value defaultModelPatch
			if err := config.Decode(&value); err != nil {
				return nil, fmt.Errorf("parse %s agent-default-model: %w", path, err)
			}
			catalog.Default = Selection{
				Provider:        strings.TrimSpace(value.Provider),
				Model:           strings.TrimSpace(value.Model),
				ReasoningEffort: normalizeEffort(value.ReasoningEffort),
			}
		}
	}
	// A shipped preset nests the clock row in its own plugin list; a profile that
	// edits the preset must keep configuring the same plugin.
	for _, entry := range entries {
		if !strings.HasPrefix(entry.ID, "preset-") || catalog.TimeContext != nil {
			continue
		}
		var preset struct {
			Plugins []patchEntry `yaml:"plugins"`
		}
		if err := entry.Config.Decode(&preset); err != nil {
			continue
		}
		for _, plugin := range preset.Plugins {
			if plugin.ID != timeContextRowID {
				continue
			}
			var value TimeContextPatch
			if err := plugin.Config.Decode(&value); err != nil {
				return nil, fmt.Errorf("parse %s preset time-context: %w", path, err)
			}
			catalog.TimeContext = &value
			break
		}
	}
	if len(catalog.Providers) == 0 {
		// A patch with no provider blocks is not an empty document: it may still
		// name the model a new session starts on, which is the only thing a
		// deployment that gets its whole catalog from a runtime listing has to
		// say here. Reporting nil discarded that selection, so the default became
		// whichever route the listing happened to sort first.
		if catalog.Default.Provider == "" && catalog.Default.Model == "" {
			return nil, nil
		}
	}
	// A patch-routed catalog inherits DSH's route defaults; a model that
	// declares nothing is sized by its route, and a route that declares nothing
	// by these. The legacy Single() keeps its own 128,000 on purpose.
	if catalog.DefaultContextWindow <= 0 {
		catalog.DefaultContextWindow = DefaultLiveContextWindow
	}
	if catalog.DefaultMaxTokens <= 0 {
		catalog.DefaultMaxTokens = DefaultLiveMaxTokens
	}
	catalog.normalize()
	return catalog, nil
}

type patchEntry struct {
	ID     string    `yaml:"id"`
	Config yaml.Node `yaml:"config"`
}

type defaultModelPatch struct {
	Provider        string `yaml:"provider"`
	Model           string `yaml:"model"`
	ReasoningEffort string `yaml:"reasoningEffort"`
}

type llmPluginPatch struct {
	Providers yaml.Node `yaml:"providers"`
}

type providerPatch struct {
	DisplayName string `yaml:"displayName"`
	APIKeyEnv   string `yaml:"apiKeyEnv"`
	// AuthHeader says how this route presents its credential. A gateway that speaks an
	// Anthropic-shaped body but authenticates with a bearer token must declare it, or the request
	// goes out with x-api-key and is refused.
	AuthHeader string `yaml:"authHeader"`
	APIKey     string `yaml:"apiKey"`
	API        string `yaml:"api"`
	BaseURL    string `yaml:"baseURL"`
	Reasoning  string `yaml:"reasoning"`
	// DefaultContextWindow and DefaultMaxTokens size a model on this route that
	// declares neither, DSH's route-level defaults.
	DefaultContextWindow int `yaml:"defaultContextWindow"`
	DefaultMaxTokens     int `yaml:"defaultMaxTokens"`
	// The runtime-listing knobs, DSH's provider profile fields of the same names.
	ModelListingMode string       `yaml:"modelListingMode"`
	GroupByProviders bool         `yaml:"groupByProviders"`
	AgentRunner      string       `yaml:"agentRunner"`
	ModelsTimeoutMs  int          `yaml:"modelsTimeoutMs"`
	ModelsMaxAgeMs   int          `yaml:"modelsMaxAgeMs"`
	Models           []modelPatch `yaml:"models"`
}

type modelPatch struct {
	ID string `yaml:"id"`
	// API is the wire this model speaks, overriding the provider's `api:`. Named
	// `api` to match DSH's provider-level field, so the same key can appear on a
	// model profile in DSH without a second patch migration.
	API              string            `yaml:"api"`
	Name             string            `yaml:"name"`
	Description      string            `yaml:"description"`
	ContextWindow    int               `yaml:"contextWindow"`
	MaxTokens        int               `yaml:"maxTokens"`
	ReasoningEfforts map[string]string `yaml:"reasoningEfforts"`
	// InputModalities names what this model accepts besides text. Absent means
	// "undeclared", which this backend treats as capable rather than refusing an
	// image: the gateway is the authority on its own routes, and a catalog that
	// had to be updated before any screenshot could be sent would be worse than
	// a provider error on the few routes that truly cannot read one.
	InputModalities []string          `yaml:"inputModalities"`
	Compat          *modelCompatPatch `yaml:"compat"`
	RetryPolicy     *modelRetryPatch  `yaml:"retryPolicy"`
}

// modelCompatPatch is the hand-written half of a model's compat block.
type modelCompatPatch struct {
	SupportsFinishReason bool `yaml:"supportsFinishReason"`
}

// modelRetryPatch is the hand-written half of a model's retry policy.
type modelRetryPatch struct {
	Mode           string   `yaml:"mode"`
	MaxRetries     int      `yaml:"maxRetries"`
	InitialDelayMs int      `yaml:"initialDelayMs"`
	MaxDelayMs     int      `yaml:"maxDelayMs"`
	JitterRatio    float64  `yaml:"jitterRatio"`
	RetryableCodes []string `yaml:"retryableCodes"`
}

func (c *Catalog) parseLLMPlugin(config *yaml.Node) error {
	providers := mappingValue(config, "providers")
	if providers == nil || providers.Kind != yaml.MappingNode {
		return nil
	}
	for index := 0; index+1 < len(providers.Content); index += 2 {
		id := strings.TrimSpace(providers.Content[index].Value)
		if id == "" {
			continue
		}
		var patch providerPatch
		if err := providers.Content[index+1].Decode(&patch); err != nil {
			return fmt.Errorf("provider %s: %w", id, err)
		}
		// A dynamic route is discovered at runtime, so the protocol this file
		// would have named is not a fact about it yet: the listing answers that.
		// Only an explicit `api:` still overrides the wire.
		if strings.EqualFold(strings.TrimSpace(patch.ModelListingMode), "dynamic") {
			if strings.TrimSpace(patch.BaseURL) == "" {
				return fmt.Errorf("provider %s sets modelListingMode: dynamic without a baseURL", id)
			}
			if len(patch.Models) > 0 {
				return fmt.Errorf("provider %s sets modelListingMode: dynamic beside a models list", id)
			}
			c.Providers = append(c.Providers, Provider{
				ID:                   id,
				Name:                 firstNonEmpty(patch.DisplayName, id),
				APIKey:               resolveAPIKey(patch),
				BaseURL:              strings.TrimRight(strings.TrimSpace(patch.BaseURL), "/"),
				DefaultContextWindow: patch.DefaultContextWindow,
				DefaultMaxTokens:     patch.DefaultMaxTokens,
				ModelListingMode:     "dynamic",
				GroupByProviders:     patch.GroupByProviders,
				APIKeyEnv:            strings.TrimSpace(patch.APIKeyEnv),
				AuthHeader:           strings.TrimSpace(patch.AuthHeader),
				AgentRunner:          strings.TrimSpace(patch.AgentRunner),
				ModelsTimeoutMs:      patch.ModelsTimeoutMs,
				ModelsMaxAgeMs:       patch.ModelsMaxAgeMs,
			})
			continue
		}
		// A provider's `api:` is a default, not a promise: a gateway that serves
		// more than one wire names one per model and leaves this out. Refusing an
		// empty value here would push a deployment back into splitting one upstream
		// into several provider ids, which is the shape this field stopped imposing.
		protocol := ""
		if raw := strings.TrimSpace(patch.API); raw != "" {
			protocol = normalizeProtocol(raw)
			if protocol == "" {
				c.Failures = append(c.Failures, Failure{
					ID:      id,
					Name:    firstNonEmpty(patch.DisplayName, id),
					Message: "unsupported protocol " + raw,
				})
				continue
			}
		}
		provider := Provider{
			ID:       id,
			Name:     firstNonEmpty(patch.DisplayName, id),
			Protocol: protocol,
			BaseURL:  strings.TrimRight(strings.TrimSpace(patch.BaseURL), "/"),
			APIKey:   resolveAPIKey(patch),
			// The route's own defaults travel with the provider so a model that
			// declares nothing is sized by its route, not by whichever model the
			// catalog happens to make default.
			DefaultContextWindow: patch.DefaultContextWindow,
			DefaultMaxTokens:     patch.DefaultMaxTokens,
		}
		if provider.BaseURL == "" {
			provider.BaseURL = llm.DefaultBaseURL
		}
		// A model that names no wire and inherits none is the one configuration
		// mistake left here, and it is reported per model rather than swallowing
		// the whole route: the models that did declare one stay servable.
		unnamed := make([]string, 0)
		for _, modelPatch := range patch.Models {
			modelID := strings.TrimSpace(modelPatch.ID)
			if modelID == "" {
				continue
			}
			modelProtocol := provider.Protocol
			if raw := strings.TrimSpace(modelPatch.API); raw != "" {
				modelProtocol = normalizeProtocol(raw)
				if modelProtocol == "" {
					c.Failures = append(c.Failures, Failure{
						ID:      id + "/" + modelID,
						Name:    firstNonEmpty(modelPatch.Name, modelID),
						Message: "unsupported protocol " + raw,
					})
					continue
				}
			}
			if modelProtocol == "" {
				unnamed = append(unnamed, modelID)
				continue
			}
			model := Model{
				ID:              modelID,
				Name:            firstNonEmpty(modelPatch.Name, modelID),
				Description:     modelPatch.Description,
				ContextWindow:   modelPatch.ContextWindow,
				MaxTokens:       modelPatch.MaxTokens,
				InputModalities: modelPatch.InputModalities,
				Protocol:        modelProtocol,
			}
			if modelPatch.Compat != nil {
				model.Compat.SupportsFinishReason = modelPatch.Compat.SupportsFinishReason
			}
			if modelPatch.RetryPolicy != nil {
				model.RetryPolicy = &RetryPolicy{
					Mode:           modelPatch.RetryPolicy.Mode,
					MaxRetries:     modelPatch.RetryPolicy.MaxRetries,
					InitialDelayMs: modelPatch.RetryPolicy.InitialDelayMs,
					MaxDelayMs:     modelPatch.RetryPolicy.MaxDelayMs,
					JitterRatio:    modelPatch.RetryPolicy.JitterRatio,
					RetryableCodes: modelPatch.RetryPolicy.RetryableCodes,
				}
			}
			if normalizeEffort(patch.Reasoning) != "off" {
				for effortID := range modelPatch.ReasoningEfforts {
					model.Efforts = append(model.Efforts, Effort{
						ID:   effortID,
						Name: effortDisplayName(effortID),
					})
				}
				sortEfforts(model.Efforts)
				model.DefaultEffort = normalizeEffort(patch.Reasoning)
				if !hasEffort(model.Efforts, model.DefaultEffort) {
					model.DefaultEffort = ""
				}
			}
			provider.Models = append(provider.Models, model)
		}
		for _, modelID := range unnamed {
			c.Failures = append(c.Failures, Failure{
				ID:      id + "/" + modelID,
				Name:    modelID,
				Message: "declares no api and the provider names no default, so its wire protocol is unknown",
			})
		}
		if len(provider.Models) == 0 {
			c.Failures = append(c.Failures, Failure{
				ID:      id,
				Name:    provider.Name,
				Message: "provider has no models",
			})
			continue
		}
		c.Providers = append(c.Providers, provider)
	}
	return nil
}

// normalize makes sure the advertised default is selectable. A patch may
// point at a provider dsh-go could not load (or no patch may set a default at
// all), and the web client cannot start a turn without one.
func (c *Catalog) normalize() {
	selection := c.Default
	if _, err := c.resolve(selection.Provider, selection.Model, selection.ReasoningEffort); err == nil {
		c.Default = selection
		return
	}
	for _, provider := range c.Providers {
		if len(provider.Models) == 0 {
			continue
		}
		model := provider.Models[0]
		c.Default = Selection{
			Provider:        provider.ID,
			Model:           model.ID,
			ReasoningEffort: model.DefaultEffort,
		}
		return
	}
}

// routeFailure is a route-resolution error in the shape the session log records:
// DSH's typed LlmError (packages/llm/llm/src/error.ts), carrying a failure code a
// reader can classify. A plain error would reach agent.failureOf as UNKNOWN.
func routeFailure(code, format string, args ...any) error {
	return &llm.Failure{Code: code, Message: fmt.Sprintf(format, args...)}
}

// Neutral failures a route resolution can answer with. Their messages are what
// a caller shows; callers that branch use errors.Is.
var (
	// ErrNoModelCatalog reports that no model catalog was configured.
	ErrNoModelCatalog = errors.New("no model catalog configured")
	// ErrNoModelSelection reports that no selection was given and the catalog
	// has no default to fill it from.
	ErrNoModelSelection = errors.New("no provider/model selection: the model catalog has no default model")
)

// Resolve validates a selection and fills in omitted parts from the default.
func (c *Catalog) Resolve(selection Selection) (Route, error) {
	if c == nil {
		return Route{}, ErrNoModelCatalog
	}
	providerID := strings.TrimSpace(selection.Provider)
	modelID := strings.TrimSpace(selection.Model)
	if providerID == "" {
		providerID = c.Default.Provider
	}
	if providerID == "" {
		return Route{}, ErrNoModelSelection
	}
	if modelID == "" {
		if providerID == c.Default.Provider {
			modelID = c.Default.Model
		} else {
			provider := c.provider(providerID)
			if provider == nil {
				provider = c.aliasProvider(providerID)
			}
			if provider == nil {
				return Route{}, routeFailure(llm.CodeNoAdapter, "no adapter registered for provider %q", providerID)
			}
			if len(provider.Models) == 0 {
				return Route{}, routeFailure(llm.CodeUnknownModel, "provider %q has no models", providerID)
			}
			modelID = provider.Models[0].ID
		}
	}
	return c.resolve(providerID, modelID, selection.ReasoningEffort)
}

func (c *Catalog) provider(id string) *Provider {
	for index := range c.Providers {
		if c.Providers[index].ID == id {
			return &c.Providers[index]
		}
	}
	return nil
}

// aliasProvider resolves a provider id that was recorded under a different
// spelling of the same upstream.
//
// DSH names a grouped gateway's routes `{shell}-{owned_by}` (see
// modelconfig/generate.go, DefaultShell). Sessions recorded before this
// catalog used that convention stored the bare `owned_by` name -- this machine
// has 109 such selections -- and `currentSelection` skips a selection it cannot
// resolve, falling back to the default model without saying so. Matching the
// bare name onto the prefixed route is what keeps those sessions on the route
// they chose.
//
// One direction only: the prefixed form is the real id and must resolve
// directly, so an alias is consulted only after the exact lookup failed.
func (c *Catalog) aliasProvider(id string) *Provider {
	for _, prefix := range providerShellPrefixes {
		if !strings.HasPrefix(id, prefix+"-") {
			continue
		}
		if provider := c.provider(strings.TrimPrefix(id, prefix+"-")); provider != nil {
			return provider
		}
	}
	// A bare name resolves to the prefixed route: this machine's session logs
	// hold `opencode`, `grok` and `commandcode` without the prefix.
	for index := range c.Providers {
		for _, prefix := range providerShellPrefixes {
			if c.Providers[index].ID == prefix+"-"+id {
				return &c.Providers[index]
			}
		}
	}
	return nil
}

// providerShellPrefixes are the route prefixes this catalog understands. It is
// the generator's own prefix plus the one historical sessions used, kept as a
// literal so a rename of DefaultShell does not silently drop old selections.
var providerShellPrefixes = []string{"llm-proxy"}

// HasProvider reports whether the catalog can serve the provider id.
func (c *Catalog) HasProvider(id string) bool { return c != nil && c.provider(id) != nil }

func (c *Catalog) resolve(providerID, modelID, effort string) (Route, error) {
	var (
		provider *Provider
		model    *Model
	)
	for index := range c.Providers {
		if c.Providers[index].ID == providerID {
			provider = &c.Providers[index]
			break
		}
	}
	if provider == nil {
		// A selection recorded under the other spelling of the same upstream.
		// Resolving it here rather than rejecting it is what keeps a session on
		// the route it chose instead of letting currentSelection fall back.
		provider = c.aliasProvider(providerID)
	}
	if provider == nil {
		return Route{}, routeFailure(llm.CodeNoAdapter, "no adapter registered for provider %q", providerID)
	}
	for index := range provider.Models {
		if provider.Models[index].ID == modelID {
			model = &provider.Models[index]
			break
		}
	}
	if model == nil {
		return Route{}, routeFailure(llm.CodeUnknownModel, "provider %q has no configured model %q", providerID, modelID)
	}
	effort = normalizeEffort(effort)
	if effort == "" {
		effort = model.DefaultEffort
	}
	if effort != "" && len(model.Efforts) > 0 && !hasEffort(model.Efforts, effort) {
		return Route{}, routeFailure(llm.CodeUnsupportedReasoningEffort, "provider %q model %q does not support reasoning effort %q", providerID, modelID, effort)
	}
	// A declared image budget is checked rather than clamped: a quantum above the
	// ceiling it rounds is a configuration mistake (DSH rejects it at load), and
	// silently repairing it would hide which numbers the file actually asked for.
	if err := model.ImageBudget.Validate(); err != nil {
		return Route{}, fmt.Errorf("%s/%s: %w", providerID, modelID, err)
	}
	window, windowInherited := c.contextWindowFor(provider, model)
	maxTokens, maxTokensInherited := c.maxTokensFor(provider, model)
	return Route{
		Selection: Selection{
			Provider:        provider.ID,
			Model:           model.ID,
			ReasoningEffort: effort,
		},
		ProviderName:           provider.Name,
		ModelName:              model.Name,
		Protocol:               effectiveProtocol(provider, model),
		BaseURL:                provider.BaseURL,
		APIKey:                 provider.APIKey,
		ContextWindow:          window,
		MaxTokens:              maxTokens,
		ContextWindowInherited: windowInherited,
		MaxTokensInherited:     maxTokensInherited,

		InputModalities: model.InputModalities,
		Efforts:         model.Efforts,
		ImageBudget:     model.ImageBudget,
		RetryPolicy:     model.retryPolicy(),
	}, nil
}

// effectiveProtocol names the wire one model is called on: its own declaration,
// then its route's default.
//
// This is the third of the same three-step shape as contextWindowFor and
// maxTokensFor, and it exists for the same reason: the fact belongs to the
// model, and the route only fills in when the model is silent. Empty means
// neither named one — the loader reports that per model rather than inventing a
// protocol, because a guessed wire is a request refused by whichever endpoint
// speaks a different one.
func effectiveProtocol(provider *Provider, model *Model) string {
	if protocol := strings.TrimSpace(model.Protocol); protocol != "" {
		return protocol
	}
	if provider == nil {
		return ""
	}
	return strings.TrimSpace(provider.Protocol)
}

// contextWindowFor sizes one model, DSH's resolution order: the model's own
// declaration, then its route's default, then the catalog's.
//
// The order deliberately has no "the catalog default model's window" step.
// Borrowing that number is how sixty-five routes with no declaration inherited
// a 30,000 window that one unrelated route had asked for, and compacted against
// it until a four-turn session had compacted four times.
//
// The second return reports whether the number was inherited, so a budget that
// later proves wrong can say which claim it made.
func (c *Catalog) contextWindowFor(provider *Provider, model *Model) (int, bool) {
	if model.ContextWindow > 0 {
		return model.ContextWindow, false
	}
	if provider.DefaultContextWindow > 0 {
		return provider.DefaultContextWindow, true
	}
	if c != nil && c.DefaultContextWindow > 0 {
		return c.DefaultContextWindow, true
	}
	return 0, false
}

// maxTokensFor sizes one model's output cap, by the same order.
//
// Zero means the route declared no cap, which the OpenAI protocols take as "no
// max_tokens field" and which is different from a cap of one token: a request
// clamped to one token is a request every provider rejects or truncates.
func (c *Catalog) maxTokensFor(provider *Provider, model *Model) (int, bool) {
	if model.MaxTokens > 0 {
		return model.MaxTokens, false
	}
	if provider.DefaultMaxTokens > 0 {
		return provider.DefaultMaxTokens, true
	}
	if c != nil && c.DefaultMaxTokens > 0 {
		return c.DefaultMaxTokens, true
	}
	return 0, false
}

// Single builds a catalog for the legacy single-route configuration.
func Single(provider, model, effort string) *Catalog {
	provider = strings.TrimSpace(provider)
	if provider == "" {
		provider = "deepseek"
	}
	model = strings.TrimSpace(model)
	if model == "" {
		model = "deepseek-chat"
	}
	effort = normalizeEffort(effort)
	return &Catalog{
		Default: Selection{Provider: provider, Model: model, ReasoningEffort: effort},
		Providers: []Provider{{
			ID:       provider,
			Name:     provider,
			Protocol: llm.ProtocolOpenAIChat,
			BaseURL:  llm.DefaultBaseURL,
			Models: []Model{{
				ID:            model,
				Name:          model,
				ContextWindow: DefaultContextWindow,
				DefaultEffort: effort,
			}},
		}},
	}
}

// Routes counts every servable provider/model pair.
func (c *Catalog) RouteCount() int {
	if c == nil {
		return 0
	}
	count := 0
	for _, provider := range c.Providers {
		count += len(provider.Models)
	}
	return count
}

func resolveAPIKey(patch providerPatch) string {
	if env := strings.TrimSpace(patch.APIKeyEnv); env != "" {
		return os.Getenv(env)
	}
	return strings.TrimSpace(patch.APIKey)
}

// protocolAliases folds the wire names another harness uses into the ones this
// encoder speaks.
//
// DSH spells Chat Completions `openai-completions`
// (packages/llm/llm-pi-ai/src/provider.ts PROTOCOLS) while this encoder has always
// called it `openai-chat`. Reading only the second spelling would treat a listing
// that adopted DSH's as "no opinion" — `groupProtocol` skips an unrecognized value
// — and the route would silently fall through to `openai-responses`, which is a
// protocol switch nobody asked for and nothing reports.
var protocolAliases = map[string]string{
	"openai-completions": llm.ProtocolOpenAIChat,
	// A gateway may name the shape rather than the endpoint; both describe the
	// same chat-completions wire.
	"openai-chat-completions": llm.ProtocolOpenAIChat,
	"chat-completions":        llm.ProtocolOpenAIChat,
}

// unsupportedProtocols names the wires a listing may advertise that this encoder
// cannot speak. Naming them is what turns a silent protocol fallback into a
// diagnostic: DSH also implements `google-generative-ai`, and a gateway serving
// those routes would otherwise be served through a wire it does not answer.
var unsupportedProtocols = map[string]string{
	"google-generative-ai": "Google Generative AI",
	"google-gemini":        "Google Generative AI",
}

func normalizeProtocol(value string) string {
	trimmed := strings.ToLower(strings.TrimSpace(value))
	if alias, ok := protocolAliases[trimmed]; ok {
		return alias
	}
	switch trimmed {
	case llm.ProtocolOpenAIChat:
		return llm.ProtocolOpenAIChat
	case llm.ProtocolAnthropicMessages:
		return llm.ProtocolAnthropicMessages
	case llm.ProtocolOpenAIResponses:
		return llm.ProtocolOpenAIResponses
	default:
		return ""
	}
}

// UnsupportedProtocolReason reports why a listing's protocol cannot be served.
//
// An empty result means the value is either supported or absent; a non-empty one
// is the sentence a warning carries, so a route that a gateway advertises on a
// wire this build does not implement is named instead of silently rerouted.
func UnsupportedProtocolReason(value string) string {
	name, ok := unsupportedProtocols[strings.ToLower(strings.TrimSpace(value))]
	if !ok {
		return ""
	}
	return fmt.Sprintf("%s is not implemented by this build's encoder", name)
}

func normalizeEffort(value string) string {
	value = strings.ToLower(strings.TrimSpace(value))
	if value == "none" {
		return "off"
	}
	return value
}

func effortDisplayName(id string) string {
	switch id {
	case "xhigh":
		return "Xhigh"
	case "":
		return ""
	default:
		return strings.ToUpper(id[:1]) + id[1:]
	}
}

func sortEfforts(efforts []Effort) {
	rank := func(id string) int {
		switch id {
		case "off":
			return 0
		case "minimal":
			return 1
		case "low":
			return 2
		case "medium":
			return 3
		case "high":
			return 4
		case "xhigh":
			return 5
		case "max":
			return 6
		default:
			return 7
		}
	}
	sort.SliceStable(efforts, func(i, j int) bool {
		left, right := rank(efforts[i].ID), rank(efforts[j].ID)
		if left != right {
			return left < right
		}
		return efforts[i].ID < efforts[j].ID
	})
}

func hasEffort(efforts []Effort, id string) bool {
	if id == "" {
		return true
	}
	for _, effort := range efforts {
		if effort.ID == id {
			return true
		}
	}
	return false
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if strings.TrimSpace(value) != "" {
			return strings.TrimSpace(value)
		}
	}
	return ""
}

func derefNode(node *yaml.Node) *yaml.Node {
	for node != nil && (node.Kind == yaml.DocumentNode || node.Kind == yaml.AliasNode) {
		if len(node.Content) == 0 {
			return nil
		}
		if node.Kind == yaml.AliasNode {
			node = node.Alias
			continue
		}
		node = node.Content[0]
	}
	return node
}

func mappingValue(node *yaml.Node, key string) *yaml.Node {
	node = derefNode(node)
	if node == nil || node.Kind != yaml.MappingNode {
		return nil
	}
	for index := 0; index+1 < len(node.Content); index += 2 {
		if node.Content[index].Value == key {
			return node.Content[index+1]
		}
	}
	return nil
}

// DefaultContextWindow is the capacity the legacy single-route configuration
// assumes. It is deliberately not the catalog-wide default: `Single()` predates
// the patch, and raising its window would change the compaction threshold of
// every deployment that still runs with no patch at all.
const DefaultContextWindow = 128000

// DefaultLiveContextWindow is the capacity a patch-routed model inherits when
// neither it nor its route declares one, DSH's `DEFAULT_CONTEXT_WINDOW`
// (packages/llm/llm-pi-ai/src/config.ts:82).
//
// The two defaults differ because the deployments differ: the gateway catalog
// describes megatoken routes, and assuming 128,000 for one of them compacts a
// session at an eighth of the capacity the provider granted. Assuming a
// capacity at all is what keeps automatic compaction working, since a window of
// zero measures no pressure and a long session would start failing instead of
// being compacted.
const DefaultLiveContextWindow = 1_000_000

// DefaultLiveMaxTokens is the output capability a patch-routed model inherits
// when neither it nor its route declares one, DSH's `DEFAULT_MAX_TOKENS`
// (packages/llm/llm-pi-ai/src/config.ts:85).
//
// A model with no cap sends no cap: the OpenAI protocols then apply the
// provider's own ceiling. The Anthropic Messages protocol requires the field,
// so its encoder keeps `anthropicDefaultMaxTokens` as its last resort rather
// than inventing one here.
const DefaultLiveMaxTokens = 128_000

// AcceptsImage reports whether this model declared the image modality.
//
// Undeclared is not "no": the catalog is generated from a gateway that does not
// publish modalities, so refusing every undeclared route would break screenshots
// on all of them. A route that truly cannot read an image says so, and the
// provider is the authority that answers.
func (m Model) AcceptsImage() bool { return declaresModality(m.InputModalities, "image") }

// AcceptsImage reports whether this route's model declared the image modality.
func (r Route) AcceptsImage() bool { return declaresModality(r.InputModalities, "image") }

// declaresModality interprets the declared set, treating "no declaration" as
// capable and an explicit list as authoritative.
func declaresModality(modalities []string, want string) bool {
	if len(modalities) == 0 {
		return true
	}
	for _, modality := range modalities {
		if strings.EqualFold(strings.TrimSpace(modality), want) {
			return true
		}
	}
	return false
}

// Normalize re-points the default at a route the catalog can still serve. It is
// exported because a live overlay can replace the provider a saved default named.
func (c *Catalog) Normalize() { c.normalize() }
