// Package llm is a small streaming client for the three wire protocols used by
// DSH: OpenAI chat completions, Anthropic messages, and OpenAI responses.
package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// DefaultBaseURL is the DeepSeek OpenAI-compatible endpoint.
const DefaultBaseURL = "https://api.deepseek.com/v1"

// defaultResponseHeaderTimeout bounds the wait for a provider's response
// headers when Config.ResponseHeaderTimeout leaves it zero. Four minutes sits
// above llm-proxy's three-minute default, so a proxied stall fails at the
// proxy with 504 upstream_timeout instead of here; a direct provider that
// accepts the connection and never answers is caught here.
const defaultResponseHeaderTimeout = 4 * time.Minute

// Wire protocols supported by the client.
const (
	// ProtocolOpenAIChat is the OpenAI-compatible /chat/completions protocol.
	ProtocolOpenAIChat = "openai-chat"
	// ProtocolAnthropicMessages is the Anthropic /v1/messages protocol, which
	// local llm-proxy deployments commonly expose for DeepSeek models.
	ProtocolAnthropicMessages = "anthropic-messages"
	// ProtocolOpenAIResponses is the OpenAI /v1/responses protocol used by the
	// Codex, AIS gateway, and Grok routes behind llm-proxy.
	ProtocolOpenAIResponses = "openai-responses"
)

// Config configures a Client.
type Config struct {
	BaseURL  string
	APIKey   string
	Model    string
	Protocol string
	// Provider names the route this client speaks for. It decides provider-specific
	// attribution headers (OpenCode requires its own session header); empty means
	// only the generic headers are sent.
	Provider string
	// SupportsFinishReason is the provider compat flag DSH reads from
	// `model.compat.supportsFinishReason`: when a provider is known to always send
	// a chat completion's finish_reason, a stream that ends without one was cut
	// short and is a TRANSPORT failure rather than an implied "stop". Off by
	// default, which keeps providers that legitimately omit it working.
	SupportsFinishReason bool
	HTTPClient           *http.Client
	// ResponseHeaderTimeout bounds how long a request waits for the provider's
	// response headers before it counts as a transport failure. Zero applies
	// defaultResponseHeaderTimeout. It leaves the body unguarded: a stream that
	// has started keeps reading under HTTPClient's own Timeout (10 minutes), so
	// a server that accepts the connection and never answers fails in four
	// minutes instead of holding the step for ten.
	ResponseHeaderTimeout time.Duration
	// Headers are added to every request.
	Headers map[string]string
	// AuthHeader names how this route expects its credential, because the protocol and the gateway
	// are different things: an Anthropic-shaped BODY sent to an OpenAI-style gateway wants
	// `Authorization: Bearer`, not `x-api-key`. Empty keeps the protocol's own convention, which is
	// what a direct provider needs.
	AuthHeader string
	// Logf reports a refused request with its URL and credential state. A packed client that cannot
	// reach its gateway otherwise fails as one opaque line in the UI, with nothing to say whether the
	// token was missing, the path was wrong, or the gateway refused it.
	Logf func(format string, args ...any)
}

// logf reports one diagnostic without requiring every caller to supply a logger.
func (c *Client) logf(format string, args ...any) {
	if c == nil || c.cfg.Logf == nil {
		return
	}
	c.cfg.Logf(format, args...)
}

// Auth header spellings a route may declare.
const (
	// AuthHeaderBearer sends `Authorization: Bearer <key>`.
	AuthHeaderBearer = "bearer"
	// AuthHeaderXAPIKey sends `x-api-key: <key>`, the Anthropic convention.
	AuthHeaderXAPIKey = "x-api-key"
)

// credentialState describes what this client would present, without printing the secret.
func credentialState(cfg Config) string {
	if strings.TrimSpace(cfg.APIKey) == "" {
		return "none"
	}
	if credentialHeaderFor(cfg) == AuthHeaderXAPIKey {
		return "x-api-key set"
	}
	return "bearer set"
}

// credentialHeaderFor decides how the credential is presented.
//
// A declared AuthHeader wins: the body format says nothing about how a gateway authenticates, and an
// Anthropic-shaped body sent to an OpenAI-style proxy must still present a bearer token. Without a
// declaration the protocol's own convention stands, so a direct provider keeps working.
func credentialHeaderFor(cfg Config) string {
	switch strings.TrimSpace(cfg.AuthHeader) {
	case AuthHeaderBearer:
		return AuthHeaderBearer
	case AuthHeaderXAPIKey:
		return AuthHeaderXAPIKey
	}
	if cfg.Protocol == ProtocolAnthropicMessages {
		return AuthHeaderXAPIKey
	}
	return AuthHeaderBearer
}

// ToolDef is one model-facing tool definition.
type ToolDef struct {
	// The JSON names are part of the durable record, not a style choice: the
	// session log stores the tool schemas a request actually used, and the page
	// reads them back to decide which calls it can answer. A field that
	// serializes as "Parameters" is invisible to a reader looking for
	// "parameters", so a question would look like it has no wait window.
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
	// Timeout budgets one call, the way DSH's `ToolDefinition.timeoutMs` does:
	// enforced by the executor, never sent to the model (its JSON tag keeps it out
	// of the recorded request frame), and declared only by a tool that can be slow
	// and honours its context. Zero means no deadline.
	Timeout time.Duration `json:"-"`
}

// ToolCall is one model-requested tool invocation. Arguments is the raw JSON
// string produced by the model.
type ToolCall struct {
	ID        string
	Name      string
	Arguments string
}

// ContentBlock is one assistant content block. Signature is adapter replay
// metadata for reasoning blocks and is never written into durable content.
type ContentBlock struct {
	Type      string `json:"type"`
	Text      string `json:"text,omitempty"`
	ID        string `json:"id,omitempty"`
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	Signature string `json:"-"`
}

// MarshalJSON emits the exact DSH content-block wire shape.
func (b ContentBlock) MarshalJSON() ([]byte, error) {
	out := map[string]any{"type": b.Type}
	switch b.Type {
	case "text", "reasoning":
		out["text"] = b.Text
	case "tool-call":
		out["id"] = b.ID
		out["name"] = b.Name
		out["arguments"] = b.Arguments
	default:
		if b.Text != "" {
			out["text"] = b.Text
		}
	}
	return json.Marshal(out)
}

// Image is one model-visible inline image. Data is the encoded file content;
// providers receive it as base64 or a data URL.
type Image struct {
	MediaType string
	Data      []byte
	Name      string
}

// Message is one model-visible history message. Blocks carries assistant
// content in order; Content is used for plain text roles. Images carries
// multimodal attachments for user and tool messages.
type Message struct {
	Role       string
	Content    string
	Blocks     []ContentBlock
	Images     []Image
	ToolCallID string
	IsError    bool
	Provider   string
	Model      string
	Replay     json.RawMessage
	// PrefixDigest is the request-prefix digest recorded with this assistant
	// message's response. A signed thinking block may only be replayed while the
	// reconstructed prefix still has this digest (DSH's prefix-binding).
	PrefixDigest string
}

// CodeContextWindowExceeded is the failure code for a prompt larger than the
// model's window: DSH's CONTEXT_WINDOW_EXCEEDED, the one request failure the turn
// loop recovers from by compacting.
const CodeContextWindowExceeded = "CONTEXT_WINDOW_EXCEEDED"

// Route-resolution failure codes, DSH's LLM_FAILURE_CODES
// (packages/llm/llm/src/error.ts). Keeping DSH's names means a reader and a
// client classify the same failure the same way instead of seeing UNKNOWN.
const (
	CodeNoAdapter                  = "NO_ADAPTER"
	CodeUnknownModel               = "UNKNOWN_MODEL"
	CodeUnsupportedReasoningEffort = "UNSUPPORTED_REASONING_EFFORT"
)

// Request is one completion request.
type Request struct {
	Model           string
	Messages        []Message
	Tools           []ToolDef
	ReasoningEffort string
	MaxTokens       int
	// ModelMaxTokens is the resolved model's declared output capability, DSH's
	// `model.maxTokens`. MaxTokens is what this call asked for and always wins; a
	// protocol that must state a cap (Anthropic Messages requires max_tokens)
	// falls back to this value when the call names none, so the provider default
	// never becomes the ceiling by accident.
	ModelMaxTokens int
	Temperature    *float64
	// SessionID lets a proxy bill and route per conversation. It is attribution,
	// not state: a provider that ignores it still answers correctly.
	SessionID string
	// Purpose classifies an auxiliary call, DSH's `GenerateOptions.purpose`. An
	// ordinary conversation request leaves it empty; a compaction sets
	// `PurposeCompaction` so the deployment can see, bill and rate-limit the call
	// that is nobody's turn. It is model-hidden: adapters turn it into transport
	// metadata, never into prompt text.
	Purpose string
}

// PurposeCompaction marks the summarization call one compaction makes.
const PurposeCompaction = "compaction"

// Usage is token accounting for one completion.
type Usage struct {
	InputTokens      int `json:"inputTokens"`
	OutputTokens     int `json:"outputTokens"`
	CacheReadTokens  int `json:"cacheReadTokens"`
	CacheWriteTokens int `json:"cacheWriteTokens"`
	TotalTokens      int `json:"totalTokens"`
	ReasoningTokens  int `json:"reasoningTokens,omitempty"`
}

// Completion is a finished model answer assembled from its stream.
type Completion struct {
	Text         string
	Reasoning    string
	Blocks       []ContentBlock
	ToolCalls    []ToolCall
	Model        string
	FinishReason string
	Usage        Usage
	Replay       json.RawMessage
}

// Chunk is one exact DSH StreamChunk. Only the fields owned by the chunk type
// are serialized.
type Chunk struct {
	Type           string
	Index          int
	BlockType      string
	Text           string
	ID             string
	Name           string
	HasName        bool
	ArgumentsDelta string
	Block          *ContentBlock
	Usage          *Usage
	Reason         string
	ReplayState    json.RawMessage
	Model          string
}

// MarshalJSON emits the exact DSH StreamChunk wire shape.
func (c Chunk) MarshalJSON() ([]byte, error) {
	out := map[string]any{"type": c.Type}
	switch c.Type {
	case "block-start":
		out["index"] = c.Index
		out["blockType"] = c.BlockType
	case "text-delta":
		out["index"] = c.Index
		out["text"] = c.Text
	case "reasoning-delta":
		out["index"] = c.Index
		out["text"] = c.Text
	case "tool-call-delta":
		out["index"] = c.Index
		out["id"] = c.ID
		if c.HasName {
			out["name"] = c.Name
		}
		out["argumentsDelta"] = c.ArgumentsDelta
	case "block-end":
		out["index"] = c.Index
		out["block"] = c.Block
	case "usage":
		out["usage"] = c.Usage
	case "finish":
		out["reason"] = map[string]any{"kind": normalizeFinishReason(c.Reason)}
		if len(c.ReplayState) > 0 {
			out["replayState"] = json.RawMessage(c.ReplayState)
		}
	default:
		return nil, fmt.Errorf("unknown chunk type %q", c.Type)
	}
	return json.Marshal(out)
}

// normalizeFinishReason maps provider-specific stop reasons onto the kinds the
// DSH stream contract defines.
func normalizeFinishReason(reason string) string {
	switch reason {
	case "tool_calls", "tool_use", "function_call", "tool-calls":
		return "tool-calls"
	case "length", "max_tokens", "max_output_tokens", "max-tokens":
		return "max-tokens"
	case "aborted":
		return "aborted"
	case "error":
		return "error"
	default:
		return "stop"
	}
}

// Failure describes a failed call in the shape the session log records.
type Failure struct {
	Code string `json:"code"`
	// ProviderCode is the provider's own error code when it named one. It is
	// diagnostic only: Code is the canonical failure code the runtime acts on, so
	// a gateway's private spelling cannot change retryability. A provider code is
	// promoted into Code only when it names a condition this package recognizes.
	ProviderCode string `json:"providerCode,omitempty"`
	Message      string `json:"message"`
	StatusCode   int    `json:"-"`
	// RetryAfterMs is the wait the provider itself asked for (a Retry-After
	// header), or zero when it named none. The retry policy honours it up to its
	// own ceiling.
	RetryAfterMs int64 `json:"-"`
	// OffloadImages is how many of the oldest images the provider requires to be
	// replaced before it will accept the request. Zero means it did not ask.
	OffloadImages int `json:"offloadImages,omitempty"`
	// RawResponse is what the provider actually sent, capped, when a caller asked to
	// keep it. A code alone cannot tell "the provider returned nothing" from "it
	// returned something this build discarded", and those two have different fixes:
	// one is theirs, the other is ours.
	//
	// Empty for ordinary calls. Only a caller that must diagnose a failure opts in,
	// because the body can be large and is not worth keeping per request.
	RawResponse string `json:"-"`
}

// Error implements error.
func (f *Failure) Error() string {
	if f == nil {
		return ""
	}
	if f.StatusCode != 0 {
		return fmt.Sprintf("%s (http %d)", f.Message, f.StatusCode)
	}
	return f.Message
}

// Client calls an OpenAI-compatible chat completions endpoint.
type Client struct {
	cfg Config
}

// New builds a client, applying defaults.
func New(cfg Config) *Client {
	if strings.TrimSpace(cfg.BaseURL) == "" {
		cfg.BaseURL = DefaultBaseURL
	}
	cfg.BaseURL = strings.TrimRight(cfg.BaseURL, "/")
	if cfg.Protocol == "" {
		cfg.Protocol = ProtocolOpenAIChat
	}
	if cfg.HTTPClient == nil {
		headerTimeout := cfg.ResponseHeaderTimeout
		if headerTimeout <= 0 {
			headerTimeout = defaultResponseHeaderTimeout
		}
		transport := http.DefaultTransport.(*http.Transport).Clone()
		transport.ResponseHeaderTimeout = headerTimeout
		cfg.HTTPClient = &http.Client{Timeout: 10 * time.Minute, Transport: transport}
	}
	return &Client{cfg: cfg}
}

// Model returns the configured default model.
func (c *Client) Model() string { return c.cfg.Model }

// Complete consumes one streaming completion and returns the whole answer.
func (c *Client) Complete(ctx context.Context, req Request) (Completion, error) {
	// A convenience caller has no session to record a retry in, so it applies the
	// default policy itself. The agent does not use this path: it needs the retry
	// recorded (see agent/retry.go), so it drives Stream attempt by attempt.
	policy := DefaultRetryPolicy()
	for retry := 0; ; retry++ {
		completion, err := c.Stream(ctx, req, nil)
		if err == nil {
			return completion, nil
		}
		if ctx.Err() != nil {
			return completion, err
		}
		failure, ok := err.(*Failure)
		if !ok || !failure.Retryable(policy) || !policy.Allowed(retry+1) {
			return completion, err
		}
		delay, wait := policy.Delay(retry+1, failure.RetryAfterMs, SampleJitter())
		if !wait {
			return completion, err
		}
		select {
		case <-ctx.Done():
			return completion, err
		case <-time.After(delay):
		}
	}
}

func errorMessage(payload []byte, status string) string {
	var parsed struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
		Message string `json:"message"`
	}
	if err := json.Unmarshal(payload, &parsed); err == nil {
		if parsed.Error.Message != "" {
			return parsed.Error.Message
		}
		if parsed.Message != "" {
			return parsed.Message
		}
	}
	text := strings.TrimSpace(string(payload))
	if text == "" {
		return status
	}
	if len(text) > 400 {
		text = text[:400]
	}
	return text
}

type anthropicUsage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
}

type anthropicEvent struct {
	Type    string `json:"type"`
	Message *struct {
		Model string          `json:"model"`
		Usage *anthropicUsage `json:"usage"`
	} `json:"message"`
	ContentBlock *struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content_block"`
	Delta *struct {
		Type       string `json:"type"`
		Text       string `json:"text"`
		Thinking   string `json:"thinking"`
		StopReason string `json:"stop_reason"`
	} `json:"delta"`
	Usage *anthropicUsage `json:"usage"`
	Error *struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

func mergeAnthropicUsage(target *Usage, source *anthropicUsage) {
	if source == nil {
		return
	}
	if source.InputTokens != 0 {
		target.InputTokens = source.InputTokens
	}
	if source.OutputTokens != 0 {
		target.OutputTokens = source.OutputTokens
	}
	if source.CacheReadInputTokens != 0 {
		target.CacheReadTokens = source.CacheReadInputTokens
	}
	if source.CacheCreationInputTokens != 0 {
		target.CacheWriteTokens = source.CacheCreationInputTokens
	}
	// Anthropic reports the four counts separately and never sends an aggregate,
	// so the total is their sum — the whole call's prompt plus answer. DSH derives
	// it the same way (llm-deepseek/src/translate.ts: totalTokens = input +
	// output + cacheRead + cacheWrite), and the meter's disjoint-bucket sum has to
	// agree with it.
	if target.InputTokens != 0 || target.OutputTokens != 0 {
		target.TotalTokens = target.InputTokens + target.OutputTokens +
			target.CacheReadTokens + target.CacheWriteTokens
	}
}
