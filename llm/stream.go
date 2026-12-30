package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"
)

var errStopStream = errors.New("stream done")

// Stream performs one streaming completion. emit, when non-nil, receives each
// canonical DSH chunk in order. A retry is only attempted when no chunk has
// been emitted yet.
func (c *Client) Stream(ctx context.Context, req Request, emit func(Chunk) error) (Completion, error) {
	if req.Model == "" {
		req.Model = c.cfg.Model
	}
	switch c.cfg.Protocol {
	case ProtocolOpenAIChat, ProtocolAnthropicMessages, ProtocolOpenAIResponses:
	default:
		return Completion{}, &Failure{Code: "INVALID_REQUEST", Message: "unknown protocol: " + c.cfg.Protocol}
	}
	if c.cfg.Protocol == ProtocolAnthropicMessages && len(req.Messages) == 0 {
		return Completion{}, &Failure{Code: "INVALID_REQUEST", Message: "messages must not be empty"}
	}
	encoded, err := c.encodeStreamRequest(req)
	if err != nil {
		return Completion{}, err
	}
	return c.consumeStream(ctx, req, bytes.NewReader(encoded), emit)
}

func (c *Client) consumeStream(ctx context.Context, req Request, body io.Reader, emit func(Chunk) error) (Completion, error) {
	var acc streamAccumulator
	emitted := 0
	deliver := func(chunk Chunk) error {
		acc.accept(chunk)
		emitted++
		if emit != nil {
			if err := emit(chunk); err != nil {
				return err
			}
		}
		return nil
	}
	// One attempt per call. The retry loop belongs to the caller, which owns the
	// session and can record why an attempt was repeated; a retry decided down here
	// would be invisible in the log. See agent/retry.go for that loop.
	if _, err := c.streamOnce(ctx, body, req.SessionID, req.Purpose, deliver); err != nil {
		if ctx.Err() != nil {
			return acc.completion(), ctx.Err()
		}
		return acc.completion(), err
	}
	completion := acc.completion()
	if !hasVisibleContent(completion) {
		return Completion{}, &Failure{Code: "EMPTY_RESPONSE", Message: "model returned no content"}
	}
	return completion, nil
}

func (c *Client) streamOnce(ctx context.Context, body io.Reader, sessionID, purpose string, emit func(Chunk) error) (bool, error) {
	path := "/chat/completions"
	switch c.cfg.Protocol {
	case ProtocolAnthropicMessages:
		path = "/messages"
	case ProtocolOpenAIResponses:
		path = "/responses"
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, c.cfg.BaseURL+path, body)
	if err != nil {
		return false, &Failure{Code: "INVALID_REQUEST", Message: err.Error()}
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Accept", "text/event-stream")
	// The header follows credentialHeaderFor, not the body format: a route that declares `bearer` must
	// present a bearer token even when its body is Anthropic-shaped, or the gateway answers 401 to a
	// credential it would have accepted in the other header.
	if c.cfg.APIKey != "" {
		if credentialHeaderFor(c.cfg) == AuthHeaderXAPIKey {
			request.Header.Set("x-api-key", c.cfg.APIKey)
		} else {
			request.Header.Set("Authorization", "Bearer "+c.cfg.APIKey)
		}
	}
	if c.cfg.Protocol == ProtocolAnthropicMessages {
		request.Header.Set("anthropic-version", "2023-06-01")
	}
	// An auxiliary call names itself on the wire, the way DSH's deepseek adapter
	// does (`x-deepseek-harness-compact`). It is metadata only: the prompt is
	// untouched, so a provider or proxy that ignores it behaves exactly as before.
	if purpose == PurposeCompaction {
		request.Header.Set("x-deepseek-harness-compact", "1")
	}
	for key, value := range c.cfg.Headers {
		request.Header.Set(key, value)
	}
	// Attribution headers, so an upstream proxy can attribute a request to a
	// conversation without parsing the body. Configured headers win: a deployment
	// that sets its own value has a reason to.
	setIfAbsent(request.Header, agentRunnerHeader, agentRunnerValue)
	if sessionID != "" {
		setIfAbsent(request.Header, dshSessionHeader, sessionID)
		if usesOpenCodeSessionHeader(c.cfg.Provider) {
			setIfAbsent(request.Header, opencodeSessionHeader, sessionID)
		}
	}
	response, err := c.cfg.HTTPClient.Do(request)
	if err != nil {
		if ctx.Err() != nil {
			return false, ctx.Err()
		}
		return true, &Failure{Code: "TRANSPORT", Message: err.Error()}
	}
	defer response.Body.Close()
	if response.StatusCode < 200 || response.StatusCode >= 300 {
		payload, _ := io.ReadAll(io.LimitReader(response.Body, 64*1024))
		// Which endpoint refused, and whether this client even presented a credential. A 401 alone
		// cannot distinguish "the gateway rejected our token" from "the request went to the wrong
		// path" or "we sent no credential at all", and those have different fixes.
		c.logf("llm: %s %s -> %d (credential=%s) %s",
			http.MethodPost, c.cfg.BaseURL+path, response.StatusCode,
			credentialState(c.cfg), strings.TrimSpace(string(payload)))
		// The code names the condition, not the transport: the retry policy is a
		// set of failure codes (RATE_LIMIT, SERVER, TIMEOUT), so reporting every
		// non-2xx as one "HTTP_ERROR" would leave the policy nothing to match and
		// silently disable retries.
		failure := &Failure{
			Code:         failureCodeForStatus(response.StatusCode),
			Message:      errorMessage(payload, response.Status),
			StatusCode:   response.StatusCode,
			RetryAfterMs: retryAfterMs(response.Header.Get("Retry-After")),
		}
		// A provider that names a condition this runtime knows keeps that canonical
		// name; any other code is diagnostic. A gateway's private spelling must not
		// hide the retryability the HTTP status already expresses: llm-proxy answers
		// a reset with 502 and "upstream_reset", which is a SERVER failure (and
		// retryable), not a condition the caller can satisfy.
		if providerCode, offloadImages := providerFailure(payload); providerCode != "" {
			failure.ProviderCode = providerCode
			failure.OffloadImages = offloadImages
			if code, ok := canonicalProviderCode(providerCode); ok {
				failure.Code = code
			}
		}
		// The overflow condition outranks the provider's own spelling: it is the
		// one 4xx the turn loop can answer by compacting.
		if contextWindowExceeded(failure.Message) {
			failure.Code = CodeContextWindowExceeded
		}
		return retryableStatus(response.StatusCode), failure
	}
	contentType := response.Header.Get("Content-Type")
	jsonBody := strings.Contains(contentType, "application/json")
	switch c.cfg.Protocol {
	case ProtocolAnthropicMessages:
		if jsonBody {
			return false, decodeAnthropicJSONAnswer(ctx, response.Body, emit)
		}
		return decodeAnthropicStream(ctx, response.Body, emit)
	case ProtocolOpenAIResponses:
		if jsonBody {
			return false, decodeResponsesJSONAnswer(ctx, response.Body, emit)
		}
		return decodeResponsesStream(ctx, response.Body, emit)
	default:
		if jsonBody {
			return false, decodeChatJSONAnswer(ctx, response.Body, emit)
		}
		return decodeChatStream(ctx, response.Body, emit, c.cfg.SupportsFinishReason)
	}
}

func hasVisibleContent(c Completion) bool {
	if c.Text != "" || c.Reasoning != "" || len(c.ToolCalls) > 0 {
		return true
	}
	for _, block := range c.Blocks {
		if block.Type == "tool-call" || block.Text != "" {
			return true
		}
	}
	return false
}

// ---------------------------------------------------------------- assembler

type streamAccumulator struct {
	order          []int
	blocks         map[int]*ContentBlock
	text           strings.Builder
	reasoning      strings.Builder
	toolCalls      []ToolCall
	model          string
	finish         string
	usage          Usage
	replay         json.RawMessage
	reasoningBlock bool
}

func (a *streamAccumulator) block(index int, typ string) *ContentBlock {
	if a.blocks == nil {
		a.blocks = map[int]*ContentBlock{}
	}
	block, ok := a.blocks[index]
	if !ok {
		block = &ContentBlock{Type: typ}
		a.blocks[index] = block
		a.order = append(a.order, index)
	}
	if block.Type == "" {
		block.Type = typ
	}
	if block.Type == "reasoning" {
		a.reasoningBlock = true
	}
	return block
}

func (a *streamAccumulator) accept(chunk Chunk) {
	switch chunk.Type {
	case "block-start":
		a.block(chunk.Index, chunk.BlockType)
	case "text-delta":
		a.block(chunk.Index, "text").Text += chunk.Text
		a.text.WriteString(chunk.Text)
	case "reasoning-delta":
		a.block(chunk.Index, "reasoning").Text += chunk.Text
		a.reasoning.WriteString(chunk.Text)
	case "tool-call-delta":
		block := a.block(chunk.Index, "tool-call")
		if chunk.ID != "" {
			block.ID = chunk.ID
		}
		if chunk.HasName {
			block.Name = chunk.Name
		}
		block.Arguments += chunk.ArgumentsDelta
	case "block-end":
		if chunk.Block == nil {
			return
		}
		block := a.block(chunk.Index, chunk.Block.Type)
		if chunk.Block.Type != "" {
			block.Type = chunk.Block.Type
		}
		if chunk.Block.Text != "" {
			block.Text = chunk.Block.Text
		}
		if chunk.Block.ID != "" {
			block.ID = chunk.Block.ID
		}
		if chunk.Block.Name != "" {
			block.Name = chunk.Block.Name
		}
		if chunk.Block.Arguments != "" {
			block.Arguments = chunk.Block.Arguments
		}
		if chunk.Block.Signature != "" {
			block.Signature = chunk.Block.Signature
		}
		if block.Type == "reasoning" {
			a.reasoningBlock = true
		}
	case "usage":
		if chunk.Usage != nil {
			a.usage = *chunk.Usage
		}
	case "finish":
		a.finish = chunk.Reason
		if chunk.Model != "" {
			a.model = chunk.Model
		}
		if len(chunk.ReplayState) > 0 {
			a.replay = append(json.RawMessage(nil), chunk.ReplayState...)
		}
	}
}

func (a *streamAccumulator) completion() Completion {
	result := Completion{
		Text:         a.text.String(),
		Reasoning:    a.reasoning.String(),
		Model:        a.model,
		FinishReason: normalizeFinishReason(a.finish),
		Usage:        a.usage,
		Replay:       append(json.RawMessage(nil), a.replay...),
	}
	// Keep every block the provider opened, including empty text or reasoning
	// blocks. The durable replay envelope carries one entry per block, so
	// dropping an empty block here would shift that alignment.
	all := make([]ContentBlock, 0, len(a.order))
	for _, index := range a.order {
		block := a.blocks[index]
		if block == nil {
			continue
		}
		all = append(all, *block)
	}
	if result.Reasoning != "" && !a.reasoningBlock {
		all = append(all, ContentBlock{Type: "reasoning", Text: result.Reasoning})
	}
	if result.FinishReason == "max-tokens" {
		// A truncated tool call was never fully streamed and cannot be
		// executed, so drop it from both content and replay metadata.
		for _, block := range all {
			if block.Type != "tool-call" {
				result.Blocks = append(result.Blocks, block)
			}
		}
	} else {
		result.Blocks = all
	}
	for _, block := range result.Blocks {
		if block.Type == "tool-call" {
			result.ToolCalls = append(result.ToolCalls, ToolCall{ID: block.ID, Name: block.Name, Arguments: block.Arguments})
		}
	}
	result.Replay = replayForBlocks(a.replay, all, result.FinishReason)
	if result.FinishReason == "" {
		result.FinishReason = "stop"
	}
	return result
}

// replayForBlocks prunes per-block replay entries in step with the emitted
// blocks. An envelope whose entries do not align with the blocks seen on the
// wire is omitted rather than replayed against the wrong content.
func replayForBlocks(replay json.RawMessage, all []ContentBlock, finish string) json.RawMessage {
	if len(replay) == 0 {
		return nil
	}
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(replay, &envelope); err != nil {
		return append(json.RawMessage(nil), replay...)
	}
	rawBlocks, ok := envelope["blocks"]
	if !ok || string(rawBlocks) == "null" {
		return append(json.RawMessage(nil), replay...)
	}
	var entries []json.RawMessage
	if err := json.Unmarshal(rawBlocks, &entries); err != nil {
		return append(json.RawMessage(nil), replay...)
	}
	if len(entries) != len(all) {
		return nil
	}
	if finish != "max-tokens" {
		return append(json.RawMessage(nil), replay...)
	}
	kept := make([]json.RawMessage, 0, len(entries))
	for i, entry := range entries {
		if all[i].Type != "tool-call" {
			kept = append(kept, entry)
		}
	}
	if len(kept) == len(entries) {
		return append(json.RawMessage(nil), replay...)
	}
	encoded, err := json.Marshal(kept)
	if err != nil {
		return nil
	}
	envelope["blocks"] = encoded
	out, err := json.Marshal(envelope)
	if err != nil {
		return nil
	}
	return out
}

// --------------------------------------------------------------------- SSE

// isStreamDone reports the OpenAI-compatible end-of-stream sentinel.
//
// Every protocol here may be served by a gateway that appends it, so the check
// lives in one place rather than in each event parser: a parser that never
// learned it reported a completed response as a malformed chunk, which is how a
// working /v1/responses route looked like a broken model.
func isStreamDone(payload []byte) bool {
	return string(bytes.TrimSpace(payload)) == "[DONE]"
}

func readSSE(ctx context.Context, body io.Reader, handle func([]byte) error) error {
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 64*1024), 16*1024*1024)
	var data []string
	dispatch := func() error {
		if len(data) == 0 {
			return nil
		}
		payload := strings.Join(data, "\n")
		data = data[:0]
		return handle([]byte(payload))
	}
	for scanner.Scan() {
		if err := ctx.Err(); err != nil {
			return err
		}
		line := strings.TrimSuffix(scanner.Text(), "\r")
		if line == "" {
			if err := dispatch(); err != nil {
				if errors.Is(err, errStopStream) {
					return nil
				}
				return err
			}
			continue
		}
		if strings.HasPrefix(line, ":") {
			continue
		}
		field, value, ok := strings.Cut(line, ":")
		if !ok || field != "data" {
			continue
		}
		value = strings.TrimPrefix(value, " ")
		if len(data) > 0 {
			if err := dispatch(); err != nil {
				if errors.Is(err, errStopStream) {
					return nil
				}
				return err
			}
		}
		data = append(data, value)
	}
	if err := scanner.Err(); err != nil {
		// A dropped connection is a transport failure, the code DSH's retry policy
		// names and retries by default. A private code here is how a network blip
		// silently escaped the retry whitelist and killed the turn.
		return &Failure{Code: "TRANSPORT", Message: err.Error()}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := dispatch(); err != nil && !errors.Is(err, errStopStream) {
		return err
	}
	return nil
}

// ------------------------------------------------------------- OpenAI chat

type wireChatToolCall struct {
	Index    int    `json:"index"`
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// wireChatUsage is the usage block an OpenAI-compatible endpoint reports.
//
// `prompt_tokens` is the aggregate prompt size: it folds both cache buckets in.
// `prompt_cache_miss_tokens` is the uncached remainder, not a cache write.
type wireChatUsage struct {
	PromptTokens      int `json:"prompt_tokens"`
	CompletionTokens  int `json:"completion_tokens"`
	TotalTokens       int `json:"total_tokens"`
	PromptCacheHit    int `json:"prompt_cache_hit_tokens"`
	PromptCacheMiss   int `json:"prompt_cache_miss_tokens"`
	CompletionDetails *struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
	PromptDetails *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

type wireChatChunk struct {
	Model   string `json:"model"`
	Choices []struct {
		Delta struct {
			Content          string             `json:"content"`
			ReasoningContent string             `json:"reasoning_content"`
			Reasoning        string             `json:"reasoning"`
			ToolCalls        []wireChatToolCall `json:"tool_calls"`
		} `json:"delta"`
		Message struct {
			Content          string             `json:"content"`
			ReasoningContent string             `json:"reasoning_content"`
			Reasoning        string             `json:"reasoning"`
			ToolCalls        []wireChatToolCall `json:"tool_calls"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *wireChatUsage `json:"usage"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

// chatUsage maps an OpenAI-compatible usage block onto DSH's disjoint buckets.
//
// DSH's contract (packages/llm/llm/src/types.ts, TokenUsage) is explicit: the
// four counts never overlap, `inputTokens` is the uncached input only, and an
// adapter whose provider folds cache hits into a prompt total subtracts them
// out. `prompt_tokens` is exactly such a total, so adding it to the cache
// buckets double-counted the cached part of every request: a 9,817-token prompt
// with 8,064 cached tokens was recorded as 17,900 tokens, and the meter fired a
// compaction at 46% of the window instead of 80%.
//
// There is no cache-write bucket in this protocol: `prompt_cache_miss_tokens`
// is the uncached remainder that `inputTokens` already carries.
func chatUsage(u *wireChatUsage) Usage {
	cacheRead := u.PromptCacheHit
	if cacheRead == 0 && u.PromptDetails != nil {
		cacheRead = u.PromptDetails.CachedTokens
	}
	uncached := u.PromptTokens - cacheRead
	if uncached < 0 {
		uncached = 0
	}
	usage := Usage{
		InputTokens:     uncached,
		OutputTokens:    u.CompletionTokens,
		TotalTokens:     u.TotalTokens,
		CacheReadTokens: cacheRead,
	}
	if u.CompletionDetails != nil {
		usage.ReasoningTokens = u.CompletionDetails.ReasoningTokens
	}
	if usage.TotalTokens == 0 {
		usage.TotalTokens = usage.InputTokens + usage.OutputTokens +
			usage.CacheReadTokens + usage.CacheWriteTokens
	}
	return usage
}

func decodeChatStream(ctx context.Context, body io.Reader, emit func(Chunk) error, supportsFinishReason bool) (bool, error) {
	state := newChatStreamState(emit)
	err := readSSE(ctx, body, state.event)
	if err != nil {
		return false, err
	}
	// A provider that always names the finish reason has been cut short when the
	// stream ends without one. Treating that as "stop" turns a dropped connection
	// into a completed answer.
	if supportsFinishReason && state.finishReason == "" {
		return false, &Failure{Code: "TRANSPORT", Message: "chat stream ended without finish_reason"}
	}
	if err := state.finish("stop"); err != nil {
		return false, err
	}
	return false, nil
}

type chatStreamState struct {
	emit         func(Chunk) error
	model        string
	nextIndex    int
	current      int
	open         bool
	currentTyp   string
	text         strings.Builder
	reasoning    strings.Builder
	blocks       map[int]*ContentBlock
	toolIndex    map[int]int
	tools        map[int]*ContentBlock
	usage        Usage
	finished     bool
	finishReason string
	stopEmitted  bool
}

// newChatStreamState returns a decoder with its block tables ready. Every
// constructor must go through it: an event that opens no text or reasoning
// block reaches toolBlock first, and writing to a nil map there aborts the
// process instead of failing one turn.
func newChatStreamState(emit func(Chunk) error) *chatStreamState {
	return &chatStreamState{
		emit:      emit,
		blocks:    map[int]*ContentBlock{},
		tools:     map[int]*ContentBlock{},
		toolIndex: map[int]int{},
	}
}

// init makes the block tables usable on a zero value, so a state built by
// literal (or by a future constructor) still cannot panic on a tool call.
func (s *chatStreamState) init() {
	if s.blocks == nil {
		s.blocks = map[int]*ContentBlock{}
	}
	if s.tools == nil {
		s.tools = map[int]*ContentBlock{}
	}
	if s.toolIndex == nil {
		s.toolIndex = map[int]int{}
	}
}

func (s *chatStreamState) start(typ string) error {
	s.init()
	index := s.nextIndex
	s.nextIndex++
	s.current = index
	s.currentTyp = typ
	s.open = true
	block := &ContentBlock{Type: typ}
	s.blocks[index] = block
	return s.emit(Chunk{Type: "block-start", Index: index, BlockType: typ})
}

func (s *chatStreamState) close() error {
	if !s.open {
		return nil
	}
	block := s.blocks[s.current]
	if err := s.emit(Chunk{Type: "block-end", Index: s.current, Block: block}); err != nil {
		return err
	}
	s.open = false
	return nil
}

func (s *chatStreamState) toolBlock(wire int, delta *wireChatToolCall) (int, error) {
	s.init()
	if index, ok := s.toolIndex[wire]; ok {
		if s.current != index {
			if err := s.close(); err != nil {
				return 0, err
			}
			s.current = index
			s.currentTyp = "tool-call"
			s.open = true
		}
		return index, nil
	}
	if err := s.close(); err != nil {
		return 0, err
	}
	index := s.nextIndex
	s.nextIndex++
	s.current = index
	s.currentTyp = "tool-call"
	s.open = true
	block := &ContentBlock{Type: "tool-call", ID: delta.ID, Name: delta.Function.Name}
	s.blocks[index] = block
	s.tools[index] = block
	s.toolIndex[wire] = index
	if err := s.emit(Chunk{Type: "block-start", Index: index, BlockType: "tool-call"}); err != nil {
		return 0, err
	}
	if err := s.emit(Chunk{Type: "tool-call-delta", Index: index, ID: delta.ID, Name: delta.Function.Name, HasName: delta.Function.Name != "", ArgumentsDelta: ""}); err != nil {
		return 0, err
	}
	return index, nil
}

func (s *chatStreamState) event(payload []byte) error {
	if isStreamDone(payload) {
		return errStopStream
	}
	var parsed wireChatChunk
	if err := json.Unmarshal(payload, &parsed); err != nil {
		return &Failure{Code: "MALFORMED_RESPONSE", Message: "malformed stream chunk: " + err.Error()}
	}
	if parsed.Error != nil && parsed.Error.Message != "" {
		return streamProviderFailure(parsed.Error.Message)
	}
	if parsed.Model != "" {
		s.model = parsed.Model
	}
	if parsed.Usage != nil {
		s.usage = chatUsage(parsed.Usage)
	}
	for _, choice := range parsed.Choices {
		reasoning := choice.Delta.ReasoningContent
		if reasoning == "" {
			reasoning = choice.Delta.Reasoning
		}
		if reasoning != "" {
			if !s.open || s.currentTyp != "reasoning" {
				if err := s.close(); err != nil {
					return err
				}
				if err := s.start("reasoning"); err != nil {
					return err
				}
			}
			s.blocks[s.current].Text += reasoning
			s.reasoning.WriteString(reasoning)
			if err := s.emit(Chunk{Type: "reasoning-delta", Index: s.current, Text: reasoning}); err != nil {
				return err
			}
		}
		if choice.Delta.Content != "" {
			if !s.open || s.currentTyp != "text" {
				if err := s.close(); err != nil {
					return err
				}
				if err := s.start("text"); err != nil {
					return err
				}
			}
			s.blocks[s.current].Text += choice.Delta.Content
			s.text.WriteString(choice.Delta.Content)
			if err := s.emit(Chunk{Type: "text-delta", Index: s.current, Text: choice.Delta.Content}); err != nil {
				return err
			}
		}
		for i := range choice.Delta.ToolCalls {
			delta := &choice.Delta.ToolCalls[i]
			index, err := s.toolBlock(delta.Index, delta)
			if err != nil {
				return err
			}
			block := s.blocks[index]
			if delta.ID != "" {
				block.ID = delta.ID
			}
			if delta.Function.Name != "" {
				if block.Name == "" {
					block.Name = delta.Function.Name
				}
			}
			block.Arguments += delta.Function.Arguments
			if err := s.emit(Chunk{
				Type:           "tool-call-delta",
				Index:          index,
				ID:             block.ID,
				Name:           block.Name,
				HasName:        delta.Function.Name != "",
				ArgumentsDelta: delta.Function.Arguments,
			}); err != nil {
				return err
			}
		}
		if choice.FinishReason != "" {
			s.finishReason = choice.FinishReason
		}
	}
	if s.finishReason != "" && parsed.Usage != nil {
		return s.finish(s.finishReason)
	}
	return nil
}

func (s *chatStreamState) finish(reason string) error {
	if s.stopEmitted {
		return nil
	}
	if reason == "" {
		reason = s.finishReason
	}
	if reason == "" {
		reason = "stop"
	}
	if err := s.close(); err != nil {
		return err
	}
	s.stopEmitted = true
	if s.usage != (Usage{}) || len(s.blocks) > 0 {
		usage := s.usage
		if err := s.emit(Chunk{Type: "usage", Usage: &usage}); err != nil {
			return err
		}
	}
	return s.emit(Chunk{Type: "finish", Reason: reason, Model: s.model})
}

func decodeChatJSONAnswer(ctx context.Context, body io.Reader, emit func(Chunk) error) error {
	var parsed struct {
		Model   string `json:"model"`
		Choices []struct {
			Message struct {
				Content          string             `json:"content"`
				ReasoningContent string             `json:"reasoning_content"`
				Reasoning        string             `json:"reasoning"`
				ToolCalls        []wireChatToolCall `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage json.RawMessage `json:"usage"`
	}
	if err := json.NewDecoder(body).Decode(&parsed); err != nil {
		return &Failure{Code: "MALFORMED_RESPONSE", Message: err.Error()}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(parsed.Choices) == 0 {
		return &Failure{Code: "EMPTY_RESPONSE", Message: "model returned no content"}
	}
	state := newChatStreamState(emit)
	state.model = parsed.Model
	for _, choice := range parsed.Choices {
		payload := map[string]any{}
		_ = payload
		reasoning := choice.Message.ReasoningContent
		if reasoning == "" {
			reasoning = choice.Message.Reasoning
		}
		if reasoning != "" {
			if err := state.close(); err != nil {
				return err
			}
			if err := state.start("reasoning"); err != nil {
				return err
			}
			state.blocks[state.current].Text += reasoning
			state.reasoning.WriteString(reasoning)
			if err := emit(Chunk{Type: "reasoning-delta", Index: state.current, Text: reasoning}); err != nil {
				return err
			}
		}
		if choice.Message.Content != "" {
			if err := state.close(); err != nil {
				return err
			}
			if err := state.start("text"); err != nil {
				return err
			}
			state.blocks[state.current].Text += choice.Message.Content
			state.text.WriteString(choice.Message.Content)
			if err := emit(Chunk{Type: "text-delta", Index: state.current, Text: choice.Message.Content}); err != nil {
				return err
			}
		}
		for i := range choice.Message.ToolCalls {
			call := &choice.Message.ToolCalls[i]
			if err := state.close(); err != nil {
				return err
			}
			if err := state.start("tool-call"); err != nil {
				return err
			}
			state.blocks[state.current].ID = call.ID
			state.blocks[state.current].Name = call.Function.Name
			state.blocks[state.current].Arguments = call.Function.Arguments
			if err := emit(Chunk{Type: "tool-call-delta", Index: state.current, ID: call.ID, Name: call.Function.Name, HasName: call.Function.Name != "", ArgumentsDelta: call.Function.Arguments}); err != nil {
				return err
			}
		}
		if choice.FinishReason != "" {
			state.finishReason = choice.FinishReason
		}
	}
	if len(parsed.Usage) > 0 {
		var usage wireChatChunk
		if err := json.Unmarshal([]byte(fmt.Sprintf(`{"usage":%s}`, parsed.Usage)), &usage); err == nil && usage.Usage != nil {
			state.usage = chatUsage(usage.Usage)
		}
	}
	return state.finish(state.finishReason)
}

// ------------------------------------------------------------- Anthropic

type wireAnthropicEvent struct {
	Type    string `json:"type"`
	Index   int    `json:"index"`
	Message *struct {
		Model string          `json:"model"`
		Usage *anthropicUsage `json:"usage"`
	} `json:"message"`
	ContentBlock *struct {
		Type      string `json:"type"`
		Text      string `json:"text"`
		Thinking  string `json:"thinking"`
		Signature string `json:"signature"`
		ID        string `json:"id"`
		Name      string `json:"name"`
		Input     any    `json:"input"`
	} `json:"content_block"`
	Delta *struct {
		Type        string `json:"type"`
		Text        string `json:"text"`
		Thinking    string `json:"thinking"`
		Signature   string `json:"signature"`
		PartialJSON string `json:"partial_json"`
		StopReason  string `json:"stop_reason"`
	} `json:"delta"`
	Usage      *anthropicUsage `json:"usage"`
	StopReason string          `json:"stop_reason"`
	Error      *struct {
		Type    string `json:"type"`
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

type anthropicStreamState struct {
	emit       func(Chunk) error
	started    bool
	model      string
	nextIndex  int
	blocks     map[int]*ContentBlock
	wire       map[int]int
	current    int
	open       bool
	currentTyp string
	usage      Usage
	stopReason string
	signatures map[int]string
	finished   bool
}

func decodeAnthropicStream(ctx context.Context, body io.Reader, emit func(Chunk) error) (bool, error) {
	state := &anthropicStreamState{emit: emit, blocks: map[int]*ContentBlock{}, wire: map[int]int{}, signatures: map[int]string{}}
	err := readSSE(ctx, body, state.event)
	if err != nil {
		return false, err
	}
	if !state.started {
		return false, &Failure{Code: "MALFORMED_RESPONSE", Message: "stream ended before message_start"}
	}
	// The wire closed cleanly but the provider never said the message was done.
	// Treating that as a complete answer is how a truncated reply is reported as a
	// finished one; DSH names the condition STREAM_CLOSED.
	if !state.finished {
		return false, &Failure{Code: "STREAM_CLOSED", Message: "stream ended before message_stop"}
	}
	if err := state.finish(); err != nil {
		return false, err
	}
	return false, nil
}

func (s *anthropicStreamState) start(typ string) error {
	index := s.nextIndex
	s.nextIndex++
	s.current = index
	s.currentTyp = typ
	s.open = true
	s.blocks[index] = &ContentBlock{Type: typ}
	return s.emit(Chunk{Type: "block-start", Index: index, BlockType: typ})
}

func (s *anthropicStreamState) close() error {
	if !s.open {
		return nil
	}
	block := s.blocks[s.current]
	if signature := s.signatures[s.current]; signature != "" {
		block.Signature = signature
	}
	if err := s.emit(Chunk{Type: "block-end", Index: s.current, Block: block}); err != nil {
		return err
	}
	s.open = false
	return nil
}

func (s *anthropicStreamState) event(payload []byte) error {
	var event wireAnthropicEvent
	if err := json.Unmarshal(payload, &event); err != nil {
		return &Failure{Code: "MALFORMED_RESPONSE", Message: "malformed stream chunk: " + err.Error()}
	}
	switch event.Type {
	case "message_start":
		s.started = true
		if event.Message != nil {
			s.model = event.Message.Model
			mergeAnthropicUsage(&s.usage, event.Message.Usage)
		}
	case "content_block_start":
		if !s.started {
			return &Failure{Code: "MALFORMED_RESPONSE", Message: "content_block_start before message_start"}
		}
		if event.ContentBlock == nil {
			return &Failure{Code: "MALFORMED_RESPONSE", Message: "content_block_start without block"}
		}
		typ := "text"
		switch event.ContentBlock.Type {
		case "thinking", "redacted_thinking", "reasoning":
			typ = "reasoning"
		case "tool_use":
			typ = "tool-call"
		}
		if err := s.close(); err != nil {
			return err
		}
		if err := s.start(typ); err != nil {
			return err
		}
		s.wire[event.Index] = s.current
		block := s.blocks[s.current]
		block.ID = event.ContentBlock.ID
		block.Name = event.ContentBlock.Name
		if event.ContentBlock.Signature != "" {
			s.signatures[s.current] = event.ContentBlock.Signature
		}
		switch typ {
		case "text":
			if event.ContentBlock.Text != "" {
				block.Text += event.ContentBlock.Text
				if err := s.emit(Chunk{Type: "text-delta", Index: s.current, Text: event.ContentBlock.Text}); err != nil {
					return err
				}
			}
		case "reasoning":
			if event.ContentBlock.Thinking != "" {
				block.Text += event.ContentBlock.Thinking
				if err := s.emit(Chunk{Type: "reasoning-delta", Index: s.current, Text: event.ContentBlock.Thinking}); err != nil {
					return err
				}
			}
		case "tool-call":
			if err := s.emit(Chunk{Type: "tool-call-delta", Index: s.current, ID: event.ContentBlock.ID, Name: event.ContentBlock.Name, HasName: event.ContentBlock.Name != "", ArgumentsDelta: ""}); err != nil {
				return err
			}
		}
	case "content_block_delta":
		index, ok := s.wire[event.Index]
		if !ok || event.Delta == nil {
			return &Failure{Code: "MALFORMED_RESPONSE", Message: "delta for unknown content block"}
		}
		if s.current != index {
			if err := s.close(); err != nil {
				return err
			}
			s.current = index
			s.open = true
			s.currentTyp = s.blocks[index].Type
		}
		block := s.blocks[index]
		switch event.Delta.Type {
		case "text_delta":
			block.Text += event.Delta.Text
			if err := s.emit(Chunk{Type: "text-delta", Index: index, Text: event.Delta.Text}); err != nil {
				return err
			}
		case "thinking_delta":
			block.Text += event.Delta.Thinking
			if err := s.emit(Chunk{Type: "reasoning-delta", Index: index, Text: event.Delta.Thinking}); err != nil {
				return err
			}
		case "signature_delta":
			s.signatures[index] += event.Delta.Signature
		case "input_json_delta":
			block.Arguments += event.Delta.PartialJSON
			if err := s.emit(Chunk{Type: "tool-call-delta", Index: index, ID: block.ID, Name: block.Name, ArgumentsDelta: event.Delta.PartialJSON}); err != nil {
				return err
			}
		}
	case "content_block_stop":
		index, ok := s.wire[event.Index]
		if !ok {
			return &Failure{Code: "MALFORMED_RESPONSE", Message: "stop for unknown content block"}
		}
		if s.current != index {
			if err := s.close(); err != nil {
				return err
			}
			s.current = index
			s.open = true
		}
		if err := s.close(); err != nil {
			return err
		}
	case "message_delta":
		if event.Delta != nil && event.Delta.StopReason != "" {
			s.stopReason = event.Delta.StopReason
		}
		if event.StopReason != "" {
			s.stopReason = event.StopReason
		}
		mergeAnthropicUsage(&s.usage, event.Usage)
	case "message_stop":
		return s.finish()
	case "error":
		message := "provider error"
		errType, errCode := "", ""
		if event.Error != nil {
			if event.Error.Message != "" {
				message = event.Error.Message
			}
			errType, errCode = event.Error.Type, event.Error.Code
		}
		return anthropicStreamFailure(errType, errCode, message)
	}
	return nil
}

func (s *anthropicStreamState) finish() error {
	if s.finished {
		return nil
	}
	s.finished = true
	if err := s.close(); err != nil {
		return err
	}
	if len(s.blocks) == 0 {
		return &Failure{Code: "EMPTY_RESPONSE", Message: "model returned no content"}
	}
	if s.stopReason != "max_tokens" {
		for _, block := range s.blocks {
			if block.Type != "tool-call" || block.Arguments == "" {
				continue
			}
			if !strings.HasPrefix(strings.TrimSpace(block.Arguments), "{") || !json.Valid([]byte(block.Arguments)) {
				return &Failure{Code: codeInvalidToolArguments, Message: fmt.Sprintf("tool %q arguments must be a valid JSON object", block.Name)}
			}
		}
	}
	replay := s.replayState()
	usage := s.usage
	if err := s.emit(Chunk{Type: "usage", Usage: &usage}); err != nil {
		return err
	}
	reason := s.stopReason
	if reason == "" {
		reason = "stop"
	}
	return s.emit(Chunk{Type: "finish", Reason: reason, ReplayState: replay, Model: s.model})
}

func (s *anthropicStreamState) replayState() json.RawMessage {
	if s.model == "" {
		return nil
	}
	blocks := make([]map[string]any, 0, len(s.blocks))
	for i := 0; i < s.nextIndex; i++ {
		block, ok := s.blocks[i]
		if !ok {
			blocks = append(blocks, map[string]any{"type": "text"})
			continue
		}
		entry := map[string]any{}
		switch block.Type {
		case "reasoning":
			entry["type"] = "reasoning"
			if signature := s.signatures[i]; signature != "" {
				entry["signature"] = signature
			}
		case "tool-call":
			entry["type"] = "tool-call"
		default:
			entry["type"] = "text"
		}
		blocks = append(blocks, entry)
	}
	envelope := map[string]any{
		"response": map[string]any{"kind": "deepseek-messages", "version": 1, "model": s.model},
		"blocks":   blocks,
	}
	encoded, _ := json.Marshal(envelope)
	return encoded
}

func decodeAnthropicJSONAnswer(ctx context.Context, body io.Reader, emit func(Chunk) error) error {
	var parsed struct {
		Model   string `json:"model"`
		Content []struct {
			Type      string          `json:"type"`
			Text      string          `json:"text"`
			Thinking  string          `json:"thinking"`
			Signature string          `json:"signature"`
			ID        string          `json:"id"`
			Name      string          `json:"name"`
			Input     json.RawMessage `json:"input"`
		} `json:"content"`
		StopReason string          `json:"stop_reason"`
		Usage      *anthropicUsage `json:"usage"`
	}
	if err := json.NewDecoder(body).Decode(&parsed); err != nil {
		return &Failure{Code: "MALFORMED_RESPONSE", Message: err.Error()}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(parsed.Content) == 0 {
		return &Failure{Code: "EMPTY_RESPONSE", Message: "model returned no content"}
	}
	state := &anthropicStreamState{emit: emit, blocks: map[int]*ContentBlock{}, wire: map[int]int{}, signatures: map[int]string{}, started: true, model: parsed.Model, stopReason: parsed.StopReason}
	mergeAnthropicUsage(&state.usage, parsed.Usage)
	for _, item := range parsed.Content {
		typ := "text"
		switch item.Type {
		case "thinking", "redacted_thinking":
			typ = "reasoning"
		case "tool_use":
			typ = "tool-call"
		}
		if err := state.close(); err != nil {
			return err
		}
		if err := state.start(typ); err != nil {
			return err
		}
		block := state.blocks[state.current]
		block.ID = item.ID
		block.Name = item.Name
		switch typ {
		case "text":
			block.Text = item.Text
			if err := emit(Chunk{Type: "text-delta", Index: state.current, Text: item.Text}); err != nil {
				return err
			}
		case "reasoning":
			block.Text = item.Thinking
			state.signatures[state.current] = item.Signature
			if err := emit(Chunk{Type: "reasoning-delta", Index: state.current, Text: item.Thinking}); err != nil {
				return err
			}
		case "tool-call":
			if len(item.Input) > 0 {
				block.Arguments = string(item.Input)
			}
			if block.Arguments == "" {
				block.Arguments = "{}"
			}
			if err := emit(Chunk{Type: "tool-call-delta", Index: state.current, ID: item.ID, Name: item.Name, HasName: item.Name != "", ArgumentsDelta: block.Arguments}); err != nil {
				return err
			}
		}
	}
	return state.finish()
}

// -------------------------------------------------------------- Responses

type wireResponsesEvent struct {
	Type        string          `json:"type"`
	OutputIndex int             `json:"output_index"`
	Delta       string          `json:"delta"`
	Arguments   string          `json:"arguments"`
	Item        json.RawMessage `json:"item"`
	Response    json.RawMessage `json:"response"`
	Code        string          `json:"code"`
	Message     string          `json:"message"`
	Input       string          `json:"input"`
}

type responsesItem struct {
	Type             string `json:"type"`
	ID               string `json:"id"`
	CallID           string `json:"call_id"`
	Name             string `json:"name"`
	Arguments        string `json:"arguments"`
	Input            string `json:"input"`
	EncryptedContent string `json:"encrypted_content"`
	Summary          []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"summary"`
	Content []struct {
		Type    string `json:"type"`
		Text    string `json:"text"`
		Refusal string `json:"refusal"`
	} `json:"content"`
}

type responsesStreamState struct {
	emit      func(Chunk) error
	nextIndex int
	blocks    map[int]*ContentBlock
	slots     map[int]*responsesSlot
	current   int
	open      bool
	usage     Usage
	finish    string
	terminal  bool
	completed json.RawMessage
	toolCount int
	model     string
}

type responsesSlot struct {
	index int
	typ   string
	block *ContentBlock
	wire  responsesItem
}

func decodeResponsesStream(ctx context.Context, body io.Reader, emit func(Chunk) error) (bool, error) {
	state := &responsesStreamState{emit: emit, blocks: map[int]*ContentBlock{}, slots: map[int]*responsesSlot{}}
	err := readSSE(ctx, body, state.event)
	if err != nil {
		return false, err
	}
	if !state.terminal {
		return false, &Failure{Code: "STREAM_CLOSED", Message: "responses stream ended before terminal event"}
	}
	if err := state.finishStream(); err != nil {
		return false, err
	}
	return false, nil
}

func (s *responsesStreamState) start(typ string) error {
	index := s.nextIndex
	s.nextIndex++
	s.current = index
	s.open = true
	block := &ContentBlock{Type: typ}
	s.blocks[index] = block
	return s.emit(Chunk{Type: "block-start", Index: index, BlockType: typ})
}

func (s *responsesStreamState) closeSlot(slot *responsesSlot) error {
	if slot == nil || !s.open || s.current != slot.index {
		return nil
	}
	if err := s.emit(Chunk{Type: "block-end", Index: slot.index, Block: slot.block}); err != nil {
		return err
	}
	s.open = false
	return nil
}

func (s *responsesStreamState) slot(outputIndex int, item *responsesItem) (*responsesSlot, error) {
	if slot, ok := s.slots[outputIndex]; ok {
		return slot, nil
	}
	if s.open {
		if err := s.emit(Chunk{Type: "block-end", Index: s.current, Block: s.blocks[s.current]}); err != nil {
			return nil, err
		}
		s.open = false
	}
	typ := "text"
	switch item.Type {
	case "reasoning":
		typ = "reasoning"
	case "function_call", "custom_tool_call":
		typ = "tool-call"
		s.toolCount++
	}
	if err := s.start(typ); err != nil {
		return nil, err
	}
	block := s.blocks[s.current]
	block.ID = item.CallID
	if block.ID == "" {
		block.ID = item.ID
	}
	block.Name = item.Name
	slot := &responsesSlot{index: s.current, typ: typ, block: block, wire: *item}
	s.slots[outputIndex] = slot
	if typ == "tool-call" {
		s.open = true
		if err := s.emit(Chunk{Type: "tool-call-delta", Index: slot.index, ID: block.ID, Name: block.Name, HasName: block.Name != "", ArgumentsDelta: ""}); err != nil {
			return nil, err
		}
	}
	return slot, nil
}

func (s *responsesStreamState) event(payload []byte) error {
	// `data: [DONE]` is the OpenAI-compatible end-of-stream sentinel. The chat
	// parser has always known it; this one did not, so a gateway that appends it
	// after the terminal event turned a completed response into
	// `malformed stream chunk: invalid character 'D'`. llm-proxy's /v1/responses
	// route appends it, which is how the gap surfaced: the same model answered
	// through /v1/messages and failed through /v1/responses.
	if isStreamDone(payload) {
		return errStopStream
	}
	var event wireResponsesEvent
	if err := json.Unmarshal(payload, &event); err != nil {
		return &Failure{Code: "MALFORMED_RESPONSE", Message: "malformed stream chunk: " + err.Error()}
	}
	switch event.Type {
	case "response.created":
		// The model is learned from the terminal response.
	case "response.output_item.added":
		var item responsesItem
		if err := json.Unmarshal(event.Item, &item); err != nil {
			return &Failure{Code: "MALFORMED_RESPONSE", Message: err.Error()}
		}
		_, err := s.slot(event.OutputIndex, &item)
		return err
	case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
		slot := s.slots[event.OutputIndex]
		if slot == nil {
			return nil
		}
		slot.block.Text += event.Delta
		return s.emit(Chunk{Type: "reasoning-delta", Index: slot.index, Text: event.Delta})
	case "response.reasoning_summary_part.done":
		slot := s.slots[event.OutputIndex]
		if slot == nil {
			return nil
		}
		slot.block.Text += "\n\n"
		return s.emit(Chunk{Type: "reasoning-delta", Index: slot.index, Text: "\n\n"})
	case "response.output_text.delta", "response.refusal.delta":
		slot := s.slots[event.OutputIndex]
		if slot == nil {
			return nil
		}
		slot.block.Text += event.Delta
		return s.emit(Chunk{Type: "text-delta", Index: slot.index, Text: event.Delta})
	case "response.function_call_arguments.delta", "response.custom_tool_call_input.delta":
		slot := s.slots[event.OutputIndex]
		if slot == nil {
			return nil
		}
		slot.block.Arguments += event.Delta
		return s.emit(Chunk{Type: "tool-call-delta", Index: slot.index, ID: slot.block.ID, Name: slot.block.Name, ArgumentsDelta: event.Delta})
	case "response.function_call_arguments.done", "response.custom_tool_call_input.done":
		slot := s.slots[event.OutputIndex]
		if slot == nil {
			return nil
		}
		final := event.Arguments
		if event.Type == "response.custom_tool_call_input.done" {
			final = event.Input
		}
		if final == "" {
			final = slot.block.Arguments
		}
		if strings.HasPrefix(final, slot.block.Arguments) {
			delta := strings.TrimPrefix(final, slot.block.Arguments)
			slot.block.Arguments = final
			if delta != "" {
				return s.emit(Chunk{Type: "tool-call-delta", Index: slot.index, ID: slot.block.ID, Name: slot.block.Name, ArgumentsDelta: delta})
			}
		} else {
			slot.block.Arguments = final
		}
	case "response.output_item.done":
		var item responsesItem
		if err := json.Unmarshal(event.Item, &item); err != nil {
			return &Failure{Code: "MALFORMED_RESPONSE", Message: err.Error()}
		}
		slot := s.slots[event.OutputIndex]
		if slot == nil {
			var err error
			slot, err = s.slot(event.OutputIndex, &item)
			if err != nil {
				return err
			}
		}
		slot.wire = item
		switch item.Type {
		case "reasoning":
			var text strings.Builder
			for _, part := range item.Summary {
				if text.Len() > 0 {
					text.WriteString("\n\n")
				}
				text.WriteString(part.Text)
			}
			for _, part := range item.Content {
				if text.Len() > 0 {
					text.WriteString("\n\n")
				}
				text.WriteString(part.Text)
			}
			if text.Len() > 0 {
				slot.block.Text = text.String()
			}
			slot.block.Signature = string(event.Item)
		case "message":
			var text strings.Builder
			for _, part := range item.Content {
				if part.Type == "output_text" {
					text.WriteString(part.Text)
				} else if part.Type == "refusal" {
					text.WriteString(part.Refusal)
				}
			}
			if text.Len() > 0 {
				slot.block.Text = text.String()
			}
		case "function_call", "custom_tool_call":
			if item.Arguments != "" {
				slot.block.Arguments = item.Arguments
			}
			if slot.block.Arguments == "" {
				slot.block.Arguments = "{}"
			}
			slot.block.ID = item.CallID
			if slot.block.ID == "" {
				slot.block.ID = item.ID
			}
			slot.block.Name = item.Name
		}
		return s.closeSlot(slot)
	case "response.completed", "response.incomplete":
		s.terminal = true
		s.completed = append(json.RawMessage(nil), event.Response...)
		var parsed struct {
			Status            string          `json:"status"`
			Model             string          `json:"model"`
			Output            []responsesItem `json:"output"`
			IncompleteDetails *struct {
				Reason string `json:"reason"`
			} `json:"incomplete_details"`
			Usage *struct {
				InputTokens        int `json:"input_tokens"`
				OutputTokens       int `json:"output_tokens"`
				TotalTokens        int `json:"total_tokens"`
				InputTokensDetails *struct {
					CachedTokens int `json:"cached_tokens"`
				} `json:"input_tokens_details"`
				OutputTokensDetails *struct {
					ReasoningTokens int `json:"reasoning_tokens"`
				} `json:"output_tokens_details"`
			} `json:"usage"`
		}
		if len(event.Response) > 0 {
			if err := json.Unmarshal(event.Response, &parsed); err != nil {
				return &Failure{Code: "MALFORMED_RESPONSE", Message: err.Error()}
			}
		}
		if parsed.Model != "" {
			s.model = parsed.Model
		}
		if parsed.Usage != nil {
			// The Responses API's `input_tokens` is an aggregate that already
			// includes the cached prompt, the same way chat's `prompt_tokens` does,
			// and DSH keeps the buckets disjoint (llm/src/types.ts: TokenUsage).
			cached := 0
			if parsed.Usage.InputTokensDetails != nil {
				cached = parsed.Usage.InputTokensDetails.CachedTokens
			}
			uncached := parsed.Usage.InputTokens - cached
			if uncached < 0 {
				uncached = 0
			}
			s.usage = Usage{
				InputTokens:     uncached,
				OutputTokens:    parsed.Usage.OutputTokens,
				TotalTokens:     parsed.Usage.TotalTokens,
				CacheReadTokens: cached,
			}
			if s.usage.TotalTokens == 0 {
				s.usage.TotalTokens = s.usage.InputTokens + s.usage.OutputTokens +
					s.usage.CacheReadTokens + s.usage.CacheWriteTokens
			}
			if parsed.Usage.OutputTokensDetails != nil {
				s.usage.ReasoningTokens = parsed.Usage.OutputTokensDetails.ReasoningTokens
			}
		}
		if parsed.IncompleteDetails != nil && parsed.IncompleteDetails.Reason == "max_output_tokens" {
			s.finish = "max-tokens"
		} else if s.toolCount > 0 {
			s.finish = "tool-calls"
		} else {
			s.finish = "stop"
		}
		// Finalize output items that never received output_item.done.
		for i := range parsed.Output {
			item := &parsed.Output[i]
			outputIndex := i
			slot := s.slots[outputIndex]
			if slot == nil && item.Type != "" {
				continue
			}
			if slot != nil && slot.block != nil {
				if item.Type == "function_call" && item.Arguments != "" {
					slot.block.Arguments = item.Arguments
				}
				if err := s.closeSlot(slot); err != nil {
					return err
				}
			}
		}
	case "response.failed":
		var parsed struct {
			Error *struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		_ = json.Unmarshal(event.Response, &parsed)
		message := event.Message
		if parsed.Error != nil && parsed.Error.Message != "" {
			message = parsed.Error.Message
		}
		if message == "" {
			message = "response failed"
		}
		return streamProviderFailure(message)
	case "error":
		message := event.Message
		if message == "" {
			message = "provider error"
		}
		return streamProviderFailure(message)
	}
	return nil
}

func (s *responsesStreamState) finishStream() error {
	if s.open {
		if err := s.emit(Chunk{Type: "block-end", Index: s.current, Block: s.blocks[s.current]}); err != nil {
			return err
		}
		s.open = false
	}
	if len(s.blocks) == 0 {
		return &Failure{Code: "EMPTY_RESPONSE", Message: "model returned no content"}
	}
	usage := s.usage
	if err := s.emit(Chunk{Type: "usage", Usage: &usage}); err != nil {
		return err
	}
	replay := json.RawMessage(nil)
	if len(s.completed) > 0 {
		envelope, _ := json.Marshal(map[string]any{"response": json.RawMessage(s.completed)})
		replay = envelope
	}
	reason := s.finish
	if reason == "" {
		reason = "stop"
	}
	return s.emit(Chunk{Type: "finish", Reason: reason, ReplayState: replay, Model: s.model})
}

func decodeResponsesJSONAnswer(ctx context.Context, body io.Reader, emit func(Chunk) error) error {
	payload, err := io.ReadAll(io.LimitReader(body, 32*1024*1024))
	if err != nil {
		return &Failure{Code: "TRANSPORT", Message: err.Error()}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	var parsed struct {
		ID     string          `json:"id"`
		Model  string          `json:"model"`
		Status string          `json:"status"`
		Output []responsesItem `json:"output"`
		Usage  json.RawMessage `json:"usage"`
	}
	if err := json.Unmarshal(payload, &parsed); err != nil {
		return &Failure{Code: "MALFORMED_RESPONSE", Message: err.Error()}
	}
	if len(parsed.Output) == 0 {
		return &Failure{Code: "EMPTY_RESPONSE", Message: "model returned no content"}
	}
	envelope, _ := json.Marshal(map[string]any{"response": json.RawMessage(payload)})
	state := &responsesStreamState{emit: emit, blocks: map[int]*ContentBlock{}, slots: map[int]*responsesSlot{}, finish: "stop", terminal: true, completed: envelope, model: parsed.Model}
	for i := range parsed.Output {
		item := &parsed.Output[i]
		slot, err := state.slot(i, item)
		if err != nil {
			return err
		}
		switch item.Type {
		case "reasoning":
			var text strings.Builder
			for _, part := range item.Summary {
				text.WriteString(part.Text)
			}
			for _, part := range item.Content {
				text.WriteString(part.Text)
			}
			slot.block.Text = text.String()
			slot.block.Signature = string(mustMarshal(item))
			if text.Len() > 0 {
				if err := emit(Chunk{Type: "reasoning-delta", Index: slot.index, Text: text.String()}); err != nil {
					return err
				}
			}
		case "message":
			var text strings.Builder
			for _, part := range item.Content {
				if part.Type == "output_text" {
					text.WriteString(part.Text)
				} else {
					text.WriteString(part.Refusal)
				}
			}
			slot.block.Text = text.String()
			if text.Len() > 0 {
				if err := emit(Chunk{Type: "text-delta", Index: slot.index, Text: text.String()}); err != nil {
					return err
				}
			}
		case "function_call", "custom_tool_call":
			slot.block.Arguments = item.Arguments
			if slot.block.Arguments == "" {
				slot.block.Arguments = "{}"
			}
			state.toolCount++
			if err := emit(Chunk{Type: "tool-call-delta", Index: slot.index, ID: slot.block.ID, Name: slot.block.Name, HasName: slot.block.Name != "", ArgumentsDelta: slot.block.Arguments}); err != nil {
				return err
			}
		}
		if err := state.closeSlot(slot); err != nil {
			return err
		}
	}
	return state.finishStream()
}

func mustMarshal(v any) []byte {
	encoded, _ := json.Marshal(v)
	return encoded
}

// -------------------------------------------------------------- requests

func (c *Client) encodeStreamRequest(req Request) ([]byte, error) {
	switch c.cfg.Protocol {
	case ProtocolAnthropicMessages:
		return encodeAnthropicRequest(req), nil
	case ProtocolOpenAIResponses:
		return encodeResponsesRequest(req), nil
	case ProtocolOpenAIChat:
		return encodeChatRequest(req), nil
	default:
		return nil, &Failure{Code: "INVALID_REQUEST", Message: "unknown protocol: " + c.cfg.Protocol}
	}
}

// imageDataURL renders one inline image for OpenAI-style content parts.
func imageDataURL(image Image) string {
	return "data:" + image.MediaType + ";base64," + base64.StdEncoding.EncodeToString(image.Data)
}

func openAIToolContent(message Message) []any {
	return openAIToolContentUsing(message, func(image Image) any { return imageDataURL(image) })
}

func openAIToolContentUsing(message Message, dataURL func(Image) any) []any {
	parts := make([]any, 0, len(message.Images)+1)
	if message.Content != "" {
		parts = append(parts, map[string]any{"type": "text", "text": message.Content})
	}
	for _, image := range message.Images {
		parts = append(parts, map[string]any{
			"type":      "image_url",
			"image_url": map[string]any{"url": dataURL(image)},
		})
	}
	return parts
}

// openAIToolText is a tool result's content as the chat wire requires it: one
// string, never content parts.
//
// An empty result still needs something to say, because a `role: tool` entry
// with "" is a shape some providers reject and because the images that accompany
// it are referenced by the message added after the round. The wordings are the
// ones DSH's own OpenAI adapter uses, so a session replayed through either
// implementation sends the same text.
func openAIToolText(message Message) string {
	if strings.TrimSpace(message.Content) != "" {
		return message.Content
	}
	if len(message.Images) > 0 {
		return openAIToolImageOnlyPlaceholder
	}
	return openAIToolEmptyPlaceholder
}

const (
	openAIToolImageOnlyPlaceholder = "(see attached image)"
	openAIToolEmptyPlaceholder     = "(no tool output)"
)

func anthropicToolContent(message Message) any {
	return anthropicToolContentUsing(message, func(image Image) any { return base64.StdEncoding.EncodeToString(image.Data) })
}

func anthropicToolContentUsing(message Message, imageData func(Image) any) any {
	if len(message.Images) == 0 {
		return message.Content
	}
	parts := make([]any, 0, len(message.Images)+1)
	if message.Content != "" {
		parts = append(parts, map[string]any{"type": "text", "text": message.Content})
	}
	for _, image := range message.Images {
		parts = append(parts, map[string]any{
			"type": "image",
			"source": map[string]any{
				"type":       "base64",
				"media_type": image.MediaType,
				"data":       imageData(image),
			},
		})
	}
	return parts
}

func responsesToolContentUsing(message Message, dataURL func(Image) any) []any {
	parts := make([]any, 0, len(message.Images)+1)
	if message.Content != "" {
		parts = append(parts, map[string]any{"type": "input_text", "text": message.Content})
	}
	for _, image := range message.Images {
		parts = append(parts, map[string]any{"type": "input_image", "detail": "auto", "image_url": dataURL(image)})
	}
	return parts
}

func openAIMessages(messages []Message) []any {
	out := make([]any, 0, len(messages))
	for index := 0; index < len(messages); index++ {
		message := messages[index]
		switch message.Role {
		case "tool":
			// A tool result's content is a plain string on this wire, and a round
			// of consecutive results is one block: a provider validates the shape
			// of every `role: tool` entry, so an array here fails the whole
			// request. Sending one used to be possible -- a tool result carrying
			// an image was encoded as content parts -- and the upstream refused
			// it with "messages.N.tool.content.str ... Input should be a valid
			// string", which reads as a malformed request anywhere but at that
			// field.
			var images []Image
			for {
				out = append(out, map[string]any{
					"role": "tool", "tool_call_id": message.ToolCallID,
					"content": openAIToolText(message),
				})
				images = append(images, message.Images...)
				if index+1 >= len(messages) || messages[index+1].Role != "tool" {
					break
				}
				index++
				message = messages[index]
			}
			// The images ride a user message after the round, the way pi-ai (DSH's
			// own OpenAI adapter) does it. They cannot ride the tool entry, and
			// dropping them would make the model blind to a screenshot a tool
			// returned.
			if len(images) > 0 {
				parts := make([]any, 0, len(images)+1)
				parts = append(parts, map[string]any{
					"type": "text", "text": "Attached image(s) from tool result:",
				})
				for _, image := range images {
					parts = append(parts, map[string]any{
						"type": "image_url", "image_url": map[string]any{"url": imageDataURL(image)},
					})
				}
				out = append(out, map[string]any{"role": "user", "content": parts})
			}
		case "assistant":
			entry := map[string]any{"role": "assistant"}
			var text strings.Builder
			var reasoning strings.Builder
			var calls []any
			if len(message.Blocks) > 0 {
				for _, block := range message.Blocks {
					switch block.Type {
					case "text":
						text.WriteString(block.Text)
					case "reasoning":
						reasoning.WriteString(block.Text)
					case "tool-call":
						args := block.Arguments
						if args == "" {
							args = "{}"
						}
						calls = append(calls, map[string]any{
							"id": block.ID, "type": "function",
							"function": map[string]any{"name": block.Name, "arguments": args},
						})
					}
				}
			} else {
				text.WriteString(message.Content)
			}
			entry["content"] = text.String()
			if reasoning.Len() > 0 {
				entry["reasoning_content"] = reasoning.String()
			}
			if len(calls) > 0 {
				entry["tool_calls"] = calls
			}
			out = append(out, entry)
		default:
			role := message.Role
			if role == "developer" {
				role = "system"
			}
			if len(message.Images) > 0 {
				// A user turn with images is sent as content parts. Emitting only
				// the text here is what made a prompt image invisible to the model
				// even though the history carried it.
				//
				// Tool results do NOT use this shape: their content is a string on
				// this wire, and a tool that returned an image gets a user message
				// of parts after the round (see the "tool" case above).
				out = append(out, map[string]any{"role": role, "content": openAIToolContent(message)})
				continue
			}
			out = append(out, map[string]any{"role": role, "content": message.Content})
		}
	}
	return out
}

func chatTools(tools []ToolDef) []any {
	out := make([]any, 0, len(tools))
	for _, tool := range tools {
		parameters := tool.Parameters
		if parameters == nil {
			parameters = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		out = append(out, map[string]any{
			"type": "function",
			"function": map[string]any{
				"name": tool.Name, "description": tool.Description, "parameters": parameters,
			},
		})
	}
	return out
}

func encodeChatRequest(req Request) []byte {
	body := chatRequestFields(req)
	body["messages"] = openAIMessages(req.Messages)
	encoded, _ := json.Marshal(body)
	return encoded
}

func chatRequestFields(req Request) map[string]any {
	body := map[string]any{
		"model":          req.Model,
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
	}
	if len(req.Tools) > 0 {
		body["tools"] = chatTools(req.Tools)
	}
	if req.ReasoningEffort != "" && req.ReasoningEffort != "off" {
		body["reasoning_effort"] = req.ReasoningEffort
	}
	if req.MaxTokens > 0 {
		body["max_tokens"] = req.MaxTokens
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	return body
}

func anthropicMessages(messages []Message) (string, []any) {
	var system []string
	out := make([]any, 0, len(messages))
	for i := 0; i < len(messages); i++ {
		message := messages[i]
		switch message.Role {
		case "system", "developer":
			if message.Content != "" {
				system = append(system, message.Content)
			}
		case "tool":
			blocks := []any{map[string]any{
				"type": "tool_result", "tool_use_id": message.ToolCallID,
				"content": anthropicToolContent(message), "is_error": message.IsError,
			}}
			for i+1 < len(messages) && messages[i+1].Role == "tool" {
				i++
				next := messages[i]
				blocks = append(blocks, map[string]any{
					"type": "tool_result", "tool_use_id": next.ToolCallID,
					"content": anthropicToolContent(next), "is_error": next.IsError,
				})
			}
			out = append(out, map[string]any{"role": "user", "content": blocks})
		case "assistant":
			blocks := anthropicAssistantBlocks(message)
			if len(blocks) == 0 {
				if message.Content == "" {
					// A step that streamed nothing sendable (an aborted or truncated
					// reasoning-only step) must not become an empty text block: the
					// provider rejects it, and the row is permanent history, so every
					// later turn in the session would fail at the same index. pi-ai
					// omits the whole message for the same reason.
					continue
				}
				blocks = []any{map[string]any{"type": "text", "text": message.Content}}
			}
			out = append(out, map[string]any{"role": "assistant", "content": blocks})
		default:
			if len(message.Images) > 0 {
				out = append(out, map[string]any{"role": "user", "content": anthropicToolContent(message)})
				continue
			}
			out = append(out, map[string]any{"role": "user", "content": []any{map[string]any{"type": "text", "text": message.Content}}})
		}
	}
	return strings.Join(system, "\n\n"), out
}

func anthropicAssistantBlocks(message Message) []any {
	if len(message.Blocks) == 0 {
		if message.Content == "" {
			return nil
		}
		return []any{map[string]any{"type": "text", "text": message.Content}}
	}
	out := make([]any, 0, len(message.Blocks))
	for _, block := range message.Blocks {
		switch block.Type {
		case "text":
			if block.Text != "" {
				out = append(out, map[string]any{"type": "text", "text": block.Text})
			}
		case "reasoning":
			// Replay the thinking block the way DSH's adapter does (pi-ai's
			// anthropic-messages convertMessages):
			//
			//   empty + unsigned            -> omitted
			//   unsigned (text present)     -> a text block
			//   signed                      -> a thinking block with its signature
			//
			// A signed block is what a preserved-thinking model reads back, and
			// dropping it would change the cached prefix from that block onward.
			if strings.TrimSpace(block.Text) == "" && block.Signature == "" {
				continue
			}
			if block.Signature == "" {
				out = append(out, map[string]any{"type": "text", "text": block.Text})
				continue
			}
			out = append(out, map[string]any{
				"type": "thinking", "thinking": block.Text, "signature": block.Signature,
			})
		case "tool-call":
			var input any = map[string]any{}
			if block.Arguments != "" && json.Valid([]byte(block.Arguments)) {
				_ = json.Unmarshal([]byte(block.Arguments), &input)
				if _, ok := input.(map[string]any); !ok {
					input = map[string]any{}
				}
			}
			out = append(out, map[string]any{"type": "tool_use", "id": block.ID, "name": block.Name, "input": input})
		}
	}
	return out
}

// anthropicDefaultMaxTokens is the last resort for a catalog that declares no
// output capability at all. Anthropic Messages requires max_tokens, so omitting
// it the way the OpenAI protocols allow is not an option.
const anthropicDefaultMaxTokens = 4096

// anthropicMinAnswerTokens is the room a thinking budget must leave for the
// answer under the shared response ceiling, pi-ai's MIN_ANSWER_TOKENS.
const anthropicMinAnswerTokens = 1024

func encodeAnthropicRequest(req Request) []byte {
	system, messages := anthropicMessages(req.Messages)
	body := anthropicRequestFields(req, system)
	body["messages"] = messages
	encoded, _ := json.Marshal(body)
	return encoded
}

func anthropicRequestFields(req Request, system string) map[string]any {
	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = req.ModelMaxTokens
	}
	if maxTokens <= 0 {
		maxTokens = anthropicDefaultMaxTokens
	}
	body := map[string]any{
		"model": req.Model, "max_tokens": maxTokens, "stream": true,
	}
	if system != "" {
		body["system"] = system
	}
	if len(req.Tools) > 0 {
		tools := make([]any, 0, len(req.Tools))
		for _, tool := range req.Tools {
			parameters := tool.Parameters
			if parameters == nil {
				parameters = map[string]any{"type": "object", "properties": map[string]any{}}
			}
			tools = append(tools, map[string]any{"name": tool.Name, "description": tool.Description, "input_schema": parameters})
		}
		body["tools"] = tools
	}
	// A cap this small cannot hold a thinking budget: the answer alone would have
	// no room. Asking for thinking anyway sends `max_tokens: 1` beside
	// `budget_tokens: 1024`, and Anthropic requires the budget to be strictly
	// below the cap, so the request is refused before it starts. Omitting the
	// block runs the turn without thinking instead, which is what the cap says.
	thinking := req.ReasoningEffort != "" && req.ReasoningEffort != "off" && req.ReasoningEffort != "none"
	if thinking && maxTokens <= anthropicMinAnswerTokens {
		thinking = false
	}
	if thinking {
		budget := anthropicThinkingBudget(req.ReasoningEffort)
		// Thinking and the answer share max_tokens. Fit the budget inside it
		// instead of raising the ceiling: a cap the model declared is the most
		// the provider will grant, and asking beyond it is how a turn gets cut at
		// a limit the caller never chose.
		if room := maxTokens - anthropicMinAnswerTokens; budget > room {
			budget = room
		}
		// Anthropic rejects a budget below 1024, and pi-ai sends 1024 for any
		// computed value that is falsy.
		if budget < anthropicMinAnswerTokens {
			budget = anthropicMinAnswerTokens
		}
		// `display: summarized` is what DSH sends for a route that returns a
		// summarized trace: the client shows a summary and the model is not asked
		// to reproduce the full trace.
		body["thinking"] = map[string]any{"type": "enabled", "budget_tokens": budget, "display": "summarized"}
	} else if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	return body
}

// anthropicThinkingBudget mirrors pi-ai's DEFAULT_THINKING_BUDGETS, with
// xhigh/max folded into high the way clampReasoning folds them and an
// unrecognized level treated as high the way mapThinkingLevelToEffort does.
func anthropicThinkingBudget(effort string) int {
	switch effort {
	case "minimal":
		return 1024
	case "low":
		return 2048
	case "medium":
		return 8192
	case "high", "xhigh", "max":
		return 16384
	default:
		return 16384
	}
}

// responsesReplayItems restores the exact output items of an earlier response:
// encrypted reasoning, assistant text, and function calls in their original
// order. Without them an encrypted-reasoning model rejects the next request.
func responsesReplayItems(replay json.RawMessage) []any {
	if len(replay) == 0 {
		return nil
	}
	var envelope struct {
		Response struct {
			Output []json.RawMessage `json:"output"`
		} `json:"response"`
	}
	if err := json.Unmarshal(replay, &envelope); err != nil {
		return nil
	}
	items := make([]any, 0, len(envelope.Response.Output))
	for _, raw := range envelope.Response.Output {
		var item map[string]any
		if err := json.Unmarshal(raw, &item); err != nil {
			continue
		}
		if item["type"] == nil {
			continue
		}
		items = append(items, item)
	}
	return items
}

func encodeResponsesRequest(req Request) []byte {
	body := responsesRequestFields(req)
	input := make([]any, 0, len(req.Messages))
	for _, message := range req.Messages {
		input = append(input, responsesInput(message, func(image Image) any { return imageDataURL(image) })...)
	}
	body["input"] = input
	encoded, _ := json.Marshal(body)
	return encoded
}

func responsesInput(message Message, imageURL func(Image) any) []any {
	var input []any
	{
		switch message.Role {
		case "tool":
			output := any(message.Content)
			if len(message.Images) > 0 {
				output = responsesToolContentUsing(message, imageURL)
			}
			input = append(input, map[string]any{"type": "function_call_output", "call_id": message.ToolCallID, "output": output})
		case "assistant":
			if replay := responsesReplayItems(message.Replay); len(replay) > 0 {
				return replay
			}
			var text strings.Builder
			if len(message.Blocks) == 0 {
				text.WriteString(message.Content)
			} else {
				for _, block := range message.Blocks {
					if block.Type == "text" {
						text.WriteString(block.Text)
					}
				}
			}
			if text.Len() > 0 {
				input = append(input, map[string]any{"role": "assistant", "content": text.String()})
			}
			if len(message.Blocks) > 0 {
				for _, block := range message.Blocks {
					if block.Type != "tool-call" {
						continue
					}
					args := block.Arguments
					if args == "" {
						args = "{}"
					}
					input = append(input, map[string]any{"type": "function_call", "call_id": block.ID, "name": block.Name, "arguments": args})
				}
			}
		case "developer":
			input = append(input, map[string]any{"role": "system", "content": message.Content})
		default:
			if len(message.Images) > 0 {
				return []any{map[string]any{"role": message.Role, "content": responsesToolContentUsing(message, imageURL)}}
			}
			input = append(input, map[string]any{"role": message.Role, "content": message.Content})
		}
	}
	return input
}

func responsesRequestFields(req Request) map[string]any {
	body := map[string]any{
		"model": req.Model, "stream": true, "store": false,
		"include": []string{"reasoning.encrypted_content"},
	}
	if len(req.Tools) > 0 {
		tools := make([]any, 0, len(req.Tools))
		for _, tool := range req.Tools {
			parameters := tool.Parameters
			if parameters == nil {
				parameters = map[string]any{"type": "object", "properties": map[string]any{}}
			}
			tools = append(tools, map[string]any{
				"type": "function", "name": tool.Name, "description": tool.Description,
				"parameters": parameters, "strict": false,
			})
		}
		body["tools"] = tools
	}
	if req.ReasoningEffort != "" && req.ReasoningEffort != "off" && req.ReasoningEffort != "none" {
		effort := req.ReasoningEffort
		if effort == "xhigh" {
			effort = "high"
		}
		body["reasoning"] = map[string]any{"effort": effort, "summary": "auto"}
	}
	if req.MaxTokens > 0 {
		body["max_output_tokens"] = req.MaxTokens
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	return body
}

// keep strconv imported for compatibility with older helpers
var _ = strconv.Itoa

// Attribution headers DSH sends on inference requests.
const (
	// agentRunnerHeader identifies this harness to a proxy that routes by client.
	agentRunnerHeader = "x-agent-runner"
	// agentRunnerValue is the name DSH reports itself as.
	agentRunnerValue = "dsh"
	// dshSessionHeader carries the durable session id for per-conversation
	// billing and routing.
	dshSessionHeader = "x-dsh-session-id"
	// opencodeSessionHeader is OpenCode Go's required conversation-routing header.
	// Its upstreams key the prompt cache on it and reject a request that omits it,
	// so a route without it answers "MissingSessionID" instead of completing.
	opencodeSessionHeader = "x-opencode-session"
)

// usesOpenCodeSessionHeader reports whether a provider expects the OpenCode header.
//
// Matching is DSH's: the literal provider names plus any provider whose name
// carries an `opencode` segment, which covers the llm-proxy exports such as
// `llm-proxy-opencode`.
func usesOpenCodeSessionHeader(provider string) bool {
	if provider == "opencode" || provider == "opencode-go" {
		return true
	}
	// `(?:^|-)opencode(?:-|$)`
	for _, segment := range strings.Split(provider, "-") {
		if segment == "opencode" {
			return true
		}
	}
	return false
}

// setIfAbsent sets a header unless the deployment already configured one.
func setIfAbsent(headers http.Header, name, value string) {
	if headers.Get(name) == "" {
		headers.Set(name, value)
	}
}

// failureCodeForStatus maps an HTTP status to the failure code DSH's retry policy
// reasons about.
func failureCodeForStatus(status int) string {
	switch {
	case status == 429:
		return "RATE_LIMIT"
	case status == 408:
		return "TIMEOUT"
	case status >= 500:
		return "SERVER"
	default:
		return "INVALID_REQUEST"
	}
}

// canonicalProviderCode recognizes a provider error code that names a condition
// this package acts on. Unknown codes are diagnostic only: classifying a 502 by
// a proxy's private "upstream_reset" would turn a retryable status into a code
// the retry policy has never heard of, while DSH classifies the same answer as
// SERVER from its HTTP status.
func canonicalProviderCode(providerCode string) (string, bool) {
	code := strings.ToUpper(strings.TrimSpace(providerCode))
	switch code {
	case "ABORTED",
		"AUTH",
		"CONTEXT_WINDOW_EXCEEDED",
		"EMPTY_RESPONSE",
		"IMAGE_OFFLOAD_REQUIRED",
		"INVALID_REQUEST",
		"INVALID_TOOL_ARGUMENTS",
		"MALFORMED_RESPONSE",
		"PI_AI_ERROR",
		"QUOTA",
		"RATE_LIMIT",
		"SERVER",
		"STREAM_CLOSED",
		"TIMEOUT",
		"TRANSPORT":
		return code, true
	}
	return "", false
}

// contextWindowExceeded reports whether a provider's failure says the prompt is
// larger than the model's window.
//
// DSH gives this condition its own code (CONTEXT_WINDOW_EXCEEDED_CODE) because
// the turn loop answers it differently from every other 4xx: it compacts and
// retries instead of ending the turn. Providers word it differently, so the
// match is on the condition, not on one provider's string.
// streamProviderFailure classifies an error delivered inside a stream. An
// overflow named there is the same condition as one delivered as a 4xx, so it
// carries the same code.
func streamProviderFailure(message string) *Failure {
	if contextWindowExceeded(message) {
		return &Failure{Code: CodeContextWindowExceeded, Message: message}
	}
	return &Failure{Code: "PI_AI_ERROR", Message: message}
}

// anthropicStreamFailure classifies an error the Anthropic Messages wire
// reported in the stream itself instead of through an HTTP status. DSH's
// providerError reads the same `error.type` vocabulary when an in-band
// Messages error arrives with no status: auth and invalid-request types keep
// their condition, an exhausted quota is QUOTA, a rate limit is RATE_LIMIT,
// and api_error/overloaded_error -- or an error that names no type -- is a
// provider-side SERVER failure. SERVER is in the retry policy, so an empty
// upstream stream a proxy reports as `api_error` is repeated instead of
// ending the turn.
func anthropicStreamFailure(errType, code, message string) *Failure {
	if code == codeInvalidToolArguments {
		return &Failure{Code: codeInvalidToolArguments, Message: message}
	}
	detail := strings.TrimSpace(errType + " " + code + " " + message)
	switch strings.ToLower(strings.TrimSpace(errType)) {
	case "authentication_error", "permission_error":
		return &Failure{Code: "AUTH", Message: message}
	}
	if quotaExceededWording.MatchString(detail) {
		return &Failure{Code: "QUOTA", Message: message}
	}
	if strings.EqualFold(strings.TrimSpace(errType), "rate_limit_error") || rateLimitWording.MatchString(detail) {
		return &Failure{Code: "RATE_LIMIT", Message: message}
	}
	if contextWindowExceeded(detail) {
		return &Failure{Code: CodeContextWindowExceeded, Message: message}
	}
	if strings.EqualFold(strings.TrimSpace(errType), "invalid_request_error") {
		return &Failure{Code: "INVALID_REQUEST", Message: message}
	}
	return &Failure{Code: "SERVER", Message: message}
}

// quotaExceededWording and rateLimitWording mirror DSH's isQuotaExceededError
// and its rate-limit rule so an in-band Messages error and an HTTP refusal
// land on the same failure code.
var quotaExceededWording = regexp.MustCompile(`(?i)(?:\binsufficient[\s_-]+(?:quota|balance|credits?)\b|\b(?:quota|usage[\s_-]+limit)[\s_-]+(?:exceeded|exhausted|reached)\b|\bexceed(?:ed|s)?[\s_-]+(?:(?:your|the)[\s_-]+)?(?:current[\s_-]+)?quota\b|\b(?:balance|credits?)[\s_-]+(?:exhausted|depleted)\b|\bout[\s_-]+of[\s_-]+(?:credits?|budget)\b)`)

var rateLimitWording = regexp.MustCompile(`(?i)rate.?limit`)

func contextWindowExceeded(message string) bool {
	lower := strings.ToLower(message)
	for _, marker := range []string{
		"input_too_large",
		"context_length_exceeded",
		"context window",
		"maximum context length",
		"prompt is too long",
		"too many tokens",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

// retryableStatus reports whether a status is worth another attempt. The policy
// still decides: this only says the failure is the kind a retry can fix.
func retryableStatus(status int) bool {
	return status >= 500 || status == 429 || status == 408
}

// retryAfterMs reads a Retry-After header, which may be a delta in seconds or an
// HTTP date. An unparseable value yields zero, leaving the local backoff in charge.
func retryAfterMs(value string) int64 {
	value = strings.TrimSpace(value)
	if value == "" {
		return 0
	}
	if seconds, err := strconv.Atoi(value); err == nil {
		if seconds <= 0 {
			return 0
		}
		return int64(seconds) * 1000
	}
	if when, err := http.ParseTime(value); err == nil {
		if wait := time.Until(when); wait > 0 {
			return wait.Milliseconds()
		}
	}
	return 0
}

// providerFailure reads the code and image demand a provider named in its error
// body. Both are optional: an ordinary 4xx has neither. The code is diagnostic
// unless canonicalProviderCode recognizes it.
func providerFailure(payload []byte) (string, int) {
	var parsed struct {
		Error struct {
			Code          string `json:"code"`
			OffloadImages int    `json:"offloadImages"`
		} `json:"error"`
	}
	if err := json.Unmarshal(payload, &parsed); err != nil {
		return "", 0
	}
	return strings.TrimSpace(parsed.Error.Code), parsed.Error.OffloadImages
}
