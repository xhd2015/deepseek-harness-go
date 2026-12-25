package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// How the model-written summary is bounded.
//
// A compaction runs inside a turn's critical path: the next request has to go out
// after it. A summarizer that hangs, retries, or writes a whole transcript turns a
// window problem into a stalled turn, so every one of these is a hard edge rather
// than a preference.
const (
	// compactionSummaryTimeout caps one summarization call.
	compactionSummaryTimeout = 45 * time.Second
	// compactionSummaryLongTimeout is what a replay far larger than the old fixed
	// cap gets. Prefilling a million tokens is not a 45-second job, and a timeout
	// would silently turn "the summarizer read the whole span" back into "the
	// summarizer read a fraction of it".
	compactionSummaryLongTimeout = 180 * time.Second
	// compactionSummaryMaxTokens caps what the summary may cost. DSH leaves this
	// at its headroom default (compaction-basic/src/config.ts: `maxTokens ??
	// headroomTokens`), and a smaller cap truncates the checkpoint mid-structure:
	// a real 500k-window session filled a 1,200-token budget exactly, so the
	// summary stopped inside its first section and the next turn resumed from a
	// half-written checkpoint.
	compactionSummaryMaxTokens = 65_536
	// A long replay gets extra time for provider prefill.
	compactionLongReplayChars = 120_000
)

// The summarization directive, delivered as the FINAL user message after the
// replayed conversation, exactly as DSH words it (compaction-basic/src/
// summarizer.ts: COMPACTION_INSTRUCTION). Keeping it last is what makes the call a
// prefix of the conversation, so a provider's warm cache still applies.
//
// DSH replaced the eight-section template with this short brief in 0.2.3-alpha.4
// (c845a21250, 85bd14a72c). The trailing blank line is part of the directive:
// DSH joins the array with "\n" and ends it with an empty entry.
const compactionInstruction = `You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.

Include:
- Current progress and key decisions made
- Important context, constraints, or user preferences
- What remains to be done (clear next steps)
- Any critical data, examples, or references needed to continue

Be concise, structured, and focused on helping the next LLM seamlessly continue the work.

- Output only the checkpoint text: do not call any tool.
- If the conversation contains an earlier <compacted-summary> block, preserve facts that are still true and merge newer information into this summary instead of copying it forward.
`

// The framing a checkpoint carries into the conversation, DSH's
// CHECKPOINT_PREAMBLE and summary tags (compaction-basic/src/summarizer.ts).
const (
	checkpointPreamble = "This is an automatically generated checkpoint condensing an earlier span of the " +
		"conversation to free up context. Treat the captured context as established background and build on it " +
		"without restating it. Continue the task directly from the messages that follow, without acknowledging " +
		"this checkpoint."
	summaryOpenTag  = "<compacted-summary>"
	summaryCloseTag = "</compacted-summary>"
)

// summarizeSpan asks the session's own model to replace a span with prose.
//
// It makes exactly one attempt. A retry here would spend the turn's budget on a
// second full prompt: the point of the summary is quality, and a caller that
// cannot get one records the attempt instead of inventing a replacement.
func (r *Runner) summarizeSpan(ctx context.Context, opened *session.Session, span session.SeqRange) (string, error) {
	call, err := r.summarizeSpanCall(ctx, opened, span)
	return call.Text, err
}

// summarizeForCompaction runs whichever summarizer this runner was given.
//
// The two hooks are one operation with two envelopes, so a failure from either
// is the same failure: the caller records the attempt and leaves the span
// alone. Neither branch substitutes text of its own — a fold is the summary the
// model wrote, or it did not happen.
func (r *Runner) summarizeForCompaction(ctx context.Context, opened *session.Session, span session.SeqRange, route SummaryRoute) (string, SummaryCall, error) {
	cfg := r.cfg.Compaction
	if cfg == nil {
		return "", SummaryCall{}, errors.New("this deployment has no summarizer")
	}
	if cfg.SummarizeRouteCall != nil {
		call, err := cfg.SummarizeRouteCall(ctx, opened, span, route)
		if err != nil {
			return "", SummaryCall{}, err
		}
		return strings.TrimSpace(call.Text), call, nil
	}
	if cfg.SummarizeCall != nil {
		call, err := cfg.SummarizeCall(ctx, opened, span)
		if err != nil {
			return "", SummaryCall{}, err
		}
		return strings.TrimSpace(call.Text), call, nil
	}
	if cfg.Summarize != nil {
		text, err := cfg.Summarize(ctx, opened, span)
		if err != nil {
			return "", SummaryCall{}, err
		}
		return strings.TrimSpace(text), SummaryCall{}, nil
	}
	return "", SummaryCall{}, errors.New("this deployment has no summarizer")
}

// SummaryCall is one summarization call's output and the facts DSH records beside
// it (compaction/summary: maxTokens, usage, rawOutput, llmStreamCall).
type SummaryCall struct {
	Text      string
	MaxTokens int64
	Usage     *session.CompactionUsage
	RawOutput []map[string]any
	Streamed  bool
	// InputChars is how much of the span this call replayed.
	InputChars int
	// InputTruncated records partial input reported by an installed summarizer.
	InputTruncated bool
}

// summarizeSpanCall is summarizeSpan plus the call envelope the durable summary
// records.
func (r *Runner) summarizeSpanCall(ctx context.Context, opened *session.Session, span session.SeqRange) (SummaryCall, error) {
	route, err := r.compactionChoice(opened, nil)
	if err != nil {
		return SummaryCall{}, err
	}
	return r.summarizeSpanCallWithRoute(ctx, opened, span, route)
}

// summarizeSpanCallWithRoute is summarizeSpanCall for an already-chosen
// compaction route: the summarization request runs on that route instead of
// re-deriving one from the last answered message.
func (r *Runner) summarizeSpanCallWithRoute(ctx context.Context, opened *session.Session, span session.SeqRange, chosen SummaryRoute) (SummaryCall, error) {
	route, client, err := r.resolve(chosen.Selection)
	if err != nil {
		return SummaryCall{}, err
	}
	req := r.summaryRequest(opened, route, nil)
	frame, err := r.openSummaryContext(ctx, opened, span, req.Tools)
	if err != nil {
		return SummaryCall{}, err
	}
	defer frame.close()
	if err := frame.measure(ctx, route.Protocol == llm.ProtocolAnthropicMessages, nil); err != nil {
		return SummaryCall{}, err
	}
	if frame.tokens == 0 {
		return SummaryCall{}, errors.New("compaction range has no messages to replay")
	}
	promptTokens := estimateSummaryEnvelope(llm.Message{Role: "system", Content: frame.system}, req.Tools) + frame.tokens
	replayedChars := int(frame.tokens) * charsPerToken
	window := int64(route.ContextWindow)
	if window > 0 {
		if promptTokens > summaryPromptLimit(window) {
			return SummaryCall{}, summaryWindowError(promptTokens, window)
		}
		req.MaxTokens = min(req.MaxTokens, int(window-promptTokens))
	}

	timeout := compactionSummaryTimeout
	if replayedChars > compactionLongReplayChars {
		timeout = compactionSummaryLongTimeout
	}
	callCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	var seen []string
	completion, err := client.StreamSource(callCtx, req, frame.wireSystem, frame.source, func(chunk llm.Chunk) error {
		// Kept only so a failure can say what arrived. A summary stream that ends
		// empty is the one case where "the provider sent nothing" and "this build
		// dropped what it sent" look identical, and the difference decides who fixes
		// it. Bounded, because this is a diagnostic and not a second copy of the
		// conversation.
		if len(seen) < compactionSummaryRawChunkChars {
			seen = append(seen, chunk.Text)
			if chunk.Reason != "" && len(seen) < compactionSummaryRawChunkChars {
				seen = append(seen, "\x00reason:"+chunk.Reason)
			}
		}
		return nil
	})
	if err == nil && completion.FinishReason == "max-tokens" {
		err = &llm.Failure{Code: "MAX_TOKENS", Message: "summary reached the output token cap before completing"}
	}
	if err != nil {
		// Name the route in the failure. A summary is written by the route that
		// last answered, which after a model switch is not the route that wrote
		// the history, and "why did compaction fail" is answered by that identity
		// plus the provider's own code — not by the daemon's log. The code is the
		// part a reader acts on (`invalid_encrypted_content` says "this history
		// cannot be sent to this model"), so it travels beside the message rather
		// than inside it.
		return SummaryCall{}, &summarizerFailure{
			provider: route.Provider,
			model:    route.Model,
			code:     failureDiagnosticCodeOf(err),
			raw:      summarizerRawResponse(seen, completion),
			err:      err,
		}
	}
	text := strings.TrimSpace(completion.Text)
	if text == "" {
		return SummaryCall{}, &summarizerFailure{
			provider: route.Provider,
			model:    route.Model,
			code:     "EMPTY_SUMMARY",
			raw:      summarizerRawResponse(seen, completion),
			err:      errors.New("the model returned an empty summary"),
		}
	}
	call := SummaryCall{
		Text:      checkpointPreamble + "\n\n" + summaryOpenTag + "\n" + text + "\n" + summaryCloseTag,
		MaxTokens: int64(req.MaxTokens),
		RawOutput: []map[string]any{{"type": "text", "text": text}},
		Streamed:  true,
		// What this call actually read, recorded beside the summary so a checkpoint
		// that cannot name the request is diagnosable from the log instead of from
		// the implementation.
		InputChars: replayedChars,
	}
	if completion.Usage != (llm.Usage{}) {
		call.Usage = &session.CompactionUsage{
			InputTokens:      completion.Usage.InputTokens,
			OutputTokens:     completion.Usage.OutputTokens,
			CacheReadTokens:  completion.Usage.CacheReadTokens,
			CacheWriteTokens: completion.Usage.CacheWriteTokens,
			TotalTokens:      completion.Usage.TotalTokens,
		}
	}
	return call, nil
}

// answeredRoute resolves the route that last answered this session, the way DSH
// picks a summarization target (conversationTarget: answered route, then the
// latest header, then the agent options). Using the catalog default here made a
// grok session summarize on whatever model happened to be first.
func (r *Runner) answeredRoute(opened *session.Session) (selection modelconfig.Selection, route modelconfig.Route, client *llm.Client, err error) {
	_, found, err := opened.FindEvent(context.Background(), session.EventAssistantMessage, -1, func(event session.Event) bool {
		var stored struct {
			Message struct {
				Source struct {
					Provider string `json:"provider"`
					Model    string `json:"model"`
				} `json:"source"`
			} `json:"message"`
		}
		if json.Unmarshal(event.Data, &stored) != nil || stored.Message.Source.Provider == "" || stored.Message.Source.Model == "" {
			return false
		}
		candidate := modelconfig.Selection{Provider: stored.Message.Source.Provider, Model: stored.Message.Source.Model}
		resolved, resolvedClient, resolveErr := r.resolve(candidate)
		if resolveErr != nil {
			return false
		}
		selection, route, client = candidate, resolved, resolvedClient
		return true
	})
	if err != nil || found {
		return selection, route, client, err
	}

	fallback := lastSelection(opened)
	if fallback.Provider == "" || fallback.Model == "" {
		fallback = r.Catalog().Default
	}
	resolved, resolvedClient, resolveErr := r.resolve(fallback)
	if resolveErr != nil {
		return modelconfig.Selection{}, modelconfig.Route{}, nil, resolveErr
	}
	return fallback, resolved, resolvedClient, nil
}

func (r *Runner) openSummaryContext(ctx context.Context, opened *session.Session, span session.SeqRange, tools []llm.ToolDef) (*modelRequestContext, error) {
	prompt, ok, err := committedSystemPrompt(ctx, opened)
	if err != nil {
		return nil, err
	}
	if !ok {
		prompt = r.systemPromptFor(opened)
	}
	return r.openRequestContext(ctx, opened, prompt, tools, span, compactionInstruction)
}

func estimateSummaryEnvelope(system llm.Message, tools []llm.ToolDef) int64 {
	tokens := estimateMessageTokens(system) +
		estimateMessageTokens(llm.Message{Role: "user", Content: compactionInstruction})
	if len(tools) > 0 {
		encoded, _ := json.Marshal(tools)
		tokens += estimateTokens(string(encoded))
	}
	return tokens
}

// summaryPromptLimit reserves the window margin DSH uses to choose a prefix,
// leaving room for the checkpoint the model generates.
func summaryPromptLimit(window int64) int64 {
	return window - max(1, int64(float64(window)*0.08))
}

func summaryWindowError(promptTokens, window int64) error {
	return fmt.Errorf("compaction prefix needs %d estimated input tokens, exceeds the %d-token summary input budget for a %d-token window",
		promptTokens, summaryPromptLimit(window), window)
}

// fitSummaryNodes moves the cut earlier when the projected prompt would exceed
// the summarizer's window. Only a complete, tool-balanced prefix can be replaced.
func (r *Runner) fitSummaryNodes(ctx context.Context, opened *session.Session, selected []compactionNode, window int64) ([]compactionNode, error) {
	if window <= 0 {
		return selected, nil
	}
	span := session.SeqRange{Start: selected[0].Seq, End: selected[len(selected)-1].Seq}
	tools := r.lastRequestTools(opened)
	frame, err := r.openSummaryContext(ctx, opened, span, tools)
	if err != nil {
		return nil, err
	}
	defer frame.close()
	prices := make(map[int64]int64, len(selected))
	if err := frame.measure(ctx, false, func(seq, price int64) { prices[seq] = price }); err != nil {
		return nil, err
	}
	if frame.tokens == 0 {
		return nil, errors.New("compaction range has no messages to replay")
	}
	envelope := estimateSummaryEnvelope(llm.Message{Role: "system", Content: frame.system}, tools)
	total := envelope + frame.tokens
	limit := summaryPromptLimit(window)
	if total <= limit {
		return selected, nil
	}

	cuts := balancedCuts(opened.Events(session.EventStepEnd), selected)
	tokens := envelope
	keep := 0
	for i, node := range selected {
		tokens += prices[node.Seq]
		if !cuts[i+1] {
			continue
		}
		if tokens > limit {
			if keep == 0 {
				return nil, summaryWindowError(tokens, window)
			}
			break
		}
		keep = i + 1
	}
	return selected[:keep], nil
}

// lastRequestTools is the tool schema the last routed request actually sent.
//
// The schema is part of the cacheable prefix: a summarization call that omits it
// diverges from the request before the first message, which is why every summary
// used to be billed as a cold prompt. The header is the durable record of what was
// sent, so a toolset that changed since the last step cannot silently reshape the
// replay.
func (r *Runner) lastRequestTools(opened *session.Session) []llm.ToolDef {
	header, ok := lastRequestHeader(opened.Events(session.EventRequestHeader))
	if !ok {
		return nil
	}
	raw, err := json.Marshal(header["tools"])
	if err != nil {
		return nil
	}
	var tools []llm.ToolDef
	if json.Unmarshal(raw, &tools) != nil || len(tools) == 0 {
		return nil
	}
	return tools
}

// SummarizeSpan is the summarizer an embedder installs through CompactionConfig.
//
// Exported so the host can install it after the runner exists: the hook closes over
// the runner, and a self-reference inside the construction literal would be nil.
func (r *Runner) SummarizeSpan(ctx context.Context, opened *session.Session, span session.SeqRange) (string, error) {
	return r.summarizeSpan(ctx, opened, span)
}

// SummarizeSpanCall is the envelope-carrying form of SummarizeSpan.
func (r *Runner) SummarizeSpanCall(ctx context.Context, opened *session.Session, span session.SeqRange) (SummaryCall, error) {
	return r.summarizeSpanCall(ctx, opened, span)
}

// SummarizeSpanCallWithRoute is SummarizeSpanCall on a route the compaction
// already resolved (a caller's suggestion, the session's last selection, or the
// legacy answered route).
func (r *Runner) SummarizeSpanCallWithRoute(ctx context.Context, opened *session.Session, span session.SeqRange, route SummaryRoute) (SummaryCall, error) {
	return r.summarizeSpanCallWithRoute(ctx, opened, span, route)
}

// SetSummarizeRouteCall installs the route-aware summarizer on an already-built
// runner. The host uses this one so a manual compaction's model suggestion and
// the session's last selected model reach the summarization call.
func (r *Runner) SetSummarizeRouteCall(fn SummarizeRouteCall) {
	r.mu.Lock()
	if r.cfg.Compaction == nil {
		r.cfg.Compaction = &CompactionConfig{}
	}
	r.cfg.Compaction.SummarizeRouteCall = fn
	r.mu.Unlock()
}

// SetSummarizeCall installs the envelope-carrying summarizer on an already-built
// runner. The host uses this one so a compaction records what its call cost.
func (r *Runner) SetSummarizeCall(fn func(ctx context.Context, opened *session.Session, span session.SeqRange) (SummaryCall, error)) {
	r.mu.Lock()
	if r.cfg.Compaction == nil {
		r.cfg.Compaction = &CompactionConfig{}
	}
	r.cfg.Compaction.SummarizeCall = fn
	// Installing this hook is a caller taking over the summary path: it chooses
	// its own route, so a previously installed route-aware hook must not shadow it.
	r.cfg.Compaction.SummarizeRouteCall = nil
	r.mu.Unlock()
}

// SetSummarizer installs the summary hooks on an already-built runner.
func (r *Runner) SetSummarizer(fn func(ctx context.Context, opened *session.Session, span session.SeqRange) (string, error)) {
	r.mu.Lock()
	if r.cfg.Compaction == nil {
		r.cfg.Compaction = &CompactionConfig{}
	}
	r.cfg.Compaction.Summarize = fn
	// Installing a plain hook replaces the envelope path: a caller that supplies
	// its own summarizer must not have the runner's model call run behind it.
	r.cfg.Compaction.SummarizeCall = nil
	r.cfg.Compaction.SummarizeRouteCall = nil
	r.mu.Unlock()
}

// summaryRequest builds the one call that writes a checkpoint.
//
// ReasoningEffort is deliberately absent, and this is the place to keep it absent. The
// conversation's effort is chosen for the work the person is doing; a summary is not
// that work, it is a structured transcription of what already happened, with nothing to
// reason about. Forwarding the session's `high` spent the summary's whole output budget
// on reasoning, and one session recorded 612 consecutive EMPTY_RESPONSE failures on
// llm-proxy-commandcode/deepseek-v4.1-flash-from-dsh while summarizing fine when routed
// to llm-proxy-opencode.
//
// DSH's own summarizer leaves it unset too: compaction-basic builds its GenerateOptions
// from provider, model, messages, toolHistory, tools, maxTokens, sessionId and purpose,
// and `reasoningEffort` is optional there (packages/llm/llm/src/types.ts). Setting it
// here would be a deviation, not a default.
func (r *Runner) summaryRequest(opened *session.Session, route modelconfig.Route, messages []llm.Message) llm.Request {
	maxTokens := compactionSummaryMaxTokens
	if route.MaxTokens > 0 {
		maxTokens = min(maxTokens, route.MaxTokens)
	}
	return llm.Request{
		Model: route.Model,
		// No ReasoningEffort: see the doc comment above.
		Messages: messages,
		// The request's own schema, so this call is a prefix of the last one and the
		// provider's cache can answer most of it.
		Tools:     r.lastRequestTools(opened),
		MaxTokens: maxTokens,
		SessionID: opened.ID(),
		// Nobody's turn: the deployment may bill and rate-limit this call apart from
		// the conversation it summarizes.
		Purpose: llm.PurposeCompaction,
	}
}

// compactionSummaryRawChunkChars bounds what a failed summary keeps of the stream.
//
// It is a diagnostic, not a copy of the conversation: enough to tell an empty stream
// from a truncated one or a refusal, and small enough that a log of failures stays
// readable.
const compactionSummaryRawChunkChars = 40

// summarizerFailure is one failed summary attempt, with what the provider sent.
//
// The message is unchanged from what earlier builds recorded, so a reader that matched
// on it still does; what is new is the evidence beside it. A bare `EMPTY_RESPONSE` code
// cannot distinguish "the provider returned nothing" from "this build discarded what it
// returned", and only the second is ours to fix.
type summarizerFailure struct {
	provider string
	model    string
	code     string
	raw      string
	err      error
}

func (f *summarizerFailure) Error() string {
	return fmt.Sprintf("summarizer call failed on %s/%s (%s): %v",
		f.provider, f.model, f.code, f.err)
}

func (f *summarizerFailure) Unwrap() error { return f.err }

// rawResponse reports what the provider sent, for a caller that records failures.
func (f *summarizerFailure) rawResponse() string { return f.raw }

// summarizerRawResponse renders the stream a failed call received.
//
// An empty result is itself the answer -- the provider sent no content -- and it is
// written as such rather than left blank, so a reader can tell it apart from a build
// that did not capture anything.
func summarizerRawResponse(seen []string, completion llm.Completion) string {
	var parts []string
	for _, text := range seen {
		if text != "" {
			parts = append(parts, text)
		}
	}
	if len(parts) == 0 {
		// What the accumulator ended up with: an empty text with no reasoning and no
		// tool calls is a provider that closed the stream without content.
		if completion.Text != "" {
			parts = append(parts, completion.Text)
		}
		if completion.Reasoning != "" {
			parts = append(parts, "reason:"+completion.Reasoning)
		}
	}
	if len(parts) == 0 {
		return "(provider sent no content)"
	}
	return truncateRawResponse(strings.Join(parts, ""))
}

// truncateRawResponse caps one diagnostic string.
func truncateRawResponse(text string) string {
	const limit = 2048
	// Control characters would break the single line a log event keeps it on.
	text = strings.Map(func(r rune) rune {
		if r == '\n' || r == '\t' {
			return ' '
		}
		if r < 0x20 {
			return -1
		}
		return r
	}, text)
	if len(text) <= limit {
		return text
	}
	return text[:limit] + "…(truncated)"
}

// summarizerRawResponseOf reads the captured stream off a failed attempt.
//
// Only a summarizer failure carries one; any other error has no stream to show, and
// an empty string keeps the event free of a field that would say nothing.
func summarizerRawResponseOf(err error) string {
	var failure *summarizerFailure
	if errors.As(err, &failure) && failure != nil {
		return failure.rawResponse()
	}
	return ""
}
