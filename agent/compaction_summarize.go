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
	// compactionSummaryInputChars is the replay budget when the routed window is
	// unknown. It is the cap that used to apply everywhere, and on a 1M-window
	// session it was the whole bug: a 575k-token span reached the summarizer as
	// its last 120k characters, so every human turn in that span -- including the
	// request that started the work -- was never sent, and the checkpoint the
	// model wrote reported that the ask was lost.
	compactionSummaryInputChars = 120_000
	// compactionSummaryHeadShare and compactionSummaryHeadMinChars decide how much
	// of a capped replay is spent on the BEGINNING of the span. A span that has to
	// be cut is cut in the middle, never at the head: the request that started the
	// work, and the constraints it carried, live in the first messages, while the
	// recent end is what the retained tail already continues from. DSH never hits
	// this case because it replays the whole range; a window-derived cap has to
	// keep both ends to be a smaller version of the same read.
	compactionSummaryHeadShare    = 5
	compactionSummaryHeadMinChars = 20_000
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
func (r *Runner) summarizeForCompaction(ctx context.Context, opened *session.Session, span session.SeqRange) (string, SummaryCall, error) {
	cfg := r.cfg.Compaction
	if cfg == nil {
		return "", SummaryCall{}, errors.New("this deployment has no summarizer")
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
	// InputTruncated says the replay dropped the middle of the span to fit the
	// routed window. A checkpoint written from a cut replay is a different claim
	// from one written from the whole span, and the log has to be able to say
	// which it holds.
	InputTruncated bool
}

// summarizeSpanCall is summarizeSpan plus the call envelope the durable summary
// records.
func (r *Runner) summarizeSpanCall(ctx context.Context, opened *session.Session, span session.SeqRange) (SummaryCall, error) {
	selection, route, client, err := r.answeredRoute(opened)
	if err != nil {
		return SummaryCall{}, err
	}
	_ = selection
	replayed, truncated, replayedChars := r.spanReplay(opened, span, int64(route.ContextWindow))
	messages := make([]llm.Message, 0, len(replayed)+1)
	messages = append(messages, replayed...)
	messages = append(messages, llm.Message{Role: "user", Content: compactionInstruction})
	// A replay bigger than the old fixed cap is a request that prefill takes much
	// longer over; keeping the 45s edge there would abort the very call the budget
	// was raised for.
	timeout := compactionSummaryTimeout
	if replayedChars > compactionSummaryInputChars {
		timeout = compactionSummaryLongTimeout
	}
	callCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	// Every text and reasoning delta the provider sent, in order, up to the cap.
	var seen []string
	req := r.summaryRequest(opened, route, messages)
	completion, err := client.Stream(callCtx, req, func(chunk llm.Chunk) error {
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
			code:     failureCodeOf(err),
			raw:      summarizerRawResponse(seen, completion),
			err:      err,
		}
	}
	text := strings.TrimSpace(completion.Text)
	if text == "" && len(req.Tools) > 0 {
		// The model answered with a tool call instead of a summary, and an empty one
		// at that: with the conversation's tool schema in front of it, this route
		// sometimes reaches for a tool rather than writing the checkpoint. Asked
		// without the schema, the same instruction produced a summary in every one of
		// eight trials, so the retry is the schema's absence, not luck.
		//
		// It costs one extra call on the failing path only. A summary call carries no
		// turn, so nothing else observes the second request.
		retry := req
		retry.Tools = nil
		var retrySeen []string
		retryCompletion, retryErr := client.Stream(callCtx, retry, func(chunk llm.Chunk) error {
			if len(retrySeen) < compactionSummaryRawChunkChars && chunk.Text != "" {
				retrySeen = append(retrySeen, chunk.Text)
			}
			return nil
		})
		if retryErr == nil {
			if retryText := strings.TrimSpace(retryCompletion.Text); retryText != "" {
				completion = retryCompletion
				text = retryText
				seen = retrySeen
			}
		}
	}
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
		MaxTokens: compactionSummaryMaxTokens,
		RawOutput: []map[string]any{{"type": "text", "text": text}},
		Streamed:  true,
		// What this call actually read, recorded beside the summary so a checkpoint
		// that cannot name the request is diagnosable from the log instead of from
		// the implementation.
		InputChars:     replayedChars,
		InputTruncated: truncated,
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
	for i := len(opened.Events()) - 1; i >= 0; i-- {
		event := opened.Events()[i]
		if event.Type != session.EventAssistantMessage {
			continue
		}
		var stored struct {
			Message struct {
				Source struct {
					Provider string `json:"provider"`
					Model    string `json:"model"`
				} `json:"source"`
			} `json:"message"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		if stored.Message.Source.Provider == "" || stored.Message.Source.Model == "" {
			continue
		}
		candidate := modelconfig.Selection{
			Provider: stored.Message.Source.Provider,
			Model:    stored.Message.Source.Model,
		}
		if resolved, resolvedClient, resolveErr := r.resolve(candidate); resolveErr == nil {
			return candidate, resolved, resolvedClient, nil
		}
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

// spanReplay is the conversation prefix one summarization call replays.
//
// It is the request's own projection (`buildHistory`) restricted to the span, not
// a second rendering of the same events: the prefix has to be byte-identical to
// what the last routed request sent, or the provider's warm cache is never
// reused. DSH builds its summarization input exactly this way
// (compaction-basic/src/region.ts: `buildSummarizationInput` replays every
// shadowed node through the request's own `deriveEventMessage`).
//
// The whole span goes in whenever the routed window can hold it. Only a span too
// large for the route is cut, and then it is cut in the MIDDLE: the head holds the
// ask and its constraints, the newest messages continue into the retained tail,
// and the gap is stated in the replay so the model does not read a hole as
// continuity. The system head is replayed verbatim and is not part of that budget.
func (r *Runner) spanReplay(opened *session.Session, span session.SeqRange, window int64) (replayed []llm.Message, truncated bool, chars int) {
	prefix, _ := r.buildHistory(opened, span)
	if len(prefix) == 0 {
		return nil, false, 0
	}
	system, conversation := prefix[0], prefix[1:]
	total := 0
	for _, message := range conversation {
		total += messageChars(message)
	}
	budget := summaryReplayChars(window)
	if total <= budget {
		return prefix, false, total
	}
	head := budget / compactionSummaryHeadShare
	if head < compactionSummaryHeadMinChars {
		head = compactionSummaryHeadMinChars
	}
	if head > budget {
		head = budget
	}
	kept, _ := splitSpan(conversation, head, budget-head)
	used := 0
	for _, message := range kept {
		used += messageChars(message)
	}
	out := make([]llm.Message, 0, len(kept)+1)
	out = append(out, system)
	out = append(out, kept...)
	return out, true, used
}

// summaryReplayChars is how much conversation a summary call may carry on one
// route, in characters.
//
// The answer is reserved first (the same maxTokens the call sends), then DSH's 8%
// safety slack. A window smaller than its own answer budget still gets half of
// itself: summarizing half a prompt beats refusing to summarize at all.
func summaryReplayChars(window int64) int {
	if window <= 0 {
		return compactionSummaryInputChars
	}
	spare := window - compactionSummaryMaxTokens - window/8
	if floor := window / 2; spare < floor {
		spare = floor
	}
	return int(spare) * charsPerToken
}

// splitSpan keeps `head` characters from the front and `tail` from the back, whole
// messages on both ends, and states how many messages fell out of the middle.
func splitSpan(messages []llm.Message, head, tail int) ([]llm.Message, int) {
	if len(messages) == 0 {
		return nil, 0
	}
	start, used := 0, 0
	for start < len(messages) {
		size := messageChars(messages[start])
		if used+size > head && start > 0 {
			break
		}
		used += size
		start++
	}
	if start > len(messages) {
		start = len(messages)
	}
	end, tailUsed := len(messages), 0
	for end > start {
		size := messageChars(messages[end-1])
		if tailUsed+size > tail && end < len(messages) {
			break
		}
		tailUsed += size
		end--
	}
	kept := make([]llm.Message, 0, start+1+len(messages)-end)
	kept = append(kept, messages[:start]...)
	omitted := end - start
	if omitted > 0 {
		kept = append(kept, llm.Message{Role: "user", Content: fmt.Sprintf(
			"[%d messages of this span are omitted here: the span was larger than this model's window. "+
				"Summarize what is shown, and say in the checkpoint that the middle of the span was not replayed.]",
			omitted)})
	}
	kept = append(kept, messages[end:]...)
	return kept, omitted
}

// messageChars prices one replayed message the way the estimator does, in
// characters: the budget is a character count, so the two have to agree.
func messageChars(message llm.Message) int {
	return int(estimateMessageTokens(message)) * charsPerToken
}

// lastRequestTools is the tool schema the last routed request actually sent.
//
// The schema is part of the cacheable prefix: a summarization call that omits it
// diverges from the request before the first message, which is why every summary
// used to be billed as a cold prompt. The header is the durable record of what was
// sent, so a toolset that changed since the last step cannot silently reshape the
// replay.
func (r *Runner) lastRequestTools(opened *session.Session) []llm.ToolDef {
	header, ok := lastRequestHeader(opened.Events())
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

// SetSummarizeCall installs the envelope-carrying summarizer on an already-built
// runner. The host uses this one so a compaction records what its call cost.
func (r *Runner) SetSummarizeCall(fn func(ctx context.Context, opened *session.Session, span session.SeqRange) (SummaryCall, error)) {
	r.mu.Lock()
	if r.cfg.Compaction == nil {
		r.cfg.Compaction = &CompactionConfig{}
	}
	r.cfg.Compaction.SummarizeCall = fn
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
	return llm.Request{
		Model: route.Model,
		// No ReasoningEffort: see the doc comment above.
		Messages: messages,
		// The request's own schema, so this call is a prefix of the last one and the
		// provider's cache can answer most of it.
		Tools:     r.lastRequestTools(opened),
		MaxTokens: compactionSummaryMaxTokens,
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
