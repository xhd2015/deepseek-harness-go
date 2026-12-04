package agent

import (
	"context"
	"encoding/json"
	"errors"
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
	// compactionSummaryMaxTokens caps what the summary may cost. DSH leaves this
	// at its headroom default (compaction-basic/src/config.ts: `maxTokens ??
	// headroomTokens`), and a smaller cap truncates the checkpoint mid-structure:
	// a real 500k-window session filled a 1,200-token budget exactly, so the
	// summary stopped inside its first section and the next turn resumed from a
	// half-written checkpoint.
	compactionSummaryMaxTokens = 65_536
	// compactionSummaryInputChars caps how much history is handed to the model.
	// The span being replaced can be tens of megabytes; a summary of it does not
	// need all of that in the prompt, and sending it would recreate the very
	// overflow the compaction exists to fix.
	compactionSummaryInputChars = 120_000
)

// The summarization directive, delivered as the FINAL user message after the
// replayed conversation, exactly as DSH words it (compaction-basic/src/
// summarizer.ts: COMPACTION_INSTRUCTION). Keeping it last is what makes the call a
// prefix of the conversation, so a provider's warm cache still applies.
const compactionInstruction = "You are now acting as a compaction engine for this AI coding assistant. " +
	"Condense the conversation ABOVE into a structured checkpoint that lets another model resume the work " +
	"with no loss of essential context.\n\n" +
	"Output EXACTLY the Markdown structure below: keep every section, in order. Use terse bullets, not prose " +
	"paragraphs. Write \"(none)\" for an empty section — never drop a section.\n\n" +
	"## Primary Request and Intent\n- [the user's original and evolving goals; quote verbatim where the exact wording matters]\n\n" +
	"## Key Technical Concepts\n- [technologies, frameworks, patterns, and conventions in play]\n\n" +
	"## Files and Code\n- [exact path: why it matters, key changes or snippets]\n\n" +
	"## Errors and Fixes\n- [error: how it was resolved, plus any related user feedback]\n\n" +
	"## Pending Jobs\n- [explicitly requested work not yet completed]\n\n" +
	"## Current Work\n- [precisely what was in progress at this checkpoint]\n\n" +
	"## Next Step\n- [the single next action, directly in line with the most recent request, or \"(none)\"]\n\n" +
	"## Critical Context\n- [decisions and their rationale, constraints, user preferences, open questions, data needed to continue]\n\n" +
	"Rules:\n- Write concise English engineering prose. Preserve exact file paths, commands, error strings, identifiers, " +
	"numeric values, function signatures, and syntax fragments.\n" +
	"- Capture user feedback and explicit instructions faithfully, especially corrections.\n" +
	"- Do NOT mention this summarization request or that the context was compacted.\n" +
	"- Output only the checkpoint text: do not call any tool or take any other action.\n" +
	"- If the conversation already contains a <compacted-summary> block, it is a PRIOR checkpoint. Do not copy " +
	"it forward verbatim: preserve still-true facts, drop stale ones, and merge newer information into a single " +
	"consolidated summary under the same structure."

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
// second full prompt, and the caller already has a model-free fallback that keeps
// compaction working: the point of the summary is quality, not correctness.
func (r *Runner) summarizeSpan(ctx context.Context, opened *session.Session, span session.SeqRange) (string, error) {
	call, err := r.summarizeSpanCall(ctx, opened, span)
	return call.Text, err
}

// SummaryCall is one summarization call's output and the facts DSH records beside
// it (compaction/summary: maxTokens, usage, rawOutput, llmStreamCall).
type SummaryCall struct {
	Text      string
	MaxTokens int64
	Usage     *session.CompactionUsage
	RawOutput []map[string]any
	Streamed  bool
}

// summarizeSpanCall is summarizeSpan plus the call envelope the durable summary
// records.
func (r *Runner) summarizeSpanCall(ctx context.Context, opened *session.Session, span session.SeqRange) (SummaryCall, error) {
	selection, route, client, err := r.answeredRoute(opened)
	if err != nil {
		return SummaryCall{}, err
	}
	_ = selection
	messages := []llm.Message{{Role: "system", Content: r.systemPromptFor(opened)}}
	messages = append(messages, spanMessages(opened.Events(), span, compactionSummaryInputChars)...)
	messages = append(messages, llm.Message{Role: "user", Content: compactionInstruction})
	callCtx, cancel := context.WithTimeout(ctx, compactionSummaryTimeout)
	defer cancel()
	completion, err := client.Stream(callCtx, llm.Request{
		Model:           route.Model,
		ReasoningEffort: route.ReasoningEffort,
		Messages:        messages,
		MaxTokens:       compactionSummaryMaxTokens,
		SessionID:       opened.ID(),
	}, func(llm.Chunk) error { return nil })
	if err != nil {
		return SummaryCall{}, err
	}
	text := strings.TrimSpace(completion.Text)
	if text == "" {
		return SummaryCall{}, errors.New("the model returned an empty summary")
	}
	call := SummaryCall{
		Text:      checkpointPreamble + "\n\n" + summaryOpenTag + "\n" + text + "\n" + summaryCloseTag,
		MaxTokens: compactionSummaryMaxTokens,
		RawOutput: []map[string]any{{"type": "text", "text": text}},
		Streamed:  true,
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
		fallback = r.catalog.Default
	}
	resolved, resolvedClient, resolveErr := r.resolve(fallback)
	if resolveErr != nil {
		return modelconfig.Selection{}, modelconfig.Route{}, nil, resolveErr
	}
	return fallback, resolved, resolvedClient, nil
}

// spanMessages replays the span as conversation messages, so the summarizer reads
// the same turns the model did instead of one flattened transcript.
//
// The cap is applied from the END: the newest part of the span is what the summary
// has to carry forward. Tool results travel as user text: keeping them as tool
// messages would require the matching calls, and the summary call carries no tools.
func spanMessages(events []session.Event, span session.SeqRange, maxChars int) []llm.Message {
	messages := make([]llm.Message, 0)
	used := 0
	for i := len(events) - 1; i >= 0; i-- {
		event := events[i]
		if event.Seq < span.Start || event.Seq > span.End {
			continue
		}
		message, ok := spanMessage(event)
		if !ok || strings.TrimSpace(message.Content) == "" {
			continue
		}
		if used+len(message.Content) > maxChars && len(messages) > 0 {
			break
		}
		used += len(message.Content)
		messages = append(messages, message)
	}
	// Reversed back to conversation order.
	for left, right := 0, len(messages)-1; left < right; left, right = left+1, right-1 {
		messages[left], messages[right] = messages[right], messages[left]
	}
	return messages
}

// spanMessage renders one event as the message the conversation held.
func spanMessage(event session.Event) (llm.Message, bool) {
	switch event.Type {
	case session.EventUserMessage:
		var stored transcriptMessage
		if json.Unmarshal(event.Data, &stored) != nil {
			return llm.Message{}, false
		}
		return llm.Message{Role: "user", Content: assistantText(stored.Content)}, true
	case session.EventAssistantMessage:
		var stored struct {
			Message transcriptMessage `json:"message"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			return llm.Message{}, false
		}
		return llm.Message{Role: "assistant", Content: assistantText(stored.Message.Content)}, true
	case session.EventToolResult:
		var stored struct {
			Message transcriptMessage `json:"message"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			return llm.Message{}, false
		}
		text := assistantText(stored.Message.Content)
		if strings.TrimSpace(text) == "" {
			return llm.Message{}, false
		}
		return llm.Message{Role: "user", Content: "Tool result:\n" + text}, true
	}
	return llm.Message{}, false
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
