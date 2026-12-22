package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// Compaction keeps a long session inside the model's window.
//
// Two ways in, one mechanism: an automatic compaction when the measured context
// crosses the budget, and a manual `/compact` when the user asks for one. Both
// write the same four events, so a reader cannot tell them apart except by the
// reason recorded on the start event.

// ErrCompactionSummary marks an unavailable, failed, or insufficient checkpoint.
var ErrCompactionSummary = errors.New("compaction could not produce a useful summary")

// Compaction lifecycle sentinels classify the other expected outcomes an API
// caller acts on: the agent was busy, the span moved under the summary, or the
// maintenance activity was cancelled.
var (
	// ErrCompactionBusy marks a manual compaction refused because a turn or another
	// compaction owns the agent.
	ErrCompactionBusy = errors.New("compaction is unavailable while the agent is busy")
	// ErrCompactionChanged marks a selected span that changed during summarization.
	ErrCompactionChanged = errors.New("the compacted history changed during compaction")
	// ErrCompactionCancelled marks a compaction aborted by the maintenance activity.
	ErrCompactionCancelled = errors.New("compaction was cancelled")
)

// Compaction defaults, matching DSH's basic backend.
const (
	// compactionThresholdRatio is the share of the window at which pressure
	// triggers. Below it the session is still working with room to spare.
	compactionThresholdRatio = 0.8
	// compactionRetainRatio is what stays after a compaction: enough recent
	// conversation that the model still knows what it was doing.
	compactionRetainRatio = 0.16
	// compactionHeadroomTokens is the slack DSH keeps below the ratio so the
	// retained tail and the next step still have room after a compaction.
	compactionHeadroomTokens = 65_536
	// compactionMinMessages is the preferred minimum number of recent nodes to retain.
	compactionMinMessages = 6
)

// CompactionConfig configures the runner's automatic compaction.
type CompactionConfig struct {
	// ContextWindowTokens is the routed model's capacity. Zero disables the
	// automatic trigger: without a window there is no pressure to measure.
	ContextWindowTokens int64
	// ThresholdRatio overrides the default trigger share.
	ThresholdRatio float64
	// RetainRatio overrides the default retained share.
	RetainRatio float64
	// HeadroomTokens overrides the default slack below the ratio.
	HeadroomTokens int64
	// AbsoluteThresholdTokens is the absolute context size at or above which
	// automatic compaction triggers, independent of the model window. Zero
	// leaves the ratio-only budget; the effective trigger is the smaller of
	// this cap and the ratio budget.
	AbsoluteThresholdTokens int64
	// Summarize writes the replacement text. A failure aborts this compaction and
	// leaves the history untouched, the way DSH's summarize hook does: a fold
	// without its summary would replace the model's actual history with a line
	// that says a fold happened.
	Summarize func(ctx context.Context, opened *session.Session, span session.SeqRange) (string, error)
	// SummarizeCall is Summarize plus the call facts the durable summary records
	// (maxTokens, usage, rawOutput, llmStreamCall). Installed by SetSummarizer.
	SummarizeCall func(ctx context.Context, opened *session.Session, span session.SeqRange) (SummaryCall, error)
	// SummarizeRouteCall is the route-aware form of SummarizeCall: it is told
	// which route the compaction resolved (a manual suggestion, the session's
	// last selection, or the legacy answered route), so the summarizer can run
	// on that model instead of re-deriving one of its own.
	SummarizeRouteCall SummarizeRouteCall
}

// CompactionRules is the neutral pair of automatic-compaction rules a caller
// can set on a running runner. Zero values mean "not set": Percent 0 keeps the
// configured/default ratio, AbsoluteTokens 0 leaves the ratio as the only
// trigger. Percent is a fraction of the routed model's window in (0, 1), not a
// percentage; when both are set the effective trigger is whichever is smaller.
type CompactionRules struct {
	Percent        float64 `json:"percent,omitempty"`
	AbsoluteTokens int64   `json:"absoluteTokens,omitempty"`
}

// ValidateCompactionRules reports whether a rule set can be applied. Zero is
// always allowed (unset), Percent must lie strictly in (0, 1) and
// AbsoluteTokens must not be negative.
func ValidateCompactionRules(rules CompactionRules) error {
	if math.IsNaN(rules.Percent) || math.IsInf(rules.Percent, 0) || rules.Percent < 0 || rules.Percent >= 1 {
		return fmt.Errorf("compaction percent must be a fraction in (0, 1) where 0.8 means 80%% (0 unsets); got %v", rules.Percent)
	}
	if rules.AbsoluteTokens < 0 {
		return fmt.Errorf("compaction absoluteTokens must be zero or positive, where zero means unset; got %d", rules.AbsoluteTokens)
	}
	return nil
}

// CompactionRules returns the rules currently configured on the runner. Zero
// fields report "not set", never the runner's implicit defaults.
func (r *Runner) CompactionRules() CompactionRules {
	rules := r.compactionRules.Load()
	if rules == nil {
		return CompactionRules{}
	}
	return *rules
}

// SetCompactionRules replaces the runner's automatic-compaction rules. The
// value is swapped atomically so a turn measuring its budget reads one
// consistent policy; the next pre-step check uses it.
func (r *Runner) SetCompactionRules(rules CompactionRules) {
	copied := rules
	r.compactionRules.Store(&copied)
}

// compactionBudget resolves the pressure numbers one run compares against, for
// the model the session is routed to.
//
// The window belongs to the model, not to the deployment. `ContextWindowTokens`
// is resolved once at boot from the catalog default, so a session that selected a
// different model was measured against the wrong capacity: with a real window
// smaller than the default, a "successful" compaction still exceeded it and the
// next prompt was refused for length. The session's own selection wins here, and
// the boot default is only the fallback for a session that never picked one.
//
// It resolves the route with no suggestion; the manual path calls
// compactionBudgetFor with the suggestion it was handed.
func (r *Runner) compactionBudget(opened *session.Session) *session.CompactionBudget {
	route, err := r.compactionChoice(opened, nil)
	if err != nil {
		return nil
	}
	return r.compactionBudgetFor(opened, route)
}

// compactionBudgetFor resolves the pressure numbers for one already-chosen
// compaction route. The window, the reserved completion cap and the window
// source all come from that route, so a compaction never measures one model's
// window while calling another model.
func (r *Runner) compactionBudgetFor(opened *session.Session, route SummaryRoute) *session.CompactionBudget {
	cfg := r.cfg.Compaction
	if cfg == nil {
		return nil
	}
	window := int64(route.Route.ContextWindow)
	source := ""
	if window > 0 {
		source = compactionWindowSource(route)
	} else if cfg.ContextWindowTokens > 0 {
		// A catalog that resolved nothing is the legacy single-route deployment.
		// Its configured window is the only capacity there is.
		window = cfg.ContextWindowTokens
		source = "configured"
	}
	if window <= 0 {
		return nil
	}
	threshold := 0.0
	absolute := int64(0)
	if rules := r.compactionRules.Load(); rules != nil {
		// A present policy is authoritative even when both fields are zero:
		// clearing through the rules endpoint must not resurrect the values
		// the runner was constructed with.
		threshold = rules.Percent
		absolute = rules.AbsoluteTokens
	} else {
		threshold = cfg.ThresholdRatio
		absolute = cfg.AbsoluteThresholdTokens
	}
	if threshold <= 0 {
		threshold = compactionThresholdRatio
	}
	retain := cfg.RetainRatio
	if retain <= 0 {
		retain = compactionRetainRatio
	}
	headroom := cfg.HeadroomTokens
	if headroom <= 0 {
		headroom = compactionHeadroomTokens
	}
	// DSH's three-part budget (compaction-basic/src/config.ts:174-201): the
	// answer reserves part of the window, headroom keeps slack under the ratio,
	// and the trigger is the smaller of the ratio and what is left.
	reserved := maxTokensForRoute(route.Route)
	if reserved < 0 || reserved >= window {
		reserved = 0
	}
	messageBudget := window - reserved
	ratioSlack := messageBudget - int64(float64(messageBudget)*threshold)
	if headroom > ratioSlack {
		headroom = ratioSlack
	}
	if headroom < 0 {
		headroom = 0
	}
	pressureBudget := messageBudget - headroom
	thresholdTokens := int64(float64(window) * threshold)
	if pressureBudget < thresholdTokens {
		thresholdTokens = pressureBudget
	}
	if thresholdTokens < 0 {
		thresholdTokens = 0
	}
	// An absolute cap is the second, window-independent rule: when it is
	// smaller than the ratio budget it becomes the trigger, and the retained
	// tail scales from it so the tail always stays below what fires.
	retainBase := messageBudget
	thresholdSource := session.ThresholdSourceRatio
	if absolute > 0 && absolute < thresholdTokens {
		thresholdTokens = absolute
		thresholdSource = session.ThresholdSourceAbsolute
		retainBase = absolute
	}
	return &session.CompactionBudget{
		ContextWindowTokens:      window,
		ReservedCompletionTokens: reserved,
		HeadroomTokens:           headroom,
		ThresholdRatio:           threshold,
		ThresholdTokens:          thresholdTokens,
		RetainTokens:             int64(float64(retainBase) * retain),
		AbsoluteThresholdTokens:  absolute,
		ThresholdSource:          thresholdSource,
		WindowSource:             source,
	}
}

// shouldCompact reports whether the session's surface has crossed the threshold.
//
// The measure is the surface's own size, not the whole log: a session that has
// already been compacted keeps its full history on disk and must not keep
// triggering on bytes it no longer sends.
// A window that cannot be resolved disables the automatic trigger entirely: with no
// capacity to measure against there is no pressure to act on, and compacting blind
// would replace history without any way to say whether it helped.
func (r *Runner) shouldCompact(opened *session.Session) (*session.CompactionBudget, bool) {
	budget, _, pressure := r.shouldCompactWithRoute(opened)
	return budget, pressure
}

// shouldCompactWithRoute is shouldCompact with the route the budget was resolved
// for, so the caller that then compacts runs the summary on the same model.
func (r *Runner) shouldCompactWithRoute(opened *session.Session) (*session.CompactionBudget, SummaryRoute, bool) {
	route, err := r.compactionChoice(opened, nil)
	if err != nil {
		return nil, SummaryRoute{}, false
	}
	budget := r.compactionBudgetFor(opened, route)
	if budget == nil {
		return nil, route, false
	}
	pressure, _, _ := r.pressureTokens(opened)
	return budget, route, pressure >= budget.ThresholdTokens
}

// frameEstimateBefore returns the heuristic price of the request measured by the
// last request/frame row before one seq, which is the estimated pressure at that
// moment.
func frameEstimateBefore(events []session.Event, seq int64) (int64, bool) {
	for i := len(events) - 1; i >= 0; i-- {
		event := events[i]
		if event.Seq >= seq || event.Type != session.EventRequestFrame {
			continue
		}
		var stored struct {
			Surface int64 `json:"surface"`
			System  int64 `json:"system"`
			Tools   int64 `json:"tools"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		return stored.Surface + stored.System + stored.Tools, true
	}
	return 0, false
}

// eventAtSeq returns one event by seq.
func eventAtSeq(events []session.Event, seq int64) (session.Event, bool) {
	for _, event := range events {
		if event.Seq == seq {
			return event, true
		}
	}
	return session.Event{}, false
}

// billedUsage returns the provider's own token price of the last answered
// request: the prompt it billed plus the answer it produced.
//
// DSH anchors its pressure on exactly this (token-meter/src/index.ts: "usage"
// baseline) because a heuristic cannot know how a provider tokenizes. Its
// fields are the adapter's: input, cache read, cache write and output are the
// four disjoint buckets DSH sums.
func billedUsage(events []session.Event) (tokens int64, seq int64, ok bool) {
	for i := len(events) - 1; i >= 0; i-- {
		event := events[i]
		if event.Type != session.EventAssistantMessage {
			continue
		}
		var stored struct {
			Usage *struct {
				InputTokens      int `json:"inputTokens"`
				OutputTokens     int `json:"outputTokens"`
				CacheReadTokens  int `json:"cacheReadTokens"`
				CacheWriteTokens int `json:"cacheWriteTokens"`
			} `json:"usage"`
		}
		if json.Unmarshal(event.Data, &stored) != nil || stored.Usage == nil {
			continue
		}
		sum := int64(stored.Usage.InputTokens + stored.Usage.OutputTokens +
			stored.Usage.CacheReadTokens + stored.Usage.CacheWriteTokens)
		if sum <= 0 {
			continue
		}
		return sum, event.Seq, true
	}
	return 0, 0, false
}

// pressureTokens is the occupancy the next request starts from.
//
// DSH takes the last billed request as a baseline and adds the surface the
// conversation gained since (`token-meter` measure: `baseline + (surface_now -
// surface_at_anchor)`). The frame written just before the answered request is
// that anchor's estimate, so the delta is now minus then. Taking the larger of
// billed and the whole estimate instead would stop at the anchor value and miss
// everything that arrived after it until the estimate caught up.
//
// The second return says which number was used and the third names the anchor,
// so a compaction can record why it fired instead of leaving the reader to guess
// between two estimators.
func (r *Runner) pressureTokens(opened *session.Session) (int64, string, int64) {
	estimated := r.requestFrameTokens(opened)
	ctx := context.Background()
	var billed int64
	anchor, found, err := opened.FindEvent(ctx, session.EventAssistantMessage, -1, func(event session.Event) bool {
		var valid bool
		billed, _, valid = billedUsage([]session.Event{event})
		return valid
	})
	if err != nil || !found {
		return estimated, "estimated", 0
	}
	anchorSeq := anchor.Seq
	var anchorEstimate int64
	var ok bool
	if anchorSeq > 0 {
		_, _, err = opened.FindEvent(ctx, session.EventRequestFrame, anchorSeq-1, func(event session.Event) bool {
			anchorEstimate, ok = frameEstimateBefore([]session.Event{event}, anchorSeq)
			return ok
		})
		if err != nil {
			return estimated, "estimated", 0
		}
	}
	if ok {
		anchorEstimate += eventTokens(anchor)
	}
	// The provider's number is only an anchor when it is at least what the
	// heuristic priced for that same request; otherwise the two disagree about
	// what the request even was, and the surface price is the safer answer.
	if !ok || billed < anchorEstimate {
		return estimated, "estimated", 0
	}
	// The delta is signed on purpose, and only the total is floored.
	//
	// A compaction, a prune, or an edit removes surface the anchor was billed
	// for, and the billed number cannot know that: it is the provider's price of
	// a request that has already happened. The heuristic's drop is therefore the
	// only evidence that the session got smaller, and flooring it away leaves the
	// stale billed number in place forever. The retry loop then re-reads the same
	// pressure after every pass, believes the compaction failed, spends its one
	// retry on a span that no longer exists, and logs "still above threshold"
	// while the next request is already a fraction of the window.
	//
	// DSH does exactly this (token-meter/src/index.ts: `totalTokens:
	// Math.max(0, baseline.tokens + surfaceDeltaTokens)`), so a negative delta
	// shrinks the total there too.
	pressure := billed + (estimated - anchorEstimate)
	if pressure < 0 {
		pressure = 0
	}
	return pressure, "usage", anchorSeq
}

// compactSurface selects the span to replace and writes the compaction.
//
// The selection keeps the newest messages and the system head. It is deliberately
// conservative: compacting too little costs one more later compaction, while
// compacting too much removes the context the model was still using.
func (r *Runner) compactSurface(ctx context.Context, opened *session.Session, budget *session.CompactionBudget, turn *int64, sourceCommandID string) (bool, error) {
	route, err := r.compactionChoice(opened, nil)
	if err != nil {
		return false, err
	}
	return r.compactSurfaceWithRoute(ctx, opened, budget, turn, sourceCommandID, route)
}

// compactSurfaceWithRoute is compactSurface for an already-chosen compaction
// route: the span is fitted to that route's window, the summary is written by
// that route, and compaction/summary records that provider and model.
func (r *Runner) compactSurfaceWithRoute(ctx context.Context, opened *session.Session, budget *session.CompactionBudget, turn *int64, sourceCommandID string, route SummaryRoute) (bool, error) {
	selected, err := compactableNodes(ctx, opened, budget)
	if err != nil {
		return false, err
	}
	if len(selected) == 0 {
		return false, r.compactionResultCheck(opened, budget)
	}
	provider, model := r.Provider(), r.Model()
	if route.Route.Provider != "" && route.Route.Model != "" {
		provider, model = route.Route.Provider, route.Route.Model
	}
	window := int64(route.Route.ContextWindow)
	id := "compaction-" + session.NewID()
	// DSH writes compaction/start before summarization: the durable marker is the
	// compaction lock while the model call is in flight (compaction-basic/src/
	// region.ts). It precedes fit and summarize so every later failure closes this
	// one bracket with exactly one compaction/end.
	if err := opened.BeginCompaction(session.CompactionInput{
		CompactionID:    id,
		Turn:            turn,
		Budget:          budget,
		SourceCommandID: sourceCommandID,
	}); err != nil {
		if errors.Is(err, session.ErrCompactionActive) {
			return false, fmt.Errorf("%w: %v", ErrCompactionBusy, err)
		}
		return false, err
	}
	selected, err = r.fitSummaryNodes(ctx, opened, selected, window)
	if err != nil {
		return false, r.recordCompactionFailure(opened, budget, turn, sourceCommandID, id, err)
	}
	// A range that is nothing but a previous checkpoint cannot close an excess: the
	// summary would summarize a summary, paying a model call to keep the same
	// tokens. DSH refuses this case instead of looping (compaction-basic/src/
	// index.ts: "selected range is only a prior checkpoint").
	if budget != nil {
		pressure, _, _ := r.pressureTokens(opened)
		if err := checkpointOnlyRefusal(selected, budget, pressure); err != nil {
			return false, r.recordCompactionFailure(opened, budget, turn, sourceCommandID, id, err)
		}
	}
	span := session.SeqRange{Start: selected[0].Seq, End: selected[len(selected)-1].Seq}
	summary, call, err := r.summarizeForCompaction(ctx, opened, span, route)
	if err != nil {
		if ctx.Err() != nil {
			failure := r.closeCompactionFailure(opened, budget, turn, sourceCommandID, id, err)
			return false, fmt.Errorf("%w: %v", ErrCompactionCancelled, failure)
		}
		return false, r.recordCompactionFailure(opened, budget, turn, sourceCommandID, id, err)
	}
	tokenCount := int64(0)
	shadowedSeqs := make([]int64, len(selected))
	for i, event := range selected {
		shadowedSeqs[i] = event.Seq
		// The replacement is priced as the surface it removes, the way DSH's
		// shadow price is: derived messages, not the event envelopes.
		tokenCount += event.price
	}
	replayedTokens := tokenCount
	if call.InputChars > 0 {
		replayedTokens = int64(call.InputChars / charsPerToken)
	}
	checkpointTokens := estimateMessageTokens(llm.Message{Role: "user", Content: summary})
	if checkpointTokens >= replayedTokens {
		err := fmt.Errorf("summary is not smaller than the selected history (%d estimated tokens, selected %d)",
			checkpointTokens, replayedTokens)
		return false, r.recordCompactionFailure(opened, budget, turn, sourceCommandID, id, err)
	}
	// An automatic compaction records the reading that admitted it; a manual one
	// (turn is nil) has no threshold behind it and nothing to explain.
	var pressure *session.CompactionPressure
	if turn != nil {
		tokens, source, anchorSeq := r.pressureTokens(opened)
		pressure = &session.CompactionPressure{Tokens: tokens, Source: source, AnchorSeq: anchorSeq}
	}
	if err := opened.CommitCompaction(session.CompactionInput{
		CompactionID:       id,
		Turn:               turn,
		Budget:             budget,
		Pressure:           pressure,
		Summary:            summary,
		Range:              span,
		ShadowedTokenCount: tokenCount,
		ShadowedSeqs:       shadowedSeqs,
		Provider:           provider,
		Model:              model,
		SourceCommandID:    sourceCommandID,
		MaxTokens:          call.MaxTokens,
		Usage:              call.Usage,
		RawOutput:          call.RawOutput,
		LLMStreamCall:      call.Streamed,
		InputChars:         call.InputChars,
		InputTruncated:     call.InputTruncated,
	}); err != nil {
		failure := r.closeCompactionFailure(opened, budget, turn, sourceCommandID, id, err)
		if errors.Is(err, session.ErrCompactionChanged) {
			return false, fmt.Errorf("%w: %w: %v", ErrCompactionSummary, ErrCompactionChanged, failure)
		}
		return false, fmt.Errorf("%w: %v", ErrCompactionSummary, failure)
	}
	if budget != nil && budget.RetainTokens > 0 {
		r.logf("session %s: compacted span %d..%d, window %d tokens (%s), retain target %d",
			opened.ID(), span.Start, span.End, budget.ContextWindowTokens, budget.WindowSource, budget.RetainTokens)
	}
	// Measure the result with the same estimator the next request is measured with.
	//
	// A compaction that writes a summary and frees nothing usable is the failure
	// this check exists for: `/compact` reported success while the next prompt was
	// still refused for length. The two numbers go in the error so the claim can be
	// checked instead of believed.
	return true, r.compactionResultCheck(opened, budget)
}

// closeCompactionFailure closes the bracket opened by compactSurfaceWithRoute
// without replacing its span, preserving the original cause.
func (r *Runner) closeCompactionFailure(opened *session.Session, budget *session.CompactionBudget, turn *int64, sourceCommandID, id string, err error) error {
	r.logf("session %s: summarize span: %v", opened.ID(), err)
	if recordErr := opened.FailCompaction(session.CompactionFailureInput{
		CompactionID: id, Turn: turn, Budget: budget, SourceCommandID: sourceCommandID,
		Error: err.Error(), RawResponse: summarizerRawResponseOf(err),
	}); recordErr != nil {
		err = fmt.Errorf("%v (failed to record compaction: %w)", err, recordErr)
	}
	return err
}

// recordCompactionFailure closes the failed attempt without replacing its span
// and reports it as the compaction failure class.
func (r *Runner) recordCompactionFailure(opened *session.Session, budget *session.CompactionBudget, turn *int64, sourceCommandID, id string, err error) error {
	return fmt.Errorf("%w: %v", ErrCompactionSummary, r.closeCompactionFailure(opened, budget, turn, sourceCommandID, id, err))
}

// compactionResultCheck reports the session as unusable when the surface still
// exceeds the window after a compaction.
//
// The measure is the same fixed estimator, over the same surface, that the next
// request is built from: checking with a different number would let a compaction
// pass its own test and fail the request it was meant to enable.
func (r *Runner) compactionResultCheck(opened *session.Session, budget *session.CompactionBudget) error {
	if budget == nil || budget.ContextWindowTokens <= 0 {
		return nil
	}
	surface, system, tools := r.requestFrameBreakdown(opened)
	if remaining := surface + system + tools; remaining >= budget.ContextWindowTokens {
		return fmt.Errorf(
			"%w: compaction/ineffective: needs %d input tokens (surface %d + system %d + tools %d), window %d (%s)",
			ErrCompactionSummary, remaining, surface, system, tools, budget.ContextWindowTokens, budget.WindowSource)
	}
	return nil
}

// summarizerRetainTokens sizes the retained tail so the summarization request
// itself still fits the routed window.
//
// The pressure path keeps a fixed share of the window, but a forced compaction
// (overflow recovery, `/compact`) exists to make the session fit now: what stays
// has to be the part the summarizer call can still send, and never so much that
// nothing is left to compact. DSH prices it as
// `min(total - window + 8% safety, surface - first compactable node)`
// (compaction-basic/src/region.ts: retainTokensForSummarizer).
func summarizerRetainTokens(totalTokens, contextWindow, surfaceTokens, firstCompactableTokens int64) int64 {
	if contextWindow <= 0 {
		return 0
	}
	computed := totalTokens - summaryPromptLimit(contextWindow)
	if computed < 0 {
		computed = 0
	}
	first := firstCompactableTokens
	if first < 1 {
		first = 1
	}
	limit := surfaceTokens - first
	if limit < 0 {
		limit = 0
	}
	if computed < limit {
		return computed
	}
	return limit
}

var firstCompactableNode = errors.New("found the first compactable context node")

// summarizerRetain keeps enough recent history out of a forced summary to
// account for the summarizer's window and the observed request pressure.
func (r *Runner) summarizerRetain(opened *session.Session, budget *session.CompactionBudget) int64 {
	route, err := r.compactionChoice(opened, nil)
	if err != nil {
		route = SummaryRoute{Source: summaryRouteConfigured}
	}
	return r.summarizerRetainFor(opened, budget, route)
}

// summarizerRetainFor is summarizerRetain for an already-chosen compaction
// route: the window the summary request must fit is that route's, not whichever
// model last answered or was selected last.
func (r *Runner) summarizerRetainFor(opened *session.Session, budget *session.CompactionBudget, route SummaryRoute) int64 {
	window := budget.ContextWindowTokens
	if route.Route.ContextWindow > 0 {
		window = int64(route.Route.ContextWindow)
	}
	pressure, _, _ := r.pressureTokens(opened)
	first := int64(0)
	if snapshot, err := opened.OpenModelContext(context.Background()); err == nil {
		err := snapshot.WalkNodes(context.Background(), func(event session.Event) error {
			if session.SurfaceType(event.Type) && event.Type != session.EventSystemMessage {
				first = eventTokens(event)
				return firstCompactableNode
			}
			return nil
		})
		snapshot.Close()
		if err != nil && !errors.Is(err, firstCompactableNode) {
			r.logf("session %s: price the first context node: %v", opened.ID(), err)
		}
	}
	return summarizerRetainTokens(pressure, window, r.surfaceTokens(opened), first)
}

// surfaceTokens is the size of the conversation part of the next request.
func (r *Runner) surfaceTokens(opened *session.Session) int64 {
	var tools []llm.ToolDef
	if r.tools != nil {
		tools = r.tools.toolsFor(presetIDOf(opened))
	}
	request, err := r.prepareModelRequest(context.Background(), opened, tools, false)
	if err != nil {
		r.logf("session %s: estimate model context: %v", opened.ID(), err)
		return 0
	}
	defer request.close()
	return request.tokens
}

// requestFrameTokens is what the next request actually costs: the conversation
// plus the system prompt and the tool schemas that travel with every call.
//
// Measuring only the conversation is how a compaction passes its own check and the
// request still fails: the system prompt and twenty tool schemas are real tokens on
// the wire, and on a loaded preset they are not a rounding error. The window belongs
// to the whole frame, so the check has to compare the whole frame.
func (r *Runner) requestFrameTokens(opened *session.Session) int64 {
	surface, system, tools := r.requestFrameBreakdown(opened)
	return surface + system + tools
}

// requestFrameBreakdown is the three parts, for a diagnostic that has to say which
// one is responsible.
func (r *Runner) requestFrameBreakdown(opened *session.Session) (surface, system, tools int64) {
	system, tools = r.frameFixedTokens(opened)
	return r.surfaceTokens(opened), system, tools
}

func (r *Runner) frameFixedTokens(opened *session.Session) (system, tools int64) {
	if prompt := r.systemPromptFor(opened); prompt != "" {
		system = estimateTokens(prompt)
	}
	if r.tools != nil {
		if encoded, err := json.Marshal(r.tools.toolsFor(presetIDOf(opened))); err == nil {
			tools = estimateTokens(string(encoded))
		}
	}
	return system, tools
}

// CompactOptions is one manual compaction request.
type CompactOptions struct {
	// SourceCommandID names the manual command that asked for this compaction,
	// DSH's `sourceCommandId` on compaction/start and /summary. Empty for a
	// compaction that no command row started.
	SourceCommandID string
	// Model is the caller's suggestion for the summarization route. It applies to
	// this compaction only and does not change the session's model/selection. A
	// suggestion the catalog cannot resolve is logged and ignored, falling back to
	// the session's last selection.
	Model *modelconfig.Selection
}

// CompactNow answers the manual `/compact` command.
//
// It refuses while a turn is running: compacting the span a live turn is reading
// would replace the very events the model has already been shown this step.
func (r *Runner) CompactNow(sessionID string) (bool, error) {
	return r.Compact(sessionID, CompactOptions{})
}

// CompactCommand is CompactNow for a manual command, recording the command that
// asked for it (DSH's `sourceCommandId` on compaction/start and /summary).
func (r *Runner) CompactCommand(sessionID, sourceCommandID string) (bool, error) {
	return r.Compact(sessionID, CompactOptions{SourceCommandID: sourceCommandID})
}

// Compact runs one manual compaction.
//
// The summarization route is resolved once — the caller's suggestion, then the
// session's last selected model, then the legacy answered route — and the same
// choice drives the window budget, the retained tail and the route recorded on
// the summary. Compacting with the model that last answered instead of the model
// the session selected is what left a session unable to recover after a model
// switch away from a failing route: the summary kept calling the old model and
// the turn failed before the new model could ever answer.
func (r *Runner) Compact(sessionID string, opts CompactOptions) (bool, error) {
	if r.cfg.Store == nil {
		// Without a store there is no way to reach a session this call was not
		// handed; saying so beats crashing on a nil handle.
		return false, fmt.Errorf("compaction needs a session store")
	}
	opened, err := r.cfg.Store.Open(sessionID)
	if err != nil {
		return false, err
	}
	var compacted bool
	err = r.RunMaintenance(opened, func(ctx context.Context) error {
		// The manual path prunes too, for the same reason the automatic one does: a
		// user who asked for a smaller session gets the cheap win first.
		if _, err := r.PruneSession(opened); err != nil {
			return err
		}
		route, err := r.compactionChoice(opened, opts.Model)
		if err != nil {
			return err
		}
		// The manual path resolves the same budget the automatic one does. Passing nil
		// here is what let `/compact` report success without freeing anything usable:
		// with no budget there is no window to measure the result against, and no
		// retained-token cap to choose the tail by.
		budget := r.compactionBudgetFor(opened, route)
		if budget == nil {
			return fmt.Errorf("compaction needs a known context window; this session's model declares none")
		}
		// The forced path retains the tail needed to fit the summary request.
		budget.RetainTokens = r.summarizerRetainFor(opened, budget, route)
		compacted, err = r.compactSurfaceWithRoute(ctx, opened, budget, nil, opts.SourceCommandID, route)
		return err
	})
	if err != nil {
		if errors.Is(err, ErrAgentBusy) {
			return false, fmt.Errorf("%w: %v", ErrCompactionBusy, err)
		}
		return compacted, err
	}
	return compacted, nil
}

// compactableNodes selects the surface nodes a compaction replaces.
//
// It ends before the retained tail and never touches a system message, an open
// turn, or a span an earlier compaction already replaced.
func compactableNodes(ctx context.Context, opened *session.Session, budget *session.CompactionBudget) ([]compactionNode, error) {
	// Choose from the surface, never from the raw log.
	//
	// A replacement is resolved by seq *in the surface*: the reader looks
	// startSeq and endSeq up in the folded node list and throws when either is
	// missing (core/session/src/surface.ts: state.nodes.indexOf(op.startSeq)).
	// A range bounded by bookkeeping rows — seq 0 is model/selection in a fresh
	// session — is therefore unreadable: the reader rejects the op, the
	// replacement never lands, and the transcript keeps both the old messages and
	// no checkpoint. Measuring the surface also keeps the next range starting at
	// the previous checkpoint instead of restarting at seq 0.
	snapshot, err := opened.OpenModelContext(ctx)
	if err != nil {
		return nil, err
	}
	defer snapshot.Close()
	var nodes []compactionNode
	err = snapshot.WalkNodes(ctx, func(event session.Event) error {
		if session.SurfaceType(event.Type) && event.Type != session.EventSystemMessage {
			if len(nodes) >= opened.MaterializeLimit()/128 {
				return session.ErrReadBudget
			}
			nodes = append(nodes, compactionNodeOf(event))
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(nodes) < 2 {
		return nil, nil
	}
	// Keep the tail: the newest messages are what the model is working on.
	//
	// The tail is measured in tokens, not in messages. A count is a proxy that
	// breaks exactly where it matters: a session whose messages are large keeps a
	// fifth of them and still holds more than the window, so a "successful"
	// compaction leaves nothing usable. The window is a token budget, so what is
	// retained has to be one too.
	keepFrom := 0
	if budget == nil {
		keepFrom = len(nodes) - min(int((opened.LastSeq()+1)/5), len(nodes))
	} else {
		keepFrom = retainedFrom(nodes, budget.RetainTokens)
	}
	if keepFrom > 0 {
		// Never split a tool-call from its result: DSH walks the cut back until the
		// pairing balances (compaction-basic/src/region.ts:194-205). A cut in the
		// middle of a pair hands the model an orphaned call or result, and the
		// provider refuses the next request for it.
		cuts := balancedCuts(opened.Events(session.EventStepEnd), nodes)
		for keepFrom > 0 && !cuts[keepFrom] {
			keepFrom--
		}
	}
	if keepFrom == 0 {
		return nil, nil
	}
	return nodes[:keepFrom], nil
}

// retainedFrom returns the first index retained after compaction. It keeps
// enough recent nodes to meet the token target while leaving an older prefix.
func retainedFrom(nodes []compactionNode, retainTokens int64) int {
	used := int64(0)
	keep := 0
	minTail := min(compactionMinMessages, len(nodes)-1)
	for i := len(nodes) - 1; i > 0; i-- {
		used += nodes[i].price
		keep++
		if keep >= minTail && used >= retainTokens {
			break
		}
	}
	return len(nodes) - keep
}

// compactionRetainCount is how many surface nodes the replacement keeps.
func compactionRetainCount(events []session.Event) int {
	if len(events) < 4 {
		return len(events)
	}
	return len(events) / 5
}

// estimateTokens approximates the meter's fixed estimator: one token per four
// bytes. It is not exact, and it does not need to be — the threshold compares a
// budget with a magnitude.
func estimateTokens(text string) int64 {
	if text == "" {
		return 0
	}
	return int64(len(text)/4) + 1
}

// SetCompactionWindow installs the window a runner compacts against when its
// sessions select no model of their own.
//
// Exported for embedders and tests that provide the capacity out of band instead of
// through a catalog: without a window there is no pressure to measure, so automatic
// compaction is off and a manual `/compact` is refused rather than run blind.
func (r *Runner) SetCompactionWindow(tokens int64) {
	r.mu.Lock()
	if r.cfg.Compaction == nil {
		r.cfg.Compaction = &CompactionConfig{}
	}
	r.cfg.Compaction.ContextWindowTokens = tokens
	r.mu.Unlock()
}

// The estimator DSH uses (packages/llm/token-meter/src/estimate.ts): a fixed
// CHARS_PER_TOKEN, a small fixed cost per block, and a fixed cost per role. It is
// deliberately crude and deliberately stable -- the same message must measure the
// same on every pass, or a compaction would chase a moving number.
const (
	charsPerToken = 4
	blockOverhead = 4
	roleOverhead  = 4
)

// derivedMessage is the message a surface event stands for, priced the way the
// request will send it. Pricing raw event JSON instead counts the replay envelope
// an assistant row carries beside the message, which never travels: on a real
// session that inflated a shadow price 2.4x over the prompt it replaced.
func derivedMessage(event session.Event) (llm.Message, bool) {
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
		return llm.Message{
			Role:    "assistant",
			Content: assistantText(stored.Message.Content),
			Blocks:  transcriptBlocks(stored.Message.Content),
		}, true
	case session.EventToolResult:
		var stored struct {
			Message transcriptMessage `json:"message"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			return llm.Message{}, false
		}
		callID := stored.Message.ToolCallID
		if callID == "" {
			callID = stored.Message.Source.CallID
		}
		return llm.Message{
			Role: "tool", Content: assistantText(stored.Message.Content), ToolCallID: callID,
		}, true
	}
	return llm.Message{}, false
}

// eventTokens prices one surface event as its derived message.
func eventTokens(event session.Event) int64 {
	message, ok := derivedMessage(event)
	if !ok {
		return 0
	}
	return estimateMessageTokens(message)
}

// estimateMessageTokens prices one message the way it will be sent.
func estimateMessageTokens(message llm.Message) int64 {
	total := int64(roleOverhead)
	if message.Content != "" {
		total += blockOverhead + estimateChars(message.Content)
	}
	for _, block := range message.Blocks {
		total += blockOverhead + estimateChars(block.Text)
		if block.Name != "" {
			total += estimateChars(block.Name)
		}
		if block.Arguments != "" {
			total += estimateChars(block.Arguments)
		}
	}
	for _, image := range message.Images {
		// An image travels as a reference plus its bytes; the reference is what the
		// estimator can see, and the bytes are billed by the provider's own rule.
		total += blockOverhead + estimateChars(image.MediaType) + estimateChars(image.Name)
	}
	if len(message.ToolCallID) > 0 {
		total += estimateChars(message.ToolCallID)
	}
	return total
}

func estimateChars(text string) int64 {
	if text == "" {
		return 0
	}
	return int64((len(text) + charsPerToken - 1) / charsPerToken)
}

// logRequestFrame records the three parts of the request this step is about to send.
//
// systemPromptFor is deliberately the computed prompt, not the recorded one: a session
// written before system rows existed still sends a real system prompt, and reporting 0
// for it would hide that cost inside the conversation's part.
func (r *Runner) logRequestFrame(sess *session.Session, route modelconfig.Route) error {
	surface, system, tools := r.requestFrameBreakdown(sess)
	// A dsh-go-only row: an ignorable marker keeps the pricing data for this
	// implementation while a DSH reader skips what it does not know.
	_, err := sess.AppendIgnorable(session.EventRequestFrame, map[string]any{
		"provider": route.Provider,
		"model":    route.Model,
		"surface":  surface,
		"system":   system,
		"tools":    tools,
	})
	return err
}

// RequestFrameBreakdown reports the three parts of the frame this session would send
// now: the conversation, the system prompt (computed when no row records it), and the
// tool schema.
//
// It exists for a reader holding a log that has no request/frame row -- a session
// written before frames were recorded. It is read-only and prices one frame, so a
// caller must cache the answer rather than ask per view; nothing here writes to the
// log, because a frame that was never sent must not be recorded as if it had been.
func (r *Runner) RequestFrameBreakdown(sess *session.Session) (surface, system, tools int64) {
	surface, system, tools = r.requestFrameBreakdown(sess)
	return surface, system, tools
}

// compactUnderPressure prunes and, if pressure remains, attempts one summary.
// A failed or insufficient compaction ends the turn with its cause.
func (r *Runner) compactUnderPressure(ctx context.Context, opened *session.Session, turn *int64) error {
	budget, route, pressure := r.shouldCompactWithRoute(opened)
	if !pressure {
		return nil
	}
	if pruned, err := r.PruneSession(opened); err != nil {
		return fmt.Errorf("%w: prune tool results: %v", ErrCompactionSummary, err)
	} else if pruned.Pruned > 0 {
		r.logf("session %s: pruned %d tool results (-%d chars)", opened.ID(), pruned.Pruned, pruned.CharsRemoved)
	}
	if _, stillPressed := r.shouldCompact(opened); !stillPressed {
		return nil
	}
	compacted, err := r.compactSurfaceWithRoute(ctx, opened, budget, turn, "", route)
	if err != nil {
		return err
	}
	if !compacted {
		return fmt.Errorf("%w: no balanced history range can be compacted", ErrCompactionSummary)
	}
	if remaining, _, _ := r.pressureTokens(opened); remaining >= budget.ThresholdTokens {
		return fmt.Errorf("%w: still above threshold after compaction (%d estimated tokens, threshold %d)",
			ErrCompactionSummary, remaining, budget.ThresholdTokens)
	}
	return nil
}

// checkpointOnlyRefusal refuses a range that cannot close the excess because it
// holds only the checkpoint a previous compaction landed.
func checkpointOnlyRefusal(nodes []compactionNode, budget *session.CompactionBudget, pressure int64) error {
	price, onlyCheckpoint := checkpointOnlyPrice(nodes)
	if !onlyCheckpoint {
		return nil
	}
	excess := pressure - budget.ThresholdTokens
	if excess <= 0 || price > excess {
		return nil
	}
	return fmt.Errorf(
		"compaction still above threshold: the selected range is only a prior checkpoint (%d tokens cannot close %d above threshold %d)",
		price, excess, budget.ThresholdTokens)
}

// checkpointOnlyPrice reports the price of a span that is nothing but a previous
// compaction checkpoint, DSH's checkpointOnlyRangePrice.
func checkpointOnlyPrice(nodes []compactionNode) (int64, bool) {
	price := int64(0)
	found := false
	for _, event := range nodes {
		switch event.Type {
		case session.EventUserMessage:
			if !event.checkpoint {
				return 0, false
			}
			price += event.price
			found = true
		case session.EventAssistantMessage, session.EventToolResult, session.EventToolCall:
			// An answer or a tool result means the span holds real work.
			return 0, false
		}
	}
	return price, found
}

// contextSafetyTokens is the slack DSH keeps between the prompt and the window
// when it sizes a request's output cap (pi-ai simple-options.ts:
// CONTEXT_SAFETY_TOKENS).
const contextSafetyTokens = 4096

// clampOutputToContext caps one request's output budget at what the window has
// left after the prompt, DSH's clampMaxTokensToContext. A request that asks for
// the model's whole output allowance while the prompt already fills the window is
// refused before it starts; this asks only for what fits.
//
// Zero means "ask for no cap". A window of zero is a route that declared none,
// and clamping that to one token is worse than asking for nothing: one token is
// a request every provider rejects or truncates, while an absent `max_tokens`
// lets the provider apply its own ceiling. The Anthropic Messages protocol
// requires the field, so its encoder supplies `anthropicDefaultMaxTokens` for a
// zero cap rather than relying on this function to invent one.
func clampOutputToContext(maxTokens, promptTokens, contextWindow int64) int64 {
	if contextWindow <= 0 {
		if maxTokens < 0 {
			return 0
		}
		return maxTokens
	}
	available := contextWindow - promptTokens - contextSafetyTokens
	if available < 1 {
		available = 1
	}
	if maxTokens <= 0 || available < maxTokens {
		return available
	}
	return maxTokens
}
