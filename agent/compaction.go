package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"time"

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

// ErrCompactionSummary marks a compaction that produced no summary.
//
// The attempt is recorded in the session log and the history is untouched, so a
// caller can tell this apart from a compaction that failed before it could pick
// a range (no window, an empty result) and report DSH's own wording for it
// (packages/compaction/command-compact: "Compaction could not produce a useful
// summary. The attempt is recorded in the session log.").
var ErrCompactionSummary = errors.New("compaction could not produce a useful summary")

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
	// compactionMinMessages is the shortest span worth compacting. Replacing two
	// messages with a summary costs more than it saves.
	compactionMinMessages = 6
	// compactionRetries is how many extra compaction passes one trigger may spend,
	// DSH's `compactionRetries` default. One pass can leave the session above the
	// threshold when the summarizable span was smaller than the excess.
	compactionRetries = 1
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
	// Summarize writes the replacement text. A failure aborts this compaction and
	// leaves the history untouched, the way DSH's summarize hook does: a fold
	// without its summary would replace the model's actual history with a line
	// that says a fold happened.
	Summarize func(ctx context.Context, opened *session.Session, span session.SeqRange) (string, error)
	// SummarizeCall is Summarize plus the call facts the durable summary records
	// (maxTokens, usage, rawOutput, llmStreamCall). Installed by SetSummarizer.
	SummarizeCall func(ctx context.Context, opened *session.Session, span session.SeqRange) (SummaryCall, error)
}

// compactionBudget resolves the pressure numbers one run compares against, for
// the model the *session* is routed to.
//
// The window belongs to the model, not to the deployment. `ContextWindowTokens`
// is resolved once at boot from the catalog default, so a session that selected a
// different model was measured against the wrong capacity: with a real window
// smaller than the default, a "successful" compaction still exceeded it and the
// next prompt was refused for length. The session's own selection wins here, and
// the boot default is only the fallback for a session that never picked one.
func (r *Runner) compactionBudget(opened *session.Session) *session.CompactionBudget {
	cfg := r.cfg.Compaction
	if cfg == nil {
		return nil
	}
	window, source := r.contextWindowFor(opened)
	if window <= 0 {
		return nil
	}
	threshold := cfg.ThresholdRatio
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
	reserved := r.maxTokensFor(opened)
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
	return &session.CompactionBudget{
		ContextWindowTokens:      window,
		ReservedCompletionTokens: reserved,
		HeadroomTokens:           headroom,
		ThresholdRatio:           threshold,
		ThresholdTokens:          thresholdTokens,
		RetainTokens:             int64(float64(messageBudget) * retain),
		WindowSource:             source,
	}
}

// maxTokensFor resolves the output budget the session's routed model declares,
// the reservation DSH subtracts before measuring pressure.
//
// Only a *declared* cap reserves room. DSH's reservation reads
// `header.config.maxTokens ?? info.defaultMaxTokens ?? 0`, and that
// `defaultMaxTokens` is populated from a profile's own `maxTokens` entry — never
// from a route-level default invented to size a model that declared nothing
// (packages/llm/llm-pi-ai/src/adapter.ts: "Only a cap the deployment configured
// is a request default; the catalog's maxTokens sizes the model and stops
// there"). Reserving an inherited 128,000 would shrink every undeclared route's
// message budget by an eighth for no reason the provider ever stated.
func (r *Runner) maxTokensFor(opened *session.Session) int64 {
	catalog := r.Catalog()
	if opened == nil || catalog == nil {
		return 0
	}
	selection := lastSelection(opened)
	if selection.Provider == "" || selection.Model == "" {
		selection = catalog.Default
	}
	route, err := catalog.Resolve(selection)
	if err != nil || route.MaxTokensInherited {
		return 0
	}
	return int64(route.MaxTokens)
}

// contextWindowFor resolves the capacity of the model this session is routed to.
//
// The number comes from the resolved route, which already applied DSH's
// per-model order (the model's declaration, then its route's default, then the
// catalog's). This function therefore never borrows another model's window: a
// session whose route declares nothing is sized by that route, not by whichever
// model the catalog makes default.
//
// The second return names where the number came from, because a budget recorded
// against an assumed window is a different claim from one recorded against a
// declared capacity, and a compaction that later fails is asked which it used.
func (r *Runner) contextWindowFor(opened *session.Session) (int64, string) {
	if catalog := r.Catalog(); opened != nil && catalog != nil {
		selection := lastSelection(opened)
		fromSession := selection.Provider != "" && selection.Model != ""
		if !fromSession {
			selection = catalog.Default
		}
		if route, err := catalog.Resolve(selection); err == nil && route.ContextWindow > 0 {
			routeName := route.Selection.Provider + "/" + route.Selection.Model
			if route.ContextWindowInherited {
				// The route default, not this model's own number: naming it keeps a
				// later "why did it compact at 1M" answer honest.
				if fromSession {
					return int64(route.ContextWindow), "route default, session model " + routeName
				}
				return int64(route.ContextWindow), "route default, catalog default"
			}
			if fromSession {
				return int64(route.ContextWindow), "session model " + routeName
			}
			return int64(route.ContextWindow), "catalog default"
		}
	}
	// A catalog that resolved nothing is the legacy single-route deployment. Its
	// configured window is the only capacity there is, and it is that route's
	// own number rather than an assumption about another model.
	if cfg := r.cfg.Compaction; cfg != nil && cfg.ContextWindowTokens > 0 {
		return cfg.ContextWindowTokens, "configured"
	}
	return 0, ""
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
	budget := r.compactionBudget(opened)
	if budget == nil {
		return nil, false
	}
	pressure, _, _ := r.pressureTokens(opened)
	return budget, pressure >= budget.ThresholdTokens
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
	events := opened.Events()
	estimated := r.requestFrameTokens(opened)
	billed, anchorSeq, ok := billedUsage(events)
	if !ok {
		return estimated, "estimated", 0
	}
	anchorEstimate, ok := frameEstimateBefore(events, anchorSeq)
	if ok {
		// The frame was written before the request; the billed usage it anchors
		// includes the answer that request produced, so the surface at the anchor
		// includes that assistant row too.
		if anchor, exists := eventAtSeq(events, anchorSeq); exists {
			anchorEstimate += eventTokens(anchor)
		}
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
	events := opened.Events()
	candidates := compactableRange(opened, budget)
	if candidates == nil {
		// Nothing worth replacing — but "nothing to replace" and "still too big" can
		// both be true, and that combination is exactly a compaction that reports
		// success while the next prompt is refused. The check runs either way.
		return false, r.compactionResultCheck(opened, budget)
	}
	// A range that is nothing but a previous checkpoint cannot close an excess: the
	// summary would summarize a summary, paying a model call to keep the same
	// tokens. DSH refuses this case instead of looping (compaction-basic/src/
	// index.ts: "selected range is only a prior checkpoint").
	if budget != nil {
		pressure, _, _ := r.pressureTokens(opened)
		if err := checkpointOnlyRefusal(events, *candidates, budget, pressure); err != nil {
			return false, err
		}
	}
	// The fold's identity exists before the model is asked, so a failed attempt
	// and a successful one describe the same span, route and command.
	id := "compaction-" + session.NewID()
	summary, call, err := r.summarizeForCompaction(ctx, opened, *candidates)
	if err != nil {
		// A summarizer failure is not a compaction. DSH records the attempt and
		// closes it with an error, leaving every message in place
		// (compaction-basic/src/region.ts: summarize throws, region appends
		// `compaction/end` with `error`). Fabricating a notice instead replaced
		// hundreds of messages with one line, and the log called it a success.
		r.logf("session %s: summarize span: %v", opened.ID(), err)
		if recordErr := opened.FailCompaction(session.CompactionFailureInput{
			CompactionID:    id,
			Turn:            turn,
			Budget:          budget,
			SourceCommandID: sourceCommandID,
			Error:           err.Error(),
		}); recordErr != nil {
			r.logf("session %s: record failed compaction: %v", opened.ID(), recordErr)
		}
		return false, fmt.Errorf("%w: %v", ErrCompactionSummary, err)
	}
	if budget != nil && budget.RetainTokens > 0 {
		r.logf("session %s: compacted span %d..%d, window %d tokens (%s), retained %d",
			opened.ID(), candidates.Start, candidates.End, budget.ContextWindowTokens, budget.WindowSource, budget.RetainTokens)
	}
	tokenCount := int64(0)
	for _, event := range events {
		if event.Seq < candidates.Start || event.Seq > candidates.End {
			continue
		}
		// The replacement is priced as the surface it removes, the way DSH's
		// shadow price is: derived messages, not the event envelopes.
		tokenCount += eventTokens(event)
	}
	// The route that wrote the summary is the one that last answered, the same
	// choice the summarizer made; recording the deployment default here made the
	// event name a model that never saw the span.
	provider, model := r.Provider(), r.Model()
	if answered, _, _, routeErr := r.answeredRoute(opened); routeErr == nil {
		provider, model = answered.Provider, answered.Model
	}
	// An automatic compaction records the reading that admitted it; a manual one
	// (turn is nil) has no threshold behind it and nothing to explain.
	var pressure *session.CompactionPressure
	if turn != nil {
		tokens, source, anchorSeq := r.pressureTokens(opened)
		pressure = &session.CompactionPressure{Tokens: tokens, Source: source, AnchorSeq: anchorSeq}
	}
	if err := opened.Compact(session.CompactionInput{
		CompactionID:       id,
		Turn:               turn,
		Budget:             budget,
		Pressure:           pressure,
		Summary:            summary,
		Range:              *candidates,
		ShadowedTokenCount: tokenCount,
		ShadowedSeqs:       compactableSeqs(events, *candidates),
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
		return false, err
	}
	// Measure the result with the same estimator the next request is measured with.
	//
	// A compaction that writes a summary and frees nothing usable is the failure
	// this check exists for: `/compact` reported success while the next prompt was
	// still refused for length. The two numbers go in the error so the claim can be
	// checked instead of believed.
	return true, r.compactionResultCheck(opened, budget)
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
	if remaining := surface + system + tools; remaining > budget.ContextWindowTokens {
		return fmt.Errorf(
			"compaction/ineffective: needs %d tokens (surface %d + system %d + tools %d), window %d (%s)",
			remaining, surface, system, tools, budget.ContextWindowTokens, budget.WindowSource)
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
	safety := int64(math.Floor(float64(contextWindow) * 0.08))
	if safety < 1 {
		safety = 1
	}
	computed := totalTokens - contextWindow + safety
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

// summarizerRetain is summarizerRetainTokens for one session: the current
// pressure, the conversation it would send, and the first node a compaction may
// replace.
//
// The fit is a *lower* bound on the tail in DSH, because its summarizer replays
// the selected range and that range has to fit the window. dsh-go's summarizer
// budgets its replay from the same window (summaryReplayChars), so the bound is
// met there too -- by cutting the middle of a range that is still too large, which
// the summary event records. What the tail still decides is how much recent
// history survives: keeping more than the pressure share would retain more than the
// window itself on a session far over it, and the result check would then report
// `compaction/ineffective` -- a forced compaction that freed nothing usable. So
// the forced paths take the smaller of the two budgets DSH defines: the
// summarizer fit, and the pressure share.
func (r *Runner) summarizerRetain(opened *session.Session, budget *session.CompactionBudget) int64 {
	pressure, _, _ := r.pressureTokens(opened)
	first := int64(0)
	for _, event := range opened.Surface() {
		if !session.SurfaceType(event.Type) || event.Type == session.EventSystemMessage {
			continue
		}
		first = eventTokens(event)
		break
	}
	fit := summarizerRetainTokens(pressure, budget.ContextWindowTokens, r.surfaceTokens(opened), first)
	if fit > budget.RetainTokens {
		return budget.RetainTokens
	}
	return fit
}

// surfaceTokens is the size of the conversation part of the next request.
func (r *Runner) surfaceTokens(opened *session.Session) int64 {
	// Measure the conversation that would be sent, not the rows that recorded it.
	//
	// An assistant/message row carries the whole replayed stream beside the message,
	// and the replay copy is never sent: in a nine-turn session it was 2.28 MB of
	// the 3.17 MB a turn was measured as, so every turn looked 3.6x larger than the
	// request and crossed the threshold again the moment it started. The history
	// builder already knows what travels, so the estimate reads from it.
	messages := r.history(opened)
	measured := int64(0)
	for i, message := range messages {
		// The first message is the system prompt; requestFrameBreakdown measures it
		// on its own and adding it here would count it twice.
		if i == 0 && message.Role == "system" {
			continue
		}
		measured += estimateMessageTokens(message)
	}
	return measured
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
	surface = r.surfaceTokens(opened)
	if prompt := r.systemPromptFor(opened); prompt != "" {
		system = estimateTokens(prompt)
	}
	if r.tools != nil {
		if encoded, err := json.Marshal(r.tools.toolsFor(presetIDOf(opened))); err == nil {
			tools = estimateTokens(string(encoded))
		}
	}
	return surface, system, tools
}

// CompactNow answers the manual `/compact` command.
//
// It refuses while a turn is running: compacting the span a live turn is reading
// would replace the very events the model has already been shown this step.
func (r *Runner) CompactNow(sessionID string) (bool, error) {
	return r.CompactCommand(sessionID, "")
}

// CompactCommand is CompactNow for a manual command, recording the command that
// asked for it (DSH's `sourceCommandId` on compaction/start and /summary).
func (r *Runner) CompactCommand(sessionID, sourceCommandID string) (bool, error) {
	if r.cfg.Store == nil {
		// Without a store there is no way to reach a session this call was not
		// handed; saying so beats crashing on a nil handle.
		return false, fmt.Errorf("compaction needs a session store")
	}
	opened, err := r.cfg.Store.Open(sessionID)
	if err != nil {
		return false, err
	}
	if r.Busy(sessionID) {
		return false, fmt.Errorf("compaction is unavailable while a turn is running; wait for it to finish")
	}
	// The manual path prunes too, for the same reason the automatic one does: a
	// user who asked for a smaller session gets the cheap win first.
	if _, err := r.PruneSession(opened); err != nil {
		return false, err
	}
	// The manual path resolves the same budget the automatic one does. Passing nil
	// here is what let `/compact` report success without freeing anything usable:
	// with no budget there is no window to measure the result against, and no
	// retained-token cap to choose the tail by.
	budget := r.compactionBudget(opened)
	if budget == nil {
		return false, fmt.Errorf("compaction needs a known context window; this session's model declares none")
	}
	// A manual compaction is a forced one: its tail is the smaller of the
	// summarizer fit and the pressure share, the two budgets DSH defines for these
	// paths (compaction-basic/src/index.ts: retainFromProjectedWindow).
	budget.RetainTokens = r.summarizerRetain(opened, budget)
	return r.compactSurface(context.Background(), opened, budget, nil, sourceCommandID)
}

// compactableRange picks the span a compaction replaces.
//
// It ends before the retained tail and never touches a system message, an open
// turn, or a span an earlier compaction already replaced.
func compactableRange(opened *session.Session, budget *session.CompactionBudget) *session.SeqRange {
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
	surface := opened.Surface()
	nodes := make([]session.Event, 0, len(surface))
	for _, event := range surface {
		if !session.SurfaceType(event.Type) {
			continue
		}
		// The system head is not history to condense; DSH never folds node 0.
		if event.Type == session.EventSystemMessage {
			continue
		}
		nodes = append(nodes, event)
	}
	if len(nodes) < compactionMinMessages*2 {
		return nil
	}
	// Keep the tail: the newest messages are what the model is working on.
	//
	// The tail is measured in tokens, not in messages. A count is a proxy that
	// breaks exactly where it matters: a session whose messages are large keeps a
	// fifth of them and still holds more than the window, so a "successful"
	// compaction leaves nothing usable. The window is a token budget, so what is
	// retained has to be one too.
	candidates := make([]int64, len(nodes))
	for i, event := range nodes {
		candidates[i] = event.Seq
	}
	retainTokens := int64(0)
	if budget != nil {
		retainTokens = budget.RetainTokens
	}
	keepFrom := retainedFrom(candidates, opened.Events(), retainTokens, budget != nil)
	if keepFrom > compactionMinMessages {
		// Never split a tool-call from its result: DSH walks the cut back until the
		// pairing balances (compaction-basic/src/region.ts:194-205). A cut in the
		// middle of a pair hands the model an orphaned call or result, and the
		// provider refuses the next request for it.
		cuts := balancedCuts(opened.Events(), nodes)
		for keepFrom > compactionMinMessages && !cuts[keepFrom] {
			keepFrom--
		}
	}
	if keepFrom <= compactionMinMessages {
		return nil
	}
	selected := nodes[:keepFrom]
	return &session.SeqRange{Start: selected[0].Seq, End: selected[len(selected)-1].Seq}
}

func compactableSeqs(events []session.Event, span session.SeqRange) []int64 {
	compacted := session.FoldCompaction(events).CompactedSeqs
	surface := make([]int64, 0, span.End-span.Start+1)
	for _, event := range events {
		if event.Seq < span.Start || event.Seq > span.End {
			continue
		}
		if compacted[event.Seq] {
			continue
		}
		if !session.SurfaceType(event.Type) {
			continue
		}
		surface = append(surface, event.Seq)
	}
	return surface
}

// retainedFrom returns how many candidates the replacement keeps, counting back
// from the newest until the retained part no longer fits retainTokens.
//
// At least compactionMinMessages nodes are always kept, even when one of them alone
// exceeds the budget. Compacting everything would leave the model with no recent
// context and the next run would have nothing left to replace; an oversized single
// message is a problem for that message (see oversizedSummary), not for the tail.
func retainedFrom(candidates []int64, events []session.Event, retainTokens int64, known bool) int {
	if !known {
		// No budget means a window this code cannot size. The old fraction keeps
		// compaction working for a catalog that declares no capacity at all.
		retain := len(events) / 5
		if retain > len(candidates) {
			retain = len(candidates)
		}
		return len(candidates) - retain
	}
	bySeq := make(map[int64]session.Event, len(events))
	for _, event := range events {
		bySeq[event.Seq] = event
	}
	used := int64(0)
	keep := 0
	for i := len(candidates) - 1; i >= 0; i-- {
		cost := eventTokens(bySeq[candidates[i]])
		if keep >= compactionMinMessages && used+cost > retainTokens {
			break
		}
		used += cost
		keep++
	}
	if keep > len(candidates) {
		keep = len(candidates)
	}
	return len(candidates) - keep
}

// compactionRetainCount is how many surface nodes the replacement keeps.
func compactionRetainCount(events []session.Event) int {
	if len(events) < 4 {
		return len(events)
	}
	return len(events) / 5
}

// seqsOf lists the surface seqs in one span, skipping compacted ones.
func seqsOf(events []session.Event, start, end int64, compacted map[int64]bool) []int64 {
	var seqs []int64
	for _, event := range events {
		if event.Seq < start || event.Seq > end || compacted[event.Seq] {
			continue
		}
		seqs = append(seqs, event.Seq)
	}
	return seqs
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

// compactUnderPressure prunes first, re-measures, and compacts when the session
// is still over the threshold.
//
// The order is DSH's: the model-free prune usually closes a small excess on its
// own, and summarizing to reclaim text that could simply be trimmed would spend a
// model call to lose more than it saved.
func (r *Runner) compactUnderPressure(ctx context.Context, opened *session.Session, turn *int64) {
	// A summarizer that just failed is not asked again on the next step. The check
	// comes before the pressure measurement so a suppressed session costs nothing:
	// no prune, no summary call, and above all no pair of events per step.
	if r.compactionDeferred(opened) {
		return
	}
	budget, pressure := r.shouldCompact(opened)
	if !pressure {
		return
	}
	if pruned, err := r.PruneSession(opened); err != nil {
		r.logf("session %s: prune: %v", opened.ID(), err)
	} else if pruned.Pruned > 0 {
		r.logf("session %s: pruned %d tool results (-%d chars)", opened.ID(), pruned.Pruned, pruned.CharsRemoved)
	}
	if _, stillPressed := r.shouldCompact(opened); !stillPressed {
		return
	}
	// One extra pass is allowed: a single summarizable span can be smaller than the
	// excess, and refusing to continue would leave the session over its window.
	for attempt := 0; attempt <= compactionRetries; attempt++ {
		compacted, err := r.compactSurface(ctx, opened, budget, turn, "")
		if err != nil {
			// Remembered, not just logged: the next step must not repeat a call the
			// same route already refused.
			r.noteCompactionFailure(opened, err)
			r.logf("session %s: compaction: %v", opened.ID(), err)
			return
		}
		if !compacted {
			// Nothing worth summarizing and no failure either: the route never
			// answered, so the suppression state is left as it was.
			return
		}
		// The route works again, so the next step may try without waiting.
		r.noteCompactionSuccess(opened)
		r.logf("session %s: compacted under pressure (pass %d)", opened.ID(), attempt+1)
		if _, stillPressed := r.shouldCompact(opened); !stillPressed {
			return
		}
	}
	r.logf("session %s: still above threshold after %d compaction passes", opened.ID(), compactionRetries+1)
}

// checkpointOnlyRefusal refuses a range that cannot close the excess because it
// holds only the checkpoint a previous compaction landed.
func checkpointOnlyRefusal(events []session.Event, span session.SeqRange, budget *session.CompactionBudget, pressure int64) error {
	price, onlyCheckpoint := checkpointOnlyPrice(events, span)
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
func checkpointOnlyPrice(events []session.Event, span session.SeqRange) (int64, bool) {
	price := int64(0)
	found := false
	for _, event := range events {
		if event.Seq < span.Start || event.Seq > span.End {
			continue
		}
		switch event.Type {
		case session.EventUserMessage:
			var stored struct {
				Source struct {
					Kind string `json:"kind"`
				} `json:"source"`
			}
			if json.Unmarshal(event.Data, &stored) != nil {
				return 0, false
			}
			if stored.Source.Kind != "compact-checkpoint" {
				return 0, false
			}
			price += eventTokens(event)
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

// A summarizer that fails once usually fails again.
//
// The pressure check runs per step, so an unreachable summarizer is retried every
// step: one session recorded 366 attempts, 363 of them the same provider error, and
// two log events per attempt. The retry bought nothing — the route was the same, the
// error was the same — and it buried the log the reader needs.
//
// So a failure is remembered for a while, and the next attempts are skipped until the
// window passes. The windows double per consecutive failure and stop growing, which
// keeps a short outage cheap to recover from and a long one quiet.

const (
	// compactionBackoffFirst is how long one failure suppresses the next attempt. It
	// is deliberately short: a provider hiccup should cost steps, not minutes of
	// uncompacted growth.
	compactionBackoffFirst = 5 * time.Second
	// compactionBackoffMax caps the doubling, so a session over a broken route still
	// tries occasionally instead of never again.
	compactionBackoffMax = 5 * time.Minute
)

// compactionRetry is one session's suppression state.
type compactionRetry struct {
	// until is the instant the next attempt is allowed.
	until time.Time
	// consecutive counts failures since the last successful summary, and decides how
	// far the window doubles.
	consecutive int
	// reason is the last failure, kept so a reader can say what is wrong without
	// scanning the log for the newest compaction/end.
	reason string
}

// compactionDeferred reports whether a failed attempt is still suppresing this session.
//
// It is checked before the pressure measurement so a suppressed session costs nothing
// per step: no prune, no summary call, no event.
func (r *Runner) compactionDeferred(opened *session.Session) bool {
	if r == nil || opened == nil {
		return false
	}
	r.mu.Lock()
	retry := r.compactionBackoff[opened.ID()]
	r.mu.Unlock()
	return retry != nil && time.Now().Before(retry.until)
}

// noteCompactionFailure records one failed attempt and arms the suppression window.
func (r *Runner) noteCompactionFailure(opened *session.Session, err error) {
	if r == nil || opened == nil {
		return
	}
	reason := ""
	if err != nil {
		reason = err.Error()
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	retry := r.compactionBackoff[opened.ID()]
	if retry == nil {
		retry = &compactionRetry{}
		r.compactionBackoff[opened.ID()] = retry
	}
	retry.consecutive++
	retry.reason = reason
	wait := compactionBackoffFirst
	for i := 1; i < retry.consecutive && wait < compactionBackoffMax; i++ {
		wait *= 2
	}
	if wait > compactionBackoffMax {
		wait = compactionBackoffMax
	}
	retry.until = time.Now().Add(wait)
}

// noteCompactionSuccess clears the suppression: the route works again.
func (r *Runner) noteCompactionSuccess(opened *session.Session) {
	if r == nil || opened == nil {
		return
	}
	r.mu.Lock()
	delete(r.compactionBackoff, opened.ID())
	r.mu.Unlock()
}

// CompactionFailure reports the last summarizer failure for one session, and how long
// the next attempt is deferred.
//
// A reader that only sees a pressure of 117% cannot tell a session that is about to be
// compacted from one whose summarizer is broken and will never be. This is the answer
// to that difference.
func (r *Runner) CompactionFailure(sessionID string) (reason string, consecutive int, retryIn time.Duration) {
	if r == nil {
		return "", 0, 0
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	retry := r.compactionBackoff[sessionID]
	if retry == nil {
		return "", 0, 0
	}
	if wait := time.Until(retry.until); wait > 0 {
		retryIn = wait
	}
	return retry.reason, retry.consecutive, retryIn
}
