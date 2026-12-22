package session

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
)

// Compaction replaces an old span of the conversation with a summary.
//
// A long session eventually stops fitting the model's window, and the only way to
// continue is to replace what is oldest with what it said. The replacement is
// written as one surface `replace` event over a seq range, priced by the event
// immediately before it — so a reader can subtract the compacted span's cost
// without keeping per-node prices.

// The four events of one compaction, spelled as DSH spells them.
const (
	EventCompactionStart   = "compaction/start"
	EventCompactionSummary = "compaction/summary"
	EventCompactionPrune   = "compaction/prune"
	EventCompactionEnd     = "compaction/end"
	// EventGoalChange records a goal's creation or transition.
	EventGoalChange = "goal/change"
)

// Compaction sentinels classify an explicit failed attempt. A busy refusal
// means the session already has an open compaction bracket or active work; a
// changed refusal means the surface no longer matches the span the summary was
// prepared for.
var (
	// ErrCompactionActive marks a second compaction started while one bracket is open.
	ErrCompactionActive = errors.New("compaction already in progress")
	// ErrCompactionChanged marks a selected span that moved or was shadowed before commit.
	ErrCompactionChanged = errors.New("compaction range changed on the surface")
)

// CompactionBudget is the pressure an automatic trigger resolved.
// ThresholdSource names which rule produced ThresholdTokens.
const (
	ThresholdSourceRatio    = "ratio"
	ThresholdSourceAbsolute = "absolute"
)

type CompactionBudget struct {
	// ContextWindowTokens is the routed model's capacity.
	ContextWindowTokens int64 `json:"contextWindowTokens"`
	// ReservedCompletionTokens is the output budget one request of this route
	// reserves, DSH's `reservedCompletionTokens`: pressure is measured against the
	// window minus that reservation, because the answer has to fit too.
	ReservedCompletionTokens int64 `json:"reservedCompletionTokens"` // HeadroomTokens is the slack kept below the ratio, DSH's `headroomTokens`.
	HeadroomTokens           int64 `json:"headroomTokens"`
	// ThresholdRatio is the share of the message budget at which pressure starts.
	ThresholdRatio float64 `json:"thresholdRatio"`
	// ThresholdTokens is the pressure at or above which compaction fires.
	ThresholdTokens int64 `json:"thresholdTokens"`
	// RetainTokens is what the replacement keeps from the recent end.
	RetainTokens int64 `json:"retainTokens"`
	// AbsoluteThresholdTokens is the configured absolute token cap, when one
	// was set. The effective trigger is the smaller of this and the ratio
	// budget; recording it lets a reader see both inputs.
	AbsoluteThresholdTokens int64 `json:"absoluteThresholdTokens,omitempty"`
	// ThresholdSource names which input produced ThresholdTokens: "ratio" or
	// "absolute".
	ThresholdSource string `json:"thresholdSource,omitempty"`
	// WindowSource names where ContextWindowTokens came from. A window assumed
	// from the deployment default and one read off the session's own model are
	// different claims, and recording a compaction against the wrong one is what
	// produced a "successful" compaction the next prompt still could not fit.
	WindowSource string `json:"windowSource,omitempty"`
}

// SeqRange names the first and last nodes of an inclusive span in surface order.
type SeqRange struct {
	Start int64 `json:"start"`
	End   int64 `json:"end"`
}

// SurfaceNodes returns the nodes between the endpoints in current surface order.
// A missing endpoint or an inverted span returns nil.
func (span SeqRange) SurfaceNodes(surface []Event) []Event {
	start := -1
	for i, event := range surface {
		if event.Seq == span.Start {
			start = i
		}
		if start >= 0 && event.Seq == span.End {
			return surface[start : i+1]
		}
	}
	return nil
}

// CompactionInput is one compaction request.
type CompactionInput struct {
	// SessionID names the session; the caller passes the open handle instead.
	CompactionID string
	// Turn is the turn the compaction belongs to, or nil between turns.
	Turn *int64
	// Budget is set for an automatic trigger that resolved pressure.
	Budget *CompactionBudget
	// Summary is the replacement text.
	Summary string
	// SourceCommandID names the manual command that asked for this compaction,
	// DSH's `sourceCommandId`. Absent for an automatic trigger.
	SourceCommandID string
	// MaxTokens is the output cap the summarization call sent, when one applied.
	MaxTokens int64
	// Usage is the provider-reported usage of the summarization call, when the
	// backend reported one.
	Usage *CompactionUsage
	// RawOutput is the complete provider output before the safe text projection.
	RawOutput []map[string]any
	// LLMStreamCall says the output came from one call through this backend's
	// model seam, DSH's `llmStreamCall`.
	LLMStreamCall bool
	// InputChars is how much of the span the summarization call replayed, and
	// InputTruncated says the middle of the span was cut to fit the routed window.
	// DSH replays the whole range and records neither; a backend that budgets the
	// replay has to write down which kind of checkpoint this is, because "the
	// summary does not mention the request" is answered here rather than by reading
	// the implementation.
	InputChars     int
	InputTruncated bool
	// Range is the span being replaced.
	Range SeqRange
	// ShadowedSeqs lists every replaced surface node, in surface order.
	ShadowedSeqs []int64
	// ShadowedTokenCount is the heuristic price of the replaced content.
	ShadowedTokenCount int64
	// Provider and Model identify the route that wrote the summary.
	Provider string
	Model    string
	// Pressure is the reading that admitted an automatic compaction: the number,
	// which estimator produced it, and the request it was anchored on. Absent for
	// a manual compaction, which no threshold admitted.
	Pressure *CompactionPressure
}

// CompactionUsage is the summarization call's provider-reported token usage.
type CompactionUsage struct {
	InputTokens      int `json:"inputTokens,omitempty"`
	OutputTokens     int `json:"outputTokens,omitempty"`
	CacheReadTokens  int `json:"cacheReadTokens,omitempty"`
	CacheWriteTokens int `json:"cacheWriteTokens,omitempty"`
	TotalTokens      int `json:"totalTokens,omitempty"`
}

// CompactionPressure is one pressure reading, recorded so the question "why did
// this compaction fire" is answered by the log instead of by re-running two
// estimators over a surface that has since changed.
type CompactionPressure struct {
	Tokens int64 `json:"tokens"`
	// Source is "usage" when the provider's billed request anchored the reading,
	// and "estimated" when only the heuristic priced it.
	Source string `json:"source"`
	// AnchorSeq is the assistant/message whose usage anchored the reading, or 0
	// when no request had answered yet.
	AnchorSeq int64 `json:"anchorSeq,omitempty"`
}

// BeginCompaction appends the opening marker of one compaction bracket.
//
// DSH writes `compaction/start` before summarization so the durable marker is the
// compaction lock while a model call is in flight (compaction-basic/src/region.ts).
// The caller must close the bracket exactly once with CommitCompaction or
// FailCompaction. Summary, range and pricing are not known yet and are ignored
// here; only the fold identity and its lifecycle fields are recorded.
func (s *Session) BeginCompaction(input CompactionInput) error {
	if input.CompactionID == "" {
		return fmt.Errorf("compaction id is required")
	}
	if FoldCompaction(s.Events(EventCompactionStart, EventCompactionEnd)).Started {
		return fmt.Errorf("%w: the session compaction lock is already active", ErrCompactionActive)
	}
	start := map[string]any{
		"compactionId": input.CompactionID,
		"turn":         input.Turn,
	}
	if input.Budget != nil {
		start["budget"] = input.Budget
	}
	// The manual command is recorded on every event of the fold, not only on the
	// summary: DSH writes `sourceCommandId` on start, summary, end and the
	// checkpoint source (compaction/src/types.ts, compaction/src/checkpoint.ts).
	if input.SourceCommandID != "" {
		start["sourceCommandId"] = input.SourceCommandID
	}
	_, err := s.Append(EventCompactionStart, start)
	return err
}

// CommitCompaction replaces one range with a summary and closes the bracket.
//
// The order is contractual: start (from BeginCompaction), summary, the
// replacement, end. A reader that sees the replacement prices it from the
// summary immediately before, so writing them out of order makes the arithmetic
// wrong even though every event is present. The selected span is re-checked
// against the surface here: a compaction whose range moved during summarization
// is refused instead of replacing the wrong nodes.
func (s *Session) CommitCompaction(input CompactionInput) error {
	if input.CompactionID == "" {
		return fmt.Errorf("compaction id is required")
	}
	if strings.TrimSpace(input.Summary) == "" {
		return fmt.Errorf("compaction summary is empty")
	}
	seqs, err := s.compactionRangeSeqs(input)
	if err != nil {
		return err
	}
	summary := map[string]any{
		"compactionId":       input.CompactionID,
		"summary":            []any{map[string]any{"type": "text", "text": input.Summary}},
		"shadowedRange":      input.Range,
		"shadowedSeqs":       seqs,
		"shadowedTokenCount": input.ShadowedTokenCount,
		"provider":           input.Provider,
		"model":              input.Model,
	}
	if input.Pressure != nil {
		summary["pressure"] = input.Pressure
	}
	if input.SourceCommandID != "" {
		summary["sourceCommandId"] = input.SourceCommandID
	}
	if input.MaxTokens > 0 {
		summary["maxTokens"] = input.MaxTokens
	}
	if input.Usage != nil {
		summary["usage"] = input.Usage
	}
	if len(input.RawOutput) > 0 {
		summary["rawOutput"] = input.RawOutput
	}
	if input.LLMStreamCall {
		summary["llmStreamCall"] = true
	}
	if input.InputChars > 0 {
		summary["inputChars"] = input.InputChars
	}
	if input.InputTruncated {
		summary["inputTruncated"] = true
	}
	if _, err := s.Append(EventCompactionSummary, summary); err != nil {
		return err
	}
	// The replacement is a surface event with an explicit replace op, so a reader
	// rebuilds the conversation from the summary instead of from the originals.
	replacement := map[string]any{
		"content": []any{map[string]any{"type": "text", "text": input.Summary}},
		// The kind is the marker a compacted reset looks for: it distinguishes the
		// summary that replaced old history from a question the person asked. A
		// reader that guessed from the text instead would keep summarizing summaries.
		"source": compactCheckpointSource(input.CompactionID, input.SourceCommandID),
		"role":   "user",
		"id":     NewID(),
	}
	raw, err := EncodeData(replacement)
	if err != nil {
		return err
	}
	if _, err := s.append(Event{
		Type:      EventUserMessage,
		Data:      raw,
		SurfaceOp: &SurfaceOp{Replace: true, StartSeq: input.Range.Start, EndSeq: input.Range.End},
	}); err != nil {
		return err
	}
	end := map[string]any{
		"compactionId": input.CompactionID,
		"turn":         input.Turn,
	}
	if input.SourceCommandID != "" {
		end["sourceCommandId"] = input.SourceCommandID
	}
	if _, err := s.Append(EventCompactionEnd, end); err != nil {
		return err
	}
	return nil
}

// Compact is the all-in-one form for a synchronous caller: it validates the
// range and summary up front, opens the bracket, then commits it atomically.
func (s *Session) Compact(input CompactionInput) error {
	if input.CompactionID == "" {
		return fmt.Errorf("compaction id is required")
	}
	if strings.TrimSpace(input.Summary) == "" {
		return fmt.Errorf("compaction summary is empty")
	}
	if _, err := s.compactionRangeSeqs(input); err != nil {
		return err
	}
	if err := s.BeginCompaction(input); err != nil {
		return err
	}
	return s.CommitCompaction(input)
}

// compactionRangeSeqs resolves the current surface nodes for input.Range and
// refuses a span that is absent, shadowed, or different from what the caller
// selected. The caller may leave ShadowedSeqs empty when it has no prior
// snapshot (the all-in-one Compact path), otherwise it must match.
func (s *Session) compactionRangeSeqs(input CompactionInput) ([]int64, error) {
	seqs, err := s.ModelContextSeqs(context.Background(), input.Range)
	if err != nil {
		return nil, err
	}
	if len(seqs) == 0 {
		return nil, fmt.Errorf("%w: compaction range is missing from the surface or already shadowed", ErrCompactionChanged)
	}
	if len(input.ShadowedSeqs) > 0 && !slices.Equal(input.ShadowedSeqs, seqs) {
		return nil, fmt.Errorf("%w: compaction range changed on the surface before its summary could be recorded", ErrCompactionChanged)
	}
	return seqs, nil
}

// compactCheckpointSource is the replacement's source: a marker a reader can
// recognize as a fold rather than a question, and the identities that reach the
// summary it stands for.
//
// It is a function so the success path and a reader that only inspects a source
// agree on the shape; `sourceCommandId` is what tells a manual `/compact` that
// this checkpoint is already spoken for by the command row (DSH's
// `compactCheckpointSource`, compaction/src/checkpoint.ts).
func compactCheckpointSource(compactionID, sourceCommandID string) map[string]any {
	source := map[string]any{"kind": "compact-checkpoint", "compactionId": compactionID}
	if sourceCommandID != "" {
		source["sourceCommandId"] = sourceCommandID
	}
	return source
}

// CompactionFailureInput is an attempt that produced no summary.
//
// It is the manual command's error, a pressure trigger the summarizer could not
// answer, or an overflow recovery that ran out of options. The fields are the
// ones that make the attempt answerable later: which fold, which turn, which
// command, and which route failed with what.
type CompactionFailureInput struct {
	// CompactionID names the attempt, allocated before the summarizer was called
	// so a failure and a success describe the same fold.
	CompactionID string
	// Turn is the turn the attempt belongs to, or nil between turns.
	Turn *int64
	// Budget is the pressure an automatic trigger had resolved.
	Budget *CompactionBudget
	// SourceCommandID names the manual command that asked for it, when one did.
	SourceCommandID string
	// Error is why no summary was written, in the summarizer's own words.
	Error string
	// RawResponse is what the provider sent, when the caller captured it.
	//
	// A code alone cannot tell an empty provider stream from a build that dropped
	// content, and the two have different owners. Recording it here keeps the answer
	// in the same event a reader already opens for the failure.
	RawResponse string
}

// FailCompaction closes an attempt that produced no summary, and nothing else.
//
// The bracket was opened by BeginCompaction before summarization. A failure makes
// exactly one `compaction/end` carrying the reason (compaction-basic/src/region.ts).
// No summary, no checkpoint, no surface op: the range the attempt would have
// replaced stays exactly as it was, and the next request still sees the history
// the model has been reading.
func (s *Session) FailCompaction(input CompactionFailureInput) error {
	if input.CompactionID == "" {
		return fmt.Errorf("compaction id is required")
	}
	if strings.TrimSpace(input.Error) == "" {
		return fmt.Errorf("compaction failure needs an error")
	}
	end := map[string]any{
		"compactionId": input.CompactionID,
		"turn":         input.Turn,
		"error":        input.Error,
	}
	if input.RawResponse != "" {
		end["rawResponse"] = input.RawResponse
	}
	if input.SourceCommandID != "" {
		end["sourceCommandId"] = input.SourceCommandID
	}
	_, err := s.Append(EventCompactionEnd, end)
	return err
}

// CompactPrune replaces one range with a model-free notice.
//
// A prune exists for content whose value is its existence rather than its wording
// (a tool result that has been read once), so nothing is summarized and no model
// is called.
func (s *Session) CompactPrune(span SeqRange, seqs []int64, tokenCount int64, notice string) error {
	if span.End < span.Start {
		return fmt.Errorf("prune range end is before its start")
	}
	if len(seqs) == 0 {
		for seq := span.Start; seq <= span.End; seq++ {
			seqs = append(seqs, seq)
		}
	}
	if _, err := s.Append(EventCompactionPrune, map[string]any{
		"shadowedRange":      span,
		"shadowedSeqs":       seqs,
		"shadowedTokenCount": tokenCount,
	}); err != nil {
		return err
	}
	replacement := map[string]any{
		"content": []any{map[string]any{"type": "text", "text": notice}},
		"source":  map[string]any{"kind": "compaction-prune"},
		"role":    "user",
		"id":      NewID(),
	}
	raw, err := EncodeData(replacement)
	if err != nil {
		return err
	}
	_, err = s.append(Event{
		Type:      EventUserMessage,
		Data:      raw,
		SurfaceOp: &SurfaceOp{Replace: true, StartSeq: span.Start, EndSeq: span.End},
	})
	return err
}

// CompactionState is what a log says has already been compacted.
type CompactionState struct {
	// CompactedSeqs is every seq a completed compaction replaced.
	CompactedSeqs map[int64]bool
	// LastEndSeq is the newest compaction/end, or 0 when none completed.
	LastEndSeq int64
	// Started is a compaction whose end is missing, so a retry must not start a
	// second one over the same span.
	Started bool
}

// FoldCompaction reads the compaction events out of one log.
func FoldCompaction(events []Event) CompactionState {
	state := CompactionState{CompactedSeqs: map[int64]bool{}}
	for _, event := range events {
		switch event.Type {
		case EventCompactionStart:
			state.Started = true
		case EventCompactionSummary, EventCompactionPrune:
			var payload struct {
				ShadowedSeqs []int64 `json:"shadowedSeqs"`
			}
			if json.Unmarshal(event.Data, &payload) != nil {
				continue
			}
			for _, seq := range payload.ShadowedSeqs {
				state.CompactedSeqs[seq] = true
			}
		case EventCompactionEnd:
			state.Started = false
			state.LastEndSeq = event.Seq
		}
	}
	return state
}
