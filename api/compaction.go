package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// Compaction answers three questions: compact this session now, report what has
// already been compacted, and reset the session into a new one at its compacted
// size. They are separate methods because each is useful alone.

// compactionModelSuggestion parses the optional model suggestion both manual
// compaction entry points accept. A suggestion is advisory: the runner may fall
// back to the session's own selection when it cannot resolve this route. Half a
// route is a caller error instead of being silently dropped.
func compactionModelSuggestion(raw *session.ModelSelection) (*modelconfig.Selection, error) {
	if raw == nil {
		return nil, nil
	}
	provider := strings.TrimSpace(raw.Provider)
	model := strings.TrimSpace(raw.Model)
	if provider == "" && model == "" {
		return nil, nil
	}
	if provider == "" || model == "" {
		return nil, fmt.Errorf("modelSelection needs both provider and model")
	}
	return &modelconfig.Selection{
		Provider:        provider,
		Model:           model,
		ReasoningEffort: strings.TrimSpace(raw.ReasoningEffort),
	}, nil
}

// compact answers session/compact: one manual compaction, no arguments.
//
// The ambiguity a caller can create is bounded: the method refuses while a turn is
// running, and a compaction that has nothing worth replacing reports that instead
// of writing an empty replacement.
func (s *Service) compact(args json.RawMessage) (any, error) {
	var request struct {
		SessionID      string                  `json:"sessionId"`
		ModelSelection *session.ModelSelection `json:"modelSelection"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if strings.TrimSpace(request.SessionID) == "" {
		return nil, fail(CodeBadRequest, "sessionId is required")
	}
	suggestion, err := compactionModelSuggestion(request.ModelSelection)
	if err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if s.cfg.Runner == nil {
		return nil, fail(CodeUnimplemented, "compaction is not configured")
	}
	compacted, err := s.cfg.Runner.Compact(request.SessionID, agent.CompactOptions{Model: suggestion})
	if err != nil {
		if errors.Is(err, agent.ErrCompactionBusy) {
			return nil, fail(CodeBusy, err.Error())
		}
		return nil, fail(CodeInternal, err.Error())
	}
	return map[string]any{"compacted": compacted}, nil
}

// compaction answers session/compaction: what this session's log says about it.
//
// The page reads this to show that a span was replaced rather than deleted, so it
// reports the spans, the events, and whether an attempt is still open.
func (s *Service) compaction(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	opened, err := s.openSession(request.SessionID)
	if err != nil {
		return nil, err
	}
	events := opened.Events(session.EventCompactionStart, session.EventCompactionSummary, session.EventCompactionEnd, session.EventCompactionPrune)
	state := session.FoldCompaction(events)

	compactedSeqs := make([]int64, 0, len(state.CompactedSeqs))
	for seq := range state.CompactedSeqs {
		compactedSeqs = append(compactedSeqs, seq)
	}
	sortInt64(compactedSeqs)

	type span struct {
		CompactionID string `json:"compactionId"`
		// SourceCommandID names the manual /compact that asked for this fold, so a
		// reader holding the command row (whose identity is the command, not the
		// compaction) can still reach the summary this span points at. Absent for
		// an automatic compaction, which no one typed.
		SourceCommandID string `json:"sourceCommandId,omitempty"`
		StartSeq        int64  `json:"startSeq"`
		SummarySeq      int64  `json:"summarySeq,omitempty"`
		EndSeq          int64  `json:"endSeq,omitempty"`
		Range           any    `json:"shadowedRange,omitempty"`
		TokenCount      int64  `json:"shadowedTokenCount,omitempty"`
		// InputTruncated says the summarization call did not replay the whole span.
		// A reader asking "why does this summary not mention the request" answers it
		// here instead of by reading the summarizer.
		InputTruncated bool   `json:"inputTruncated,omitempty"`
		Error          string `json:"error,omitempty"`
	}
	spans := make([]span, 0, 4)
	open := map[string]*span{}
	for _, event := range events {
		var header struct {
			CompactionID string `json:"compactionId"`
		}
		if json.Unmarshal(event.Data, &header) != nil || header.CompactionID == "" {
			continue
		}
		switch event.Type {
		case session.EventCompactionStart:
			// The command is named on the start as well as on the summary, so an
			// attempt that never wrote a summary still answers to the row that
			// asked for it (DSH writes `sourceCommandId` on every event of a
			// manual compaction).
			var payload struct {
				SourceCommandID string `json:"sourceCommandId"`
			}
			_ = json.Unmarshal(event.Data, &payload)
			entry := &span{
				CompactionID:    header.CompactionID,
				SourceCommandID: payload.SourceCommandID,
				StartSeq:        event.Seq,
			}
			spans = append(spans, *entry)
			open[header.CompactionID] = &spans[len(spans)-1]
		case session.EventCompactionSummary, session.EventCompactionPrune:
			entry := open[header.CompactionID]
			if entry == nil {
				continue
			}
			var payload struct {
				ShadowedRange      any    `json:"shadowedRange"`
				ShadowedTokenCount int64  `json:"shadowedTokenCount"`
				SourceCommandID    string `json:"sourceCommandId"`
				InputTruncated     bool   `json:"inputTruncated"`
			}
			if json.Unmarshal(event.Data, &payload) != nil {
				continue
			}
			entry.SummarySeq = event.Seq
			entry.Range = payload.ShadowedRange
			entry.TokenCount = payload.ShadowedTokenCount
			entry.SourceCommandID = payload.SourceCommandID
			entry.InputTruncated = payload.InputTruncated
		case session.EventCompactionEnd:
			entry := open[header.CompactionID]
			if entry == nil {
				continue
			}
			var payload struct {
				Error string `json:"error"`
			}
			_ = json.Unmarshal(event.Data, &payload)
			entry.EndSeq = event.Seq
			entry.Error = payload.Error
			delete(open, header.CompactionID)
		}
	}
	for id := range open {
		_ = id
	}
	return map[string]any{
		"compactions":   spans,
		"compactedSeqs": compactedSeqs,
		"active":        state.Started,
		"lastEndSeq":    state.LastEndSeq,
	}, nil
}

// compactionSummary answers session/compactionSummary: one fold's summary text.
//
// A page cannot serve this. `session/page` widens to the turn that holds the seq,
// so asking it for the single message at a fold's summarySeq on a real session
// returned ~4.7 MB — of which the summary was 6 KB — and a caller with a bounded
// read got no answer at all. This method reads the log itself and returns only what
// a reader asked for: the text, the seq it sits at, and whether the summarizer saw
// the whole span.
//
// Either identity resolves the fold. An automatic compaction's visible row carries
// the compaction id; a manual /compact row carries the command that asked for it,
// and both point at one summary.
func (s *Service) compactionSummary(args json.RawMessage) (any, error) {
	var request struct {
		SessionID       string `json:"sessionId"`
		CompactionID    string `json:"compactionId"`
		SourceCommandID string `json:"sourceCommandId"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	compactionID := strings.TrimSpace(request.CompactionID)
	commandID := strings.TrimSpace(request.SourceCommandID)
	if compactionID == "" && commandID == "" {
		return nil, fail(CodeBadRequest, "compactionId or sourceCommandId is required")
	}
	opened, err := s.openSession(request.SessionID)
	if err != nil {
		return nil, err
	}
	summary, found, ok := readCompactionSummaryEvent(opened.Events(session.EventCompactionStart, session.EventCompactionSummary, session.EventCompactionEnd), compactionID, commandID)
	if !ok {
		// The fold is not in this log at all: the reader's row and this session
		// disagree, which is a different answer from "it wrote no text".
		return nil, fail(CodeNotFound, "this session's log has no compaction matching that row")
	}
	if !found {
		// A fold that failed carries its reason on `compaction/end` (DSH records
		// the failed attempt the same way). Saying so is the difference between
		// "there is nothing to show" and "the summarizer refused this history".
		if summary.Error != "" {
			return nil, fail(CodeNotFound, "that compaction wrote no summary: "+summary.Error)
		}
		return nil, fail(CodeNotFound, "that compaction wrote no summary")
	}
	return summary, nil
}

// compactionSummaryEvent is what one fold's summary reads as.
type compactionSummaryEvent struct {
	CompactionID    string `json:"compactionId"`
	SourceCommandID string `json:"sourceCommandId,omitempty"`
	SummarySeq      int64  `json:"summarySeq"`
	Summary         string `json:"summary"`
	InputTruncated  bool   `json:"inputTruncated,omitempty"`
	// Error is why the fold produced no summary, when the attempt was recorded as
	// failed. Absent for a fold that wrote text.
	Error string `json:"error,omitempty"`
}

// readCompactionSummaryEvent finds one fold's summary in a log.
//
// `found` says the summary event is there and carries text; `ok` says the fold is
// there at all — its start event is enough. The two are separate so a caller can
// tell "a fold this log does not know" from "a fold that produced no text". A
// failed attempt is the second: its `compaction/end` says why, so the caller can
// name the cause instead of leaving the reader with a bare absence.
func readCompactionSummaryEvent(events []session.Event, compactionID, commandID string) (compactionSummaryEvent, bool, bool) {
	known := false
	failure := ""
	for _, event := range events {
		switch event.Type {
		case session.EventCompactionStart:
			var payload struct {
				CompactionID    string `json:"compactionId"`
				SourceCommandID string `json:"sourceCommandId"`
			}
			if json.Unmarshal(event.Data, &payload) != nil || !compactionMatches(payload.CompactionID, payload.SourceCommandID, compactionID, commandID) {
				continue
			}
			known = true
		case session.EventCompactionSummary:
			var payload struct {
				CompactionID    string `json:"compactionId"`
				SourceCommandID string `json:"sourceCommandId"`
				InputTruncated  bool   `json:"inputTruncated"`
				Summary         []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"summary"`
			}
			if json.Unmarshal(event.Data, &payload) != nil || !compactionMatches(payload.CompactionID, payload.SourceCommandID, compactionID, commandID) {
				continue
			}
			known = true
			text := compactionSummaryTextOf(payload.Summary)
			if text == "" {
				continue
			}
			return compactionSummaryEvent{
				CompactionID:    payload.CompactionID,
				SourceCommandID: payload.SourceCommandID,
				SummarySeq:      event.Seq,
				Summary:         text,
				InputTruncated:  payload.InputTruncated,
			}, true, true
		case session.EventCompactionEnd:
			var payload struct {
				CompactionID    string `json:"compactionId"`
				SourceCommandID string `json:"sourceCommandId"`
				Error           string `json:"error"`
			}
			if json.Unmarshal(event.Data, &payload) != nil || !compactionMatches(payload.CompactionID, payload.SourceCommandID, compactionID, commandID) {
				continue
			}
			known = true
			failure = payload.Error
		}
	}
	return compactionSummaryEvent{Error: failure}, false, known
}

// compactionMatches reports whether one fold's identities name the row asked for.
func compactionMatches(eventCompactionID, eventCommandID, compactionID, commandID string) bool {
	if compactionID != "" && eventCompactionID == compactionID {
		return true
	}
	return commandID != "" && eventCommandID == commandID
}

// compactionSummaryTextOf joins the text blocks a summary was written as.
func compactionSummaryTextOf(blocks []struct {
	Type string `json:"type"`
	Text string `json:"text"`
}) string {
	var out strings.Builder
	for _, block := range blocks {
		if block.Type != "" && block.Type != "text" {
			continue
		}
		out.WriteString(block.Text)
	}
	return strings.TrimSpace(out.String())
}

// compactIntoNew answers session/compactIntoNew: compact the source, then fork
// only its post-compaction surface into a child.
//
// The child starts at the compacted size instead of copying the source history,
// which is the difference between "reset into a smaller session" and "clone the
// whole thing". The source stays readable.
func (s *Service) compactIntoNew(args json.RawMessage) (any, error) {
	if s.draining() {
		return nil, fail(CodeShuttingDown, "server is shutting down; no new sessions until it restarts")
	}
	var request struct {
		SessionID string `json:"sessionId"`
		Cwd       string `json:"cwd"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if strings.TrimSpace(request.SessionID) == "" {
		return nil, fail(CodeBadRequest, "sessionId is required")
	}
	if s.cfg.Runner == nil || s.cfg.Store == nil {
		return nil, fail(CodeUnimplemented, "a compacted reset needs a session store")
	}
	if s.cfg.Runner.Busy(request.SessionID) || s.cfg.Runner.InMaintenance(request.SessionID) {
		// The surface must not move while it is being read into a request.
		return nil, fail(CodeBusy, "session is running; wait for the current turn before resetting")
	}
	source, err := s.openSession(request.SessionID)
	if err != nil {
		return nil, err
	}
	// A reset does not compact first: the surface already carries whatever
	// compaction produced, and with no context pressure a fresh /compact retains
	// nothing and would swallow the turns this seed exists to keep.
	surface, err := source.ReadModelContextEvents(context.Background(), session.SeqRange{})
	if err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	metadata, err := source.ReadEvents(context.Background(), session.EventMessageEdit)
	if err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	events := append(append([]session.Event(nil), surface...), metadata...)
	tokensBefore := compactedSeedTokens(surface)
	hadCheckpoint := false
	for _, event := range surface {
		if event.Type == session.EventUserMessage && sourceKindOf(event) == "compact-checkpoint" {
			hadCheckpoint = true
			break
		}
	}
	seed := buildCompactedSeed(events, surface)
	if len(seed) == 0 {
		return nil, fail(CodeForkUnavailable, "this session has no history to seed from")
	}
	cwd := strings.TrimSpace(request.Cwd)
	if cwd == "" {
		cwd = source.Cwd()
	}
	child, err := s.cfg.Store.CreateSeeded(cwd, source.Header(), seed)
	if err != nil {
		return nil, fail(CodeInternal, "compacted session: "+err.Error())
	}
	s.Workspaces.Add(cwd)
	value := map[string]any{
		"sessionId": child.ID(),
		// `compacted` reports whether the source carried a compaction checkpoint,
		// which is what DSH returns: the reset always runs, the flag says whether
		// a summary was part of what it kept.
		"compacted": hadCheckpoint,
	}
	if removed := tokensBefore - compactedSeedTokens(seed); removed > 0 {
		value["compactedTokens"] = removed
	}
	return value, nil
}

// sortInt64 orders a seq list ascending without importing a generic sort.
func sortInt64(values []int64) {
	for i := 1; i < len(values); i++ {
		for j := i; j > 0 && values[j] < values[j-1]; j-- {
			values[j], values[j-1] = values[j-1], values[j]
		}
	}
}
