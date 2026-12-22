package session

// Closing a tail turn that no one closed.
//
// A process that dies mid-turn leaves a log whose last turn has a turn/start and no
// turn/end, and whose tool calls may have no results. Providers reject such a
// history (a dangling tool call), and a reader cannot tell "still running" from
// "abandoned". DSH repairs it with synthetic closers
// (packages/core/session/src/repair.ts): one error result per unanswered call, then
// step/end and turn/end, with sequences continuing after the last event, timestamps
// reusing the last one, and deterministic message ids.
//
// The two causes say different things to the model. An interrupted crash means "the
// call ran and we lost the answer", so retrying may be unsafe. A fork seed means
// "the parent may have finished this after the branch point", which is unsafe for the
// same reason. Both texts therefore tell the model to retry only what is read-only or
// idempotent, and otherwise verify external state or ask.

import (
	"context"
	"encoding/json"
	"fmt"
)

// Error codes recorded on a repaired call.
const (
	// ToolNotStarted marks a call recorded as requested but never as started.
	ToolNotStarted = "TOOL_NOT_STARTED"
	// ToolOutcomeUnknown marks a call that started but whose result never landed.
	ToolOutcomeUnknown = "TOOL_OUTCOME_UNKNOWN"
)

// Causes a tail turn may be closed for.
const (
	CloseCauseInterrupted = "interrupted"
	CloseCauseForked      = "forked"
)

// closerText is DSH's wording, copied: it is guidance the model acts on.
var closerText = map[string]struct{ started, notStarted string }{
	CloseCauseInterrupted: {
		started:    "The tool call was interrupted after it was recorded, but no result was durably recorded. Its outcome is unknown. Decide whether to retry from the tool semantics: retry only if the operation is read-only or idempotent; if it may have side effects, first verify external state or ask the user. Do not retry blindly.",
		notStarted: "The tool call was interrupted before the Harness recorded it as started. Retry it if it is still needed.",
	},
	CloseCauseForked: {
		started:    "The history inherited by this branch records this tool call starting but does not include its result. The parent session may have completed it after the fork point. Decide whether to retry from the tool semantics: retry only if the operation is read-only or idempotent; if it may have side effects, first verify external state or ask the user. Do not retry blindly.",
		notStarted: "The history inherited by this branch has no record of this tool call starting. The parent session may have executed it after the fork point. Decide whether to retry from the tool semantics: retry only if the operation is read-only or idempotent; if it may have side effects, first verify external state or ask the user. Do not retry blindly.",
	},
}

// pendingToolCall is one call the log left unanswered.
type pendingToolCall struct {
	turn    int
	step    int
	callSeq int64
	started bool
}

// toolRecovery tracks calls from assistant messages until their results arrive.
type toolRecovery struct {
	cause   string
	pending map[string]*pendingToolCall
	order   []string
	lastSeq int64
	lastAt  int64
	seen    bool
}

func newToolRecovery(cause string) *toolRecovery {
	if _, ok := closerText[cause]; !ok {
		cause = CloseCauseInterrupted
	}
	return &toolRecovery{cause: cause, pending: map[string]*pendingToolCall{}}
}

// observe consumes one event in sequence order.
func (r *toolRecovery) observe(event Event) {
	r.lastSeq, r.lastAt, r.seen = event.Seq, event.Time, true
	switch event.Type {
	case EventTurnStart, EventTurnEnd:
		// A closed turn boundary discards whatever was still pending in it. A
		// step/end does not: a step can end while a call it committed has no
		// result (the tool/call append or the tool/result append failed), and
		// the assistant/message that named the call is still in the history.
		// Keeping it pending lets OpenTurnClosers answer it before the turn is
		// closed. DSH clears pending at step/end; its live ToolCallRecovery
		// normally answers the call before that boundary, so the mismatch only
		// shows up when the step ends early.
		r.pending = map[string]*pendingToolCall{}
		r.order = nil
	case EventAssistantMessage:
		var stored struct {
			Turn    int `json:"turn"`
			Step    int `json:"step"`
			Message struct {
				Content []struct {
					Type string `json:"type"`
					ID   string `json:"id"`
				} `json:"content"`
			} `json:"message"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			return
		}
		for _, block := range stored.Message.Content {
			if block.Type != "tool-call" || block.ID == "" {
				continue
			}
			if _, seen := r.pending[block.ID]; !seen {
				r.order = append(r.order, block.ID)
			}
			r.pending[block.ID] = &pendingToolCall{turn: stored.Turn, step: stored.Step}
		}
	case EventToolCall:
		var stored struct {
			CallID string `json:"callId"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			return
		}
		if entry, ok := r.pending[stored.CallID]; ok {
			entry.callSeq = event.Seq
			entry.started = true
		}
	case EventToolResult:
		var stored struct {
			Turn    int `json:"turn"`
			Step    int `json:"step"`
			Message struct {
				ToolCallID string `json:"toolCallId"`
				Source     struct {
					CallID string `json:"callId"`
				} `json:"source"`
			} `json:"message"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			return
		}
		callID := stored.Message.Source.CallID
		if callID == "" {
			callID = stored.Message.ToolCallID
		}
		if entry, ok := r.pending[callID]; ok && entry.turn == stored.Turn && entry.step == stored.Step {
			delete(r.pending, callID)
			for i, id := range r.order {
				if id == callID {
					r.order = append(r.order[:i], r.order[i+1:]...)
					break
				}
			}
		}
	}
}

// results builds the error results for every call still unanswered, in transcript
// order, with sequences continuing after the last observed event.
func (r *toolRecovery) results() []Event {
	if !r.seen || len(r.order) == 0 {
		return nil
	}
	text := closerText[r.cause]
	seq := r.lastSeq + 1
	out := make([]Event, 0, len(r.order))
	for _, callID := range r.order {
		entry := r.pending[callID]
		if entry == nil {
			continue
		}
		body := text.notStarted
		code, name := ToolNotStarted, "ToolNotStartedError"
		var sources []int64
		if entry.started {
			body = text.started
			code, name = ToolOutcomeUnknown, "ToolOutcomeUnknownError"
			sources = []int64{entry.callSeq}
		}
		data := map[string]any{
			"turn": entry.turn,
			"step": entry.step,
			"message": map[string]any{
				// A deterministic id: repairing the same log twice yields the same
				// message identity instead of a new random one each time.
				"id":         fmt.Sprintf("%s-tool-result-%s-%d", r.cause, callID, seq),
				"role":       "tool",
				"toolCallId": callID,
				"isError":    true,
				"source":     map[string]any{"kind": "tool", "callId": callID},
				"content":    []any{map[string]any{"type": "text", "text": body}},
			},
			"error": map[string]any{"name": name, "code": code},
		}
		raw, err := EncodeData(data)
		if err != nil {
			continue
		}
		event := Event{Type: EventToolResult, Seq: seq, Time: r.lastAt, Data: raw, SurfaceOp: SplitSurface, SourceEventSeqs: sources}
		out = append(out, event)
		seq++
	}
	return out
}

// OpenTurnClosers returns the synthetic events that balance a log whose tail turn was
// never closed, or nil when the log is already balanced.
//
// cause is CloseCauseInterrupted for crash recovery and CloseCauseForked for a fork
// seed; the wording differs because what the model should assume differs.
func OpenTurnClosers(events []Event, cause string) []Event {
	recovery := newTurnRecovery(cause)
	for _, event := range events {
		recovery.observe(event)
	}
	return recovery.closers()
}

type turnRecovery struct {
	recovery           *toolRecovery
	openTurn, openStep int
	last               Event
}

func newTurnRecovery(cause string) *turnRecovery {
	return &turnRecovery{recovery: newToolRecovery(cause), openTurn: -1, openStep: -1}
}

func (r *turnRecovery) observe(event Event) {
	r.last = Event{Seq: event.Seq, Time: event.Time}
	r.recovery.observe(event)
	switch event.Type {
	case EventTurnStart:
		var stored struct {
			Turn int `json:"turn"`
		}
		if json.Unmarshal(event.Data, &stored) == nil {
			r.openTurn, r.openStep = stored.Turn, -1
		}
	case EventTurnEnd:
		r.openTurn, r.openStep = -1, -1
	case EventStepStart:
		var stored struct {
			Step int `json:"step"`
		}
		if json.Unmarshal(event.Data, &stored) == nil {
			r.openStep = stored.Step
		}
	case EventStepEnd:
		r.openStep = -1
	}
}

func (r *turnRecovery) closers() []Event {
	if r.openTurn < 0 {
		return nil
	}
	closers := r.recovery.results()
	seq := r.last.Seq + int64(len(closers)) + 1
	time := r.last.Time
	if r.openStep >= 0 {
		if raw, err := EncodeData(map[string]any{"turn": r.openTurn, "step": r.openStep}); err == nil {
			closers = append(closers, Event{Type: EventStepEnd, Seq: seq, Time: time, Data: raw})
			seq++
		}
	}
	if raw, err := EncodeData(map[string]any{
		"turn":   r.openTurn,
		"reason": map[string]any{"kind": r.recovery.cause},
	}); err == nil {
		closers = append(closers, Event{Type: EventTurnEnd, Seq: seq, Time: time, Data: raw})
	}
	return closers
}

// CloserWording is the guidance and error identity for one repaired call: the text
// the model sees, and the code a reader filters on.
func CloserWording(cause string, started bool) (text, code, name string) {
	wording, ok := closerText[cause]
	if !ok {
		wording = closerText[CloseCauseInterrupted]
	}
	if started {
		return wording.started, ToolOutcomeUnknown, "ToolOutcomeUnknownError"
	}
	return wording.notStarted, ToolNotStarted, "ToolNotStartedError"
}

// StartedToolCallIDs reports which of the given call IDs have a committed
// tool/call row in the log. A request-time reconciliation uses it to choose the
// wording for a call with no result: a call that started may already have had
// side effects, one that never started cannot have run.
func (s *Session) StartedToolCallIDs(ctx context.Context, callIDs []string) (map[string]bool, error) {
	wanted := make(map[string]bool, len(callIDs))
	for _, callID := range callIDs {
		if callID != "" {
			wanted[callID] = true
		}
	}
	started := map[string]bool{}
	if len(wanted) == 0 {
		return started, nil
	}
	events, err := s.ReadEvents(ctx, EventToolCall)
	if err != nil {
		return nil, err
	}
	for _, event := range events {
		var stored struct {
			CallID string `json:"callId"`
		}
		if json.Unmarshal(event.Data, &stored) == nil && wanted[stored.CallID] {
			started[stored.CallID] = true
		}
	}
	return started, nil
}
