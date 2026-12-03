package session

// The durable inbox: pending user input and the claims that move it into a turn.
//
// DSH keeps this projection on the session log rather than in the driver's memory
// (packages/core/agent-loop/src/inbox.ts): every mutation is an
// `agent/inbox/spliced` row, so a reload, a second reader, or a restarted process
// sees the same queue. The rules below are that fold, one for one -- including the
// claim, which is a splice that removed messages without saying the removal was a
// cancellation. A claim is what tells a reader "this message is now part of the
// running turn", which is how a steered message is drawn differently from a
// prompt that opened one.

import (
	"encoding/json"
	"fmt"
)

// InboxTarget names which pending list a splice touches.
const (
	InboxNextTurn = "next-turn"
	InboxNextStep = "next-step"
)

// InboxOutcomeCanceled marks a removal that discards the messages instead of
// claiming them.
const InboxOutcomeCanceled = "canceled"

// InboxMaxItems bounds one read: a queue longer than the composer can show is a
// bug or an abuse, and replaying it forever helps nobody.
const InboxMaxItems = 200

// InboxMessage is one pending user message. Its id is the id the message is
// committed under, so a queue row and the transcript row it becomes are the same
// object.
type InboxMessage struct {
	ID      string         `json:"id"`
	Role    string         `json:"role"`
	Content []any          `json:"content"`
	Source  map[string]any `json:"source"`
}

// InboxSplice is one durable mutation of a pending list: the same data shape DSH
// writes, so a reader that folds both logs answers the same way.
type InboxSplice struct {
	Target       string         `json:"target"`
	Start        int            `json:"start"`
	RemovedCount int            `json:"removedCount"`
	Inserted     []InboxMessage `json:"inserted"`
	// Outcome is empty for a claim and "canceled" for a discard.
	Outcome string `json:"outcome,omitempty"`
}

// MarshalJSON writes the shape DSH's writer produces, byte for byte.
//
// Three details matter across implementations: `inserted` must always be an
// array, because the reader spreads it (`queue.splice(start, count, ...inserted)`)
// and a nil slice would marshal as `null` and make that spread throw;
// `removedCount` appears only when something was removed, the way DSH's
// `...(actualDeleteCount === 0 ? {} : { removedCount })` writes it; and `outcome`
// appears only for a cancellation.
func (s InboxSplice) MarshalJSON() ([]byte, error) {
	inserted := s.Inserted
	if inserted == nil {
		inserted = []InboxMessage{}
	}
	return json.Marshal(struct {
		Target       string         `json:"target"`
		Start        int            `json:"start"`
		RemovedCount *int           `json:"removedCount,omitempty"`
		Inserted     []InboxMessage `json:"inserted"`
		Outcome      string         `json:"outcome,omitempty"`
	}{
		Target:       s.Target,
		Start:        s.Start,
		RemovedCount: removedCountField(s.RemovedCount),
		Inserted:     inserted,
		Outcome:      s.Outcome,
	})
}

// removedCountField states the count only when there is one to state.
func removedCountField(count int) *int {
	if count == 0 {
		return nil
	}
	return &count
}

// InboxState is the folded inbox: the two queues plus the claim that the turn
// loop is holding for an unopened step.
type InboxState struct {
	NextTurn    []InboxMessage
	NextStep    []InboxMessage
	Pending     []InboxMessage
	Interrupted []InboxMessage
}

// Queued reports whether anything is still waiting.
func (s InboxState) Queued() bool {
	return len(s.NextTurn) > 0 || len(s.NextStep) > 0
}

// FoldInbox replays the inbox projection from a session log.
//
// A malformed splice is an error rather than a silently skipped row: the queue is
// what the next turn will consume, so a log this build cannot read must not
// become a queue that quietly lost an entry.
func FoldInbox(events []Event) (InboxState, error) {
	state := InboxState{}
	for _, event := range events {
		switch event.Type {
		case EventAgentInboxSpliced:
			var splice InboxSplice
			if err := json.Unmarshal(event.Data, &splice); err != nil {
				return InboxState{}, fmt.Errorf("inbox splice at seq %d: %w", event.Seq, err)
			}
			if err := state.apply(splice); err != nil {
				return InboxState{}, fmt.Errorf("inbox splice at seq %d: %w", event.Seq, err)
			}
		case EventStepStart:
			// The claimed batch is running now.
			state.Pending = nil
		case EventTurnEnd:
			var stored struct {
				Reason struct {
					Kind string `json:"kind"`
				} `json:"reason"`
			}
			_ = json.Unmarshal(event.Data, &stored)
			if stored.Reason.Kind == CloseCauseInterrupted {
				state.Interrupted = state.Pending
			} else {
				state.Interrupted = nil
			}
			state.Pending = nil
		case EventSessionEndSeed:
			var stored struct {
				Inherited bool `json:"inherited"`
			}
			_ = json.Unmarshal(event.Data, &stored)
			if stored.Inherited {
				// A fork inherits the queue, never a claim the parent's turn left
				// unopened: that batch belongs to a turn this session does not have.
				state.Pending = nil
				state.Interrupted = nil
			}
		}
	}
	return state, nil
}

// apply folds one splice into the state.
func (s *InboxState) apply(splice InboxSplice) error {
	queue := s.queue(splice.Target)
	if queue == nil {
		return fmt.Errorf("unknown inbox target %q", splice.Target)
	}
	length := len(*queue)
	if splice.Start < 0 || splice.Start > length {
		return fmt.Errorf("invalid inbox splice start %d (queue %d)", splice.Start, length)
	}
	if splice.RemovedCount < 0 || splice.Start+splice.RemovedCount > length {
		return fmt.Errorf("invalid inbox splice removal %d at %d (queue %d)",
			splice.RemovedCount, splice.Start, length)
	}
	removed := append([]InboxMessage(nil), (*queue)[splice.Start:splice.Start+splice.RemovedCount]...)
	next := make([]InboxMessage, 0, length-splice.RemovedCount+len(splice.Inserted))
	next = append(next, (*queue)[:splice.Start]...)
	next = append(next, splice.Inserted...)
	next = append(next, (*queue)[splice.Start+splice.RemovedCount:]...)
	if len(next) > InboxMaxItems {
		return fmt.Errorf("inbox %s holds %d messages", splice.Target, len(next))
	}
	*queue = next
	if err := s.rejectDuplicateIDs(); err != nil {
		return err
	}
	if len(removed) == 0 {
		return nil
	}
	if splice.Outcome != InboxOutcomeCanceled {
		// A removal without an outcome is a claim: the turn took these messages.
		s.Pending = append(s.Pending, removed...)
		return nil
	}
	// A cancellation discards, and a message re-inserted by the same splice survives.
	discarded := map[string]bool{}
	for _, message := range removed {
		discarded[message.ID] = true
	}
	for _, message := range splice.Inserted {
		delete(discarded, message.ID)
	}
	keep := func(messages []InboxMessage) []InboxMessage {
		if len(messages) == 0 {
			return messages
		}
		out := messages[:0]
		for _, message := range messages {
			if !discarded[message.ID] {
				out = append(out, message)
			}
		}
		return out
	}
	s.Pending = keep(s.Pending)
	s.Interrupted = keep(s.Interrupted)
	return nil
}

func (s *InboxState) queue(target string) *[]InboxMessage {
	switch target {
	case InboxNextTurn:
		return &s.NextTurn
	case InboxNextStep:
		return &s.NextStep
	default:
		return nil
	}
}

// rejectDuplicateIDs enforces the invariant DSH checks after every splice: one
// message is pending in at most one place.
func (s *InboxState) rejectDuplicateIDs() error {
	seen := map[string]bool{}
	for _, queue := range [][]InboxMessage{s.NextTurn, s.NextStep} {
		for _, message := range queue {
			if seen[message.ID] {
				return fmt.Errorf("message %q is already pending", message.ID)
			}
			seen[message.ID] = true
		}
	}
	return nil
}

// PendingForStep returns the batch a turn claims when it opens a step: every
// next-step message, plus one next-turn message when this step opens a turn.
func (s InboxState) PendingForStep(nextTurn bool) []InboxMessage {
	claimed := append([]InboxMessage(nil), s.NextStep...)
	if nextTurn && len(s.NextTurn) > 0 {
		claimed = append(claimed, s.NextTurn[0])
	}
	return claimed
}

// NextStepSplice claims the whole next-step list.
func NextStepClaimSplice(state InboxState) InboxSplice {
	return InboxSplice{Target: InboxNextStep, Start: 0, RemovedCount: len(state.NextStep)}
}

// NextTurnClaimSplice claims the head of the next-turn list.
func NextTurnClaimSplice(state InboxState) InboxSplice {
	removed := 0
	if len(state.NextTurn) > 0 {
		removed = 1
	}
	return InboxSplice{Target: InboxNextTurn, Start: 0, RemovedCount: removed}
}
