package agent

// Queued input: the two lists a turn consumes from.
//
// DSH keeps these on the session log, not in the driver
// (packages/core/agent-loop/src/inbox.ts): every mutation is an
// `agent/inbox/spliced` row and the queues are a fold of those rows. That is what
// makes a queue survive a restart, what lets a second reader see it, and what
// tells a client that a message was *claimed* by the running turn rather than
// merely appended — the distinction a steered message is drawn with.
//
// The rules live in session/inbox.go so a reader and the runner fold the log the
// same way; this file is the runner's side of them.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// queueMode names where a prompt goes.
const (
	// QueueNextTurn waits for the running turn to finish.
	QueueNextTurn = "queue"
	// QueueNextStep inserts at the running turn's next step boundary.
	QueueNextStep = "steer"
)

// QueuedPrompt is one prompt waiting behind a running turn, in the shape a client
// needs to draw the queue: the id it will be committed under, its place, and the
// content and source it will carry.
type QueuedPrompt struct {
	ID      string         `json:"id"`
	Index   int            `json:"index"`
	Content []any          `json:"content"`
	Source  map[string]any `json:"source"`
}

// inboxState folds the session's own log. Every read goes through here: the
// queues are the log, so there is no second copy to keep in step.
func (r *Runner) inboxState(sess *session.Session) (session.InboxState, error) {
	return sess.InboxState()
}

// inboxMessageOf renders one prompt as the pending message it will be committed as.
func inboxMessageOf(req PromptRequest) session.InboxMessage {
	return session.InboxMessage{
		ID:      req.MessageID,
		Role:    "user",
		Content: contentPartsJSON(req.Content),
		Source:  queuedSource(req),
	}
}

// enqueue durably appends one prompt to the list its mode names.
func (r *Runner) enqueue(sess *session.Session, req PromptRequest) error {
	if req.MessageID == "" {
		// The id is assigned when the prompt is accepted, not when it is delivered:
		// the queue row and the transcript message are only the same thing if they
		// carry the same id.
		req.MessageID = session.NewID()
	}
	state, err := r.inboxState(sess)
	if err != nil {
		return err
	}
	target := session.InboxNextTurn
	length := len(state.NextTurn)
	if req.Mode == QueueNextStep {
		target, length = session.InboxNextStep, len(state.NextStep)
	}
	if _, err = sess.Append(session.EventAgentInboxSpliced, session.InboxSplice{
		Target:   target,
		Start:    length,
		Inserted: []session.InboxMessage{inboxMessageOf(req)},
	}); err != nil {
		return err
	}
	// A steered message wakes the calls a running step is blocked in, so the
	// correction reaches the model on the next request instead of after a tool that
	// may run for many minutes. It is announced only after the queue row is
	// durable: a wake-up for a message nobody can read would be a lie.
	if req.Mode == QueueNextStep {
		r.notifyYield(sess.ID())
	}
	return nil
}

// claimNextTurnPrompt takes the head of the next-turn queue, durably, and reports
// the message the turn opens with.
func (r *Runner) claimNextTurnPrompt(sess *session.Session) (session.InboxMessage, bool, error) {
	state, err := r.inboxState(sess)
	if err != nil {
		return session.InboxMessage{}, false, err
	}
	if len(state.NextTurn) == 0 {
		return session.InboxMessage{}, false, nil
	}
	message := state.NextTurn[0]
	if _, err := sess.Append(session.EventAgentInboxSpliced, session.NextTurnClaimSplice(state)); err != nil {
		return session.InboxMessage{}, false, err
	}
	return message, true, nil
}

// claimStepMessages takes everything waiting for the next step boundary.
func (r *Runner) claimStepMessages(sess *session.Session) ([]session.InboxMessage, error) {
	state, err := r.inboxState(sess)
	if err != nil {
		return nil, err
	}
	if len(state.NextStep) == 0 {
		return nil, nil
	}
	if _, err := sess.Append(session.EventAgentInboxSpliced, session.NextStepClaimSplice(state)); err != nil {
		return nil, err
	}
	// The steer has been taken, so nothing is waiting any more. Leaving the wake-up
	// armed would make every later long call believe a message is queued and yield at
	// once -- an approval would end before anyone could answer it. Clearing happens
	// here because this is the one place that consumes the queue.
	r.clearYieldWait(sess.ID())
	return append([]session.InboxMessage(nil), state.NextStep...), nil
}

// returnClaims puts a batch claimed for a step that never opened back at the head
// of the next-turn queue. It runs before turn/end, which is what settles the claim
// itself, so the messages are not lost with it.
func (r *Runner) returnClaims(sess *session.Session) error {
	state, err := r.inboxState(sess)
	if err != nil || len(state.Pending) == 0 {
		return err
	}
	queued := map[string]bool{}
	for _, message := range append(append([]session.InboxMessage(nil), state.NextTurn...), state.NextStep...) {
		queued[message.ID] = true
	}
	// A claim whose message is already on the surface is finished, not lost: the
	// turn opened and committed it before the step that would have settled the
	// claim. Putting it back would run the same prompt again, so the model reads
	// it twice after a pause and resume.
	committed := committedUserIDs(sess.Events(session.EventUserMessage))
	inserted := make([]session.InboxMessage, 0, len(state.Pending))
	for _, message := range state.Pending {
		if !queued[message.ID] && !committed[message.ID] {
			inserted = append(inserted, message)
		}
	}
	if len(inserted) == 0 {
		return nil
	}
	_, err = sess.Append(session.EventAgentInboxSpliced, session.InboxSplice{
		Target: session.InboxNextTurn, Start: 0, Inserted: inserted,
	})
	return err
}

// restoreInterruptedClaims returns the batch an interrupted turn had claimed for a
// step it never opened. The turn/end row is what parked it; opening the next turn
// is when it goes back in front of the queue.
func (r *Runner) restoreInterruptedClaims(sess *session.Session) error {
	state, err := r.inboxState(sess)
	if err != nil || len(state.Interrupted) == 0 {
		return err
	}
	queued := map[string]bool{}
	for _, message := range append(append([]session.InboxMessage(nil), state.NextTurn...), state.NextStep...) {
		queued[message.ID] = true
	}
	committed := committedUserIDs(sess.Events(session.EventUserMessage))
	inserted := make([]session.InboxMessage, 0, len(state.Interrupted))
	for _, message := range state.Interrupted {
		if !queued[message.ID] && !committed[message.ID] {
			inserted = append(inserted, message)
		}
	}
	if len(inserted) == 0 {
		return nil
	}
	_, err = sess.Append(session.EventAgentInboxSpliced, session.InboxSplice{
		Target: session.InboxNextTurn, Start: 0, Inserted: inserted,
	})
	return err
}

// appendClaimedUser commits one claimed message as the user message the next
// request sees, under the id it was queued with.
func (r *Runner) appendClaimedUser(sess *session.Session, message session.InboxMessage) error {
	_, err := sess.AppendSurface(session.EventUserMessage, map[string]any{
		"role":    "user",
		"id":      message.ID,
		"content": message.Content,
		"source":  message.Source,
	})
	return err
}

// promptFromInboxMessage rebuilds the request a queued message stands for, so the
// turn it opens runs exactly as if it had just arrived.
func promptFromInboxMessage(sess *session.Session, message session.InboxMessage) PromptRequest {
	req := PromptRequest{Session: sess, MessageID: message.ID, Source: message.Source, fromInbox: true}
	// The stored form is the durable one (an image is an attachment reference), so
	// the reader below is the inverse of contentPartsJSON rather than a plain
	// unmarshal into ContentPart.
	var stored []struct {
		Type       string `json:"type"`
		Text       string `json:"text"`
		MediaType  string `json:"mediaType"`
		Name       string `json:"name"`
		Data       string `json:"data"`
		Attachment *struct {
			AttachmentID string `json:"attachmentId"`
			MediaType    string `json:"mediaType"`
			Name         string `json:"name"`
		} `json:"attachment"`
	}
	if raw, err := json.Marshal(message.Content); err == nil {
		_ = json.Unmarshal(raw, &stored)
	}
	parts := make([]ContentPart, 0, len(stored))
	for _, part := range stored {
		converted := ContentPart{Type: part.Type, Text: part.Text, MediaType: part.MediaType, Name: part.Name, Data: part.Data}
		if part.Attachment != nil {
			converted.AttachmentID = part.Attachment.AttachmentID
			if converted.MediaType == "" {
				converted.MediaType = part.Attachment.MediaType
			}
			if converted.Name == "" {
				converted.Name = part.Attachment.Name
			}
		}
		parts = append(parts, converted)
	}
	req.Content = parts
	if message.Source != nil {
		if rpcID, ok := message.Source["rpcId"].(string); ok {
			req.RPCID = rpcID
		}
		if zone, ok := message.Source["clientTimeZone"].(string); ok {
			req.ClientTimeZone = zone
		}
		if mode, ok := message.Source["mode"].(string); ok {
			req.Mode = mode
		}
	}
	return req
}

// queued reports how many prompts are waiting, for diagnostics.
func (r *Runner) queued(sess *session.Session) (turns, steps int) {
	state, err := r.inboxState(sess)
	if err != nil {
		return 0, 0
	}
	return len(state.NextTurn), len(state.NextStep)
}

// QueuedPrompts returns the prompts waiting for one session, oldest first.
//
// The inbox is a fold of the log, so this answers while a turn is running, after a
// restart, and for a host that only has the session file.
func (r *Runner) QueuedPrompts(sess *session.Session) (nextTurn, nextStep []QueuedPrompt) {
	state, err := r.inboxState(sess)
	if err != nil {
		return []QueuedPrompt{}, []QueuedPrompt{}
	}
	return queuedPromptsOf(state.NextTurn), queuedPromptsOf(state.NextStep)
}

func queuedPromptsOf(messages []session.InboxMessage) []QueuedPrompt {
	out := make([]QueuedPrompt, 0, len(messages))
	for index, message := range messages {
		out = append(out, QueuedPrompt{
			ID:      message.ID,
			Index:   index + 1,
			Content: message.Content,
			Source:  message.Source,
		})
	}
	return out
}

// queuedSource is the source a queued prompt is committed under, built the same
// way in the inbox splice and in the user message it becomes.
func queuedSource(req PromptRequest) map[string]any {
	source := make(map[string]any, len(req.Source)+3)
	for key, value := range req.Source {
		source[key] = value
	}
	if _, ok := source["kind"]; !ok {
		source["kind"] = "user"
	}
	if req.RPCID != "" {
		source["rpcId"] = req.RPCID
	}
	if req.ClientTimeZone != "" {
		source["clientTimeZone"] = req.ClientTimeZone
	}
	return source
}

// Queue mutation errors. They carry the meaning the wire maps onto DSH's codes.
var (
	// ErrQueueItemNotFound: the message is no longer pending (already claimed).
	ErrQueueItemNotFound = errors.New("queued item is no longer pending")
	// ErrSteerUnavailable: steering only reaches a queued turn while one runs.
	ErrSteerUnavailable = errors.New("current turn no longer accepts steering")
	// ErrQueueEditEmpty: an edit must leave a message worth sending.
	ErrQueueEditEmpty = errors.New("queue edit content must include non-whitespace text")
	// ErrQueueTextOnly: a queued message carries text; attachments are not editable.
	ErrQueueTextOnly = errors.New("queue edits accept text content only")
	// ErrQueueActionUnknown: the caller asked for a mutation that does not exist.
	ErrQueueActionUnknown = errors.New("unknown queue action")
)

// UpdateQueue applies one mutation to a pending message: replace its text, drop
// it, or steer it into the running turn.
//
// The item is located by id across both queues, and every change is a splice, so
// the queue a reader folds is the queue this returns.
func (r *Runner) UpdateQueue(sess *session.Session, itemID, action string, content []any) error {
	itemID = strings.TrimSpace(itemID)
	if itemID == "" {
		return fmt.Errorf("%w: itemId is required", ErrQueueItemNotFound)
	}
	state, err := r.inboxState(sess)
	if err != nil {
		return err
	}
	target, index, message, ok := locateQueuedMessage(state, itemID)
	if !ok {
		return ErrQueueItemNotFound
	}
	switch action {
	case "edit":
		text := ""
		for _, block := range content {
			stored, ok := block.(map[string]any)
			if !ok {
				continue
			}
			if kind, _ := stored["type"].(string); kind != "text" {
				return fmt.Errorf("%w: queue edits accept text content only", ErrQueueTextOnly)
			}
			if value, ok := stored["text"].(string); ok {
				text += value
			}
		}
		if strings.TrimSpace(text) == "" {
			return ErrQueueEditEmpty
		}
		replaced := message
		replaced.Content = content
		_, err := sess.Append(session.EventAgentInboxSpliced, session.InboxSplice{
			Target: target, Start: index, RemovedCount: 1, Inserted: []session.InboxMessage{replaced},
		})
		return err
	case "remove":
		_, err := sess.Append(session.EventAgentInboxSpliced, session.InboxSplice{
			Target: target, Start: index, RemovedCount: 1, Outcome: session.InboxOutcomeCanceled,
		})
		return err
	case "steer":
		if !r.Running(sess.ID()) {
			return ErrSteerUnavailable
		}
		if target == session.InboxNextStep {
			// Already on its way into the running turn: a repeated steer is the
			// same request, not a refusal.
			return nil
		}
		if target != session.InboxNextTurn {
			return ErrSteerUnavailable
		}
		if _, err := sess.Append(session.EventAgentInboxSpliced, session.InboxSplice{
			Target: target, Start: index, RemovedCount: 1, Outcome: session.InboxOutcomeCanceled,
		}); err != nil {
			return err
		}
		// The message joins the running turn at its next step boundary.
		state, err = r.inboxState(sess)
		if err != nil {
			return err
		}
		if _, err = sess.Append(session.EventAgentInboxSpliced, session.InboxSplice{
			Target: session.InboxNextStep, Start: len(state.NextStep), Inserted: []session.InboxMessage{message},
		}); err != nil {
			return err
		}
		// The message is durable in the next-step queue: wake the calls a
		// running step is blocked in, the same way enqueue does for a steer.
		r.notifyYield(sess.ID())
		return nil
	default:
		return fmt.Errorf("%w: unknown queue action %q", ErrQueueActionUnknown, action)
	}
}

// promptAlreadyAccepted reports whether one RPC id already has a queued,
// claimed or committed message on this session. The durable queue and the
// session log are the identities, so the answer survives a restart instead of
// living in a map.
//
// The four places a message can be are all checked: the two queues, the batch a
// turn claimed for a step it has not opened yet (`Pending`), and the batch an
// interrupted turn parked for the next turn (`Interrupted`). A turn that has
// claimed a message but not yet committed it (pre-step compaction can take a
// while) is still the same message; a resend under its id must not queue it a
// second time.
func (r *Runner) promptAlreadyAccepted(sess *session.Session, rpcID string) bool {
	rpcID = strings.TrimSpace(rpcID)
	if rpcID == "" || sess == nil {
		return false
	}
	if state, err := r.inboxState(sess); err == nil {
		for _, queue := range [][]session.InboxMessage{state.NextTurn, state.NextStep, state.Pending, state.Interrupted} {
			for _, message := range queue {
				if value, _ := message.Source["rpcId"].(string); strings.TrimSpace(value) == rpcID {
					return true
				}
			}
		}
	}
	_, found, err := sess.FindEvent(context.Background(), session.EventUserMessage, -1, func(event session.Event) bool {
		var payload struct {
			Source struct {
				RPCID string `json:"rpcId"`
			} `json:"source"`
		}
		if json.Unmarshal(event.Data, &payload) != nil {
			return false
		}
		return strings.TrimSpace(payload.Source.RPCID) == rpcID
	})
	return err == nil && found
}

// locateQueuedMessage finds one pending message and where it sits.
func locateQueuedMessage(state session.InboxState, itemID string) (target string, index int, message session.InboxMessage, ok bool) {
	for _, candidate := range []struct {
		target  string
		message []session.InboxMessage
	}{
		{session.InboxNextTurn, state.NextTurn},
		{session.InboxNextStep, state.NextStep},
	} {
		for i, queued := range candidate.message {
			if queued.ID == itemID {
				return candidate.target, i, queued, true
			}
		}
	}
	return "", 0, session.InboxMessage{}, false
}

// committedUserIDs names the user messages already on the surface.
//
// A queue row and the transcript row it becomes share one id, which is what lets
// a claim be settled by looking at what the log actually holds rather than by
// waiting for a later marker: a message appended before the step opened is
// delivered, even if the turn stopped right there.
func committedUserIDs(events []session.Event) map[string]bool {
	ids := map[string]bool{}
	for _, event := range events {
		if event.Type != session.EventUserMessage {
			continue
		}
		var stored struct {
			ID string `json:"id"`
		}
		if json.Unmarshal(event.Data, &stored) == nil && stored.ID != "" {
			ids[stored.ID] = true
		}
	}
	return ids
}
