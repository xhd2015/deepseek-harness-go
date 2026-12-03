package agent

// Queued input while a turn is running.
//
// DSH keeps two queues (packages/core/agent-loop/src/inbox.ts): `next-turn` waits for
// the turn to finish, `next-step` is inserted at the next step boundary of the turn
// that is already running. dsh-go had neither: a prompt that arrived while a turn ran
// was refused with CodeBusy, and "steer" cancelled the turn and started a new one,
// which discards the tool call in flight.
//
// The difference is what a reader sees. A queued prompt becomes a user message at a
// boundary the model can act on; a cancelled turn loses the work already dispatched.

import (
	"github.com/xhd2015/deepseek-harness-go/session"
)

// queueMode names where a prompt goes.
const (
	// QueueNextTurn waits for the running turn to finish.
	QueueNextTurn = "queue"
	// QueueNextStep inserts at the running turn's next step boundary.
	QueueNextStep = "steer"
)

// inbox holds the prompts waiting for one session.
type inbox struct {
	nextTurn []PromptRequest
	nextStep []PromptRequest
}

// enqueue records a prompt according to its mode and reports whether it was queued.
func (r *Runner) enqueue(sessionID string, req PromptRequest) bool {
	mode := req.Mode
	if mode == "" {
		mode = QueueNextTurn
	}
	if req.MessageID == "" {
		// The id is assigned when the prompt is accepted, not when it is delivered:
		// the queue row and the transcript message are only the same thing if they
		// carry the same id.
		req.MessageID = session.NewID()
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, running := r.cancels[sessionID]; !running {
		// Nothing is running, so the caller should start a turn instead.
		return false
	}
	box := r.inboxForLocked(sessionID)
	switch mode {
	case QueueNextStep:
		box.nextStep = append(box.nextStep, req)
	default:
		box.nextTurn = append(box.nextTurn, req)
	}
	return true
}

// inboxForLocked returns the session's queue, creating it on first use.
func (r *Runner) inboxForLocked(sessionID string) *inbox {
	if r.inboxes == nil {
		r.inboxes = map[string]*inbox{}
	}
	box := r.inboxes[sessionID]
	if box == nil {
		box = &inbox{}
		r.inboxes[sessionID] = box
	}
	return box
}

// takeNextStep removes and returns the next queued step prompt.
func (r *Runner) takeNextStep(sessionID string) (PromptRequest, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	box := r.inboxes[sessionID]
	if box == nil || len(box.nextStep) == 0 {
		return PromptRequest{}, false
	}
	req := box.nextStep[0]
	box.nextStep = box.nextStep[1:]
	return req, true
}

// takeNextTurn removes and returns the next queued turn prompt.
func (r *Runner) takeNextTurn(sessionID string) (PromptRequest, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	box := r.inboxes[sessionID]
	if box == nil || len(box.nextTurn) == 0 {
		return PromptRequest{}, false
	}
	req := box.nextTurn[0]
	box.nextTurn = box.nextTurn[1:]
	return req, true
}

// queued reports how many prompts are waiting, for diagnostics.
func (r *Runner) queued(sessionID string) (turns, steps int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	box := r.inboxes[sessionID]
	if box == nil {
		return 0, 0
	}
	return len(box.nextTurn), len(box.nextStep)
}

// QueuedPrompt is one prompt waiting behind a running turn, in the shape a client
// needs to draw the queue: the id it will be committed under, its place, and the
// content and source it will carry.
type QueuedPrompt struct {
	ID      string         `json:"id"`
	Index   int            `json:"index"`
	Content []ContentPart  `json:"content"`
	Source  map[string]any `json:"source"`
}

// QueuedPrompts returns the prompts waiting for one session, oldest first.
//
// The inbox is live state, not history: it answers while a turn is still running
// and is empty when nothing is queued. DSH exposes the same two queues through
// its session projections (agent.inbox.nextTurn / nextStep), which is what lets a
// client show "queued" instead of silently committing the message to the
// transcript later.
func (r *Runner) QueuedPrompts(sessionID string) (nextTurn, nextStep []QueuedPrompt) {
	r.mu.Lock()
	defer r.mu.Unlock()
	box := r.inboxes[sessionID]
	if box == nil {
		return []QueuedPrompt{}, []QueuedPrompt{}
	}
	return queuedPromptsOf(box.nextTurn), queuedPromptsOf(box.nextStep)
}

func queuedPromptsOf(prompts []PromptRequest) []QueuedPrompt {
	out := make([]QueuedPrompt, 0, len(prompts))
	for index, req := range prompts {
		out = append(out, QueuedPrompt{
			ID:      req.MessageID,
			Index:   index + 1,
			Content: req.Content,
			Source:  queuedSource(req),
		})
	}
	return out
}

// appendQueuedUser commits a queued prompt as the user message the next request sees.
func (r *Runner) appendQueuedUser(sess *session.Session, req PromptRequest) error {
	content := contentPartsJSON(req.Content)
	source := queuedSource(req)
	id := req.MessageID
	if id == "" {
		id = session.NewID()
	}
	_, err := sess.AppendSurface(session.EventUserMessage, map[string]any{
		"role":    "user",
		"id":      id,
		"content": content,
		"source":  source,
	})
	return err
}

// queuedSource is the source a queued prompt will be committed under, built the
// same way in the inbox projection and in the user message it becomes.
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

// promoteSteered moves any step prompt that outlived its turn to the next turn.
func (r *Runner) promoteSteered(sessionID string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	box := r.inboxes[sessionID]
	if box == nil || len(box.nextStep) == 0 {
		return
	}
	box.nextTurn = append(box.nextStep, box.nextTurn...)
	box.nextStep = nil
}
