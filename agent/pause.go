package agent

// Pausing, resuming, and the maintenance phase.
//
// DSH splits an agent's life into three phases (packages/core/agent-loop/src/agent.ts):
// idle, running a turn, and maintenance -- work that needs the agent's exclusive
// attention but must not open a turn. Pausing is a cancel with a cause, not a separate
// state: the turn closes as an aborted hook turn, the queue is kept, and `resume`
// opens a new turn on the history that already exists.
//
// The distinction matters to the reader. A user stop means "I stopped this"; a pause
// means "this is suspended and can continue"; a disposal means nobody is listening any
// more. The turn/end row carries which one happened.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// pauseReason is the hook reason a paused turn records.
const pauseReason = "paused"

// cancelCause is what a cancelled turn records about why it stopped.
type cancelCause struct {
	kind   string
	reason string
}

// Error lets the cause travel through context.Cause.
func (c *cancelCause) Error() string {
	if c.reason != "" {
		return c.kind + ": " + c.reason
	}
	return c.kind
}

var (
	errPaused     = &cancelCause{kind: "hook", reason: pauseReason}
	errUserCancel = &cancelCause{kind: "user"}
	errDisposed   = &cancelCause{kind: "disposed"}
	// errShutdown is the cause a turn is given when a graceful shutdown ran out
	// of grace. It is a different word from errDisposed on purpose: "the process
	// is going away and this turn could not stop in time" is something a reader
	// (and the restart that follows) can act on, while a disposal is a teardown.
	errShutdown = &cancelCause{kind: "shutdown", reason: "timeout"}
	// errHandoff is the cause a turn is given when a graceful shutdown is handing
	// its work to the next process on purpose.
	//
	// It is a fourth word because the log it leaves must differ from every other
	// stop: a call taken over this way records NO result, and the question it was
	// waiting on stays open. Reading it as a cancel (or as a shutdown timeout)
	// would end the call on disk and the next process could not resume it.
	errHandoff = &cancelCause{kind: "handoff", reason: "graceful"}
)

// causeOf reads the cancel cause of a turn.
func causeOf(ctx context.Context) *cancelCause {
	if ctx == nil {
		return nil
	}
	var cause *cancelCause
	if errors.As(context.Cause(ctx), &cause) {
		return cause
	}
	return nil
}

// haltedReason is the turn/end reason for a cancelled turn.
func haltedReason(ctx context.Context) map[string]any {
	cause := causeOf(ctx)
	if cause == nil {
		return abortedReason()
	}
	return haltReason(cause)
}

// haltReason renders one cause as the aborted turn/end payload every halting
// path shares, so a pause, a cancel, a disposal and a shutdown are told apart by
// their reason rather than by four spellings of the same event.
func haltReason(cause *cancelCause) map[string]any {
	reason := map[string]any{"kind": cause.kind}
	if cause.reason != "" {
		reason["reason"] = cause.reason
	}
	return map[string]any{"kind": "aborted", "reason": reason}
}

// Pause suspends the running turn and keeps its queued input.
//
// It reports false when nothing is running, which is the same answer DSH's pause()
// gives for an idle agent: there is nothing to suspend, and silently succeeding would
// imply a state change that did not happen.
func (r *Runner) Pause(sessionID string) bool {
	r.mu.Lock()
	cancel, ok := r.cancels[sessionID]
	if ok {
		r.paused[sessionID] = true
	}
	if !ok {
		// Maintenance is active work too: DSH's pause cancels its phase and keeps
		// the inbox, so a queued prompt can still open a turn after it settles.
		cancel, ok = r.maintenanceCancels[sessionID]
	}
	r.mu.Unlock()
	if !ok {
		return false
	}
	cancel(errPaused)
	return true
}

// Resume continues a paused session by opening a turn on the history that already
// exists: no queued message is claimed and no user message is injected, so the model
// sees exactly what was on screen when the stream was cut.
func (r *Runner) Resume(sessionID string, opened *session.Session) bool {
	r.mu.Lock()
	wasPaused := r.paused[sessionID]
	_, running := r.cancels[sessionID]
	_, maintenance := r.maintenance[sessionID]
	r.mu.Unlock()
	if !wasPaused || running || maintenance || opened == nil {
		return false
	}
	started := r.Start(context.Background(), PromptRequest{
		Session:      opened,
		Continuation: true,
		RPCID:        "resume-" + sessionID,
	})
	if started {
		r.mu.Lock()
		delete(r.paused, sessionID)
		r.mu.Unlock()
	}
	return started
}

// ErrAgentBusy marks a maintenance request refused because a turn or another
// maintenance job already owns the agent.
var ErrAgentBusy = errors.New("agent already has active work")

// RunMaintenance runs work that needs the agent while refusing to open a turn.
//
// DSH's runMaintenance throws when the agent already has active work, and on the
// way out returns to idle and wakes a latched driver if the queue has something
// waiting. Both are kept: a maintenance job that runs beside a turn could mutate
// the surface a live request is reading. The wake is latched by Start for input
// that arrived during the job, and is consumed on both success and failure, the
// way DSH's finally clause does.
func (r *Runner) RunMaintenance(sess *session.Session, job func(context.Context) error) error {
	if sess == nil {
		return fmt.Errorf("maintenance needs a session")
	}
	id := sess.ID()
	r.mu.Lock()
	if _, running := r.cancels[id]; running {
		r.mu.Unlock()
		return fmt.Errorf("%w: %s already has active work", ErrAgentBusy, id)
	}
	if r.maintenance[id] {
		r.mu.Unlock()
		return fmt.Errorf("%w: %s is already in maintenance", ErrAgentBusy, id)
	}
	if r.maintenance == nil {
		r.maintenance = map[string]bool{}
	}
	r.maintenance[id] = true
	delete(r.maintenanceWake, id)
	ctx, cancel := context.WithCancelCause(context.Background())
	r.maintenanceCancels[id] = cancel
	r.mu.Unlock()

	defer func() {
		cause := context.Cause(ctx)
		cancel(nil)
		r.mu.Lock()
		delete(r.maintenance, id)
		delete(r.maintenanceCancels, id)
		wake := r.maintenanceWake[id]
		delete(r.maintenanceWake, id)
		r.mu.Unlock()
		if errors.Is(cause, errDisposed) {
			return
		}
		if wake || r.inboxHasPending(sess) {
			r.wakeAfterIdle(sess)
		}
	}()
	return job(ctx)
}

// InMaintenance reports whether the agent is running a maintenance job.
func (r *Runner) InMaintenance(sessionID string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.maintenance[sessionID]
}

// Running reports whether a turn is in flight for this session.
func (r *Runner) Running(sessionID string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	_, ok := r.cancels[sessionID]
	return ok
}

// PausedCheckpoint returns the last durable turn boundary if it ended with
// the pause cause consumed by a continuation.
func PausedCheckpoint(ctx context.Context, opened *session.Session) (session.Event, bool, error) {
	event, err := opened.LatestTurnBoundary(ctx)
	if err != nil || event.Type != session.EventTurnEnd {
		return event, false, err
	}
	var end struct {
		Reason struct {
			Kind  string `json:"kind"`
			Cause struct {
				Kind   string `json:"kind"`
				Reason string `json:"reason"`
			} `json:"reason"`
		} `json:"reason"`
	}
	if err := json.Unmarshal(event.Data, &end); err != nil {
		return event, false, fmt.Errorf("decode turn end at seq %d: %w", event.Seq, err)
	}
	reason := end.Reason
	return event, reason.Kind == "aborted" && reason.Cause.Kind == errPaused.kind && reason.Cause.Reason == errPaused.reason, nil
}

// RequestPauseAtCheckpoint asks a running session to suspend at its next
// checkpoint instead of now. It reports false when no turn is running, which is
// the same answer Pause gives an idle agent: there is nothing to suspend.
//
// The distinction is the whole point of a graceful shutdown. Pause cuts a tool
// mid-write and a response mid-read; this waits for the boundary where both are
// complete, so the resumed turn continues from a history a reader would accept.
func (r *Runner) RequestPauseAtCheckpoint(sessionID string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, running := r.cancels[sessionID]; !running {
		if r.maintenance[sessionID] {
			// Maintenance opens no turn, so there is no checkpoint to reach; the
			// caller treats it as not-running and lets it finish or time out.
			return false
		}
		return false
	}
	if r.pausePending == nil {
		r.pausePending = map[string]bool{}
	}
	r.pausePending[sessionID] = true
	return true
}

// pauseAtCheckpoint consumes a pending request at a step boundary. The turn's
// own cancel carries errPaused, so the cancellation that stops the enclosing
// loop and the reason the log records are the same fact.
func (r *Runner) pauseAtCheckpoint(sessionID string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.pausePending[sessionID] {
		return false
	}
	delete(r.pausePending, sessionID)
	if r.paused == nil {
		r.paused = map[string]bool{}
	}
	r.paused[sessionID] = true
	if cancel, ok := r.cancels[sessionID]; ok {
		cancel(errPaused)
	}
	return true
}

// TerminateForShutdown stops a turn that a graceful shutdown could not wait for.
func (r *Runner) TerminateForShutdown(sessionID string) bool {
	r.mu.Lock()
	cancel, ok := r.cancels[sessionID]
	delete(r.pausePending, sessionID)
	r.mu.Unlock()
	if !ok {
		return false
	}
	cancel(errShutdown)
	return true
}

// BeginQuestionHandoff claims every open question for a graceful shutdown and
// reports what the next process has to do with them.
//
// accepted answers already landed and their results are still owed: the caller must
// wait for each before writing the handoff record, or the answer is lost. waiting
// asks nobody answered: their waiter is woken on the handoff path, no result is
// recorded, and the next process publishes the question again.
func (r *Runner) BeginQuestionHandoff() (accepted, waiting []QuestionHandoff) {
	if r == nil {
		return nil, nil
	}
	accepted, waiting = r.questions.beginHandoff()
	if len(waiting) > 0 {
		r.mu.Lock()
		if r.handingOff == nil {
			r.handingOff = map[string]bool{}
		}
		for _, item := range waiting {
			r.handingOff[item.Session] = true
		}
		r.mu.Unlock()
	}
	return accepted, waiting
}

// EndQuestionHandoff gives the questions back when the shutdown could not complete.
func (r *Runner) EndQuestionHandoff() {
	if r == nil {
		return
	}
	r.questions.endHandoff()
	r.mu.Lock()
	r.handingOff = nil
	r.mu.Unlock()
}

// handoffFor reports whether this session's turn is being handed to the next process.
func (r *Runner) handoffFor(sessionID string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.handingOff[sessionID]
}

// UnconfirmedAnswers reports how many accepted answers still have no result on disk.
func (r *Runner) UnconfirmedAnswers() int {
	if r == nil {
		return 0
	}
	return r.questions.inFlightCount()
}

// ConfirmQuestionResult records that one accepted answer's result is on disk.
func (r *Runner) ConfirmQuestionResult(sessionID, callID string) {
	if r == nil || r.questions == nil {
		return
	}
	r.questions.confirmResult(questionKey(sessionID, callID))
}

// RunningSessions lists the sessions with a turn in flight, in the order the
// runner knows them (map order; callers sort when the order is visible).
func (r *Runner) RunningSessions() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	ids := make([]string, 0, len(r.cancels))
	for id := range r.cancels {
		ids = append(ids, id)
	}
	return ids
}

// RestoreSession continues a session a previous process paused. The paused flag
// lives in this process's memory, so a resumed-from-disk session has to be named
// paused first; without that Resume refuses the very session it exists for.
func (r *Runner) RestoreSession(sessionID string, opened *session.Session) bool {
	if opened == nil {
		return false
	}
	r.mu.Lock()
	if r.paused == nil {
		r.paused = map[string]bool{}
	}
	r.paused[sessionID] = true
	r.mu.Unlock()
	return r.Resume(sessionID, opened)
}
