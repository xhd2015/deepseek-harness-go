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
	if !ok {
		r.mu.Unlock()
		return false
	}
	r.paused[sessionID] = true
	r.mu.Unlock()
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
	r.mu.Unlock()
	if !wasPaused || running || opened == nil {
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

// RunMaintenance runs work that needs the agent while refusing to open a turn.
//
// DSH's runMaintenance throws when the agent already has active work, and on the way
// out returns to idle and wakes a latched driver if the queue has something waiting.
// Both are kept: a maintenance job that runs beside a turn could mutate the surface a
// live request is reading.
func (r *Runner) RunMaintenance(sessionID string, job func(context.Context) error) error {
	r.mu.Lock()
	if _, running := r.cancels[sessionID]; running {
		r.mu.Unlock()
		return fmt.Errorf("agent %s already has active work", sessionID)
	}
	if r.maintenance == nil {
		r.maintenance = map[string]bool{}
	}
	r.maintenance[sessionID] = true
	ctx, cancel := context.WithCancelCause(context.Background())
	r.maintenanceCancels[sessionID] = cancel
	r.mu.Unlock()

	defer func() {
		cancel(nil)
		r.mu.Lock()
		delete(r.maintenance, sessionID)
		delete(r.maintenanceCancels, sessionID)
		r.mu.Unlock()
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
