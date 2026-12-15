package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// Yielding to a user message.
//
// A steer arrives when the person types while a step runs. The queue is durable
// (agent/inbox.go), and the step boundary claims it — so a steer reaches the model
// on the next request. What that does not give is latency: a step blocked on a
// long tool waits out the tool, however long it takes, and the person watches the
// correction sit unread.
//
// This file is the one mechanism that shortens that: a running call can yield
// mid-step. Three things make it sound rather than approximate:
//
//   - The decision to yield is taken under the gate's own lock, the same one an
//     answer and a cancel take, so a call is either answered, cancelled, or
//     yielded — never two of them.
//   - A yield is recorded in the log before the wait is sealed, so the terminal
//     state the board reads is the one that actually happened.
//   - A write that cannot be confirmed leaves the wait alone. The call keeps
//     waiting and the answer can still land; nothing claims an interruption that
//     was never recorded.
//
// What a tool does when it yields is its own policy, named below: a shell command
// moves to the background, a search keeps running behind a job, a question ends,
// and the wait over a job returns what it has so far.

// YieldKind is how one call left the foreground.
type YieldKind int

const (
	// yieldNone reports that nothing was yielded.
	yieldNone YieldKind = iota
	// yieldPromoted hands the running work to a background job. The work is not
	// restarted and not killed: the job takes over the process or goroutine that
	// was already running.
	yieldPromoted
	// yieldSettled ends a wait that owed nothing else, such as a question. The
	// call's result is written by the caller as usual.
	yieldSettled
	// yieldReturned stops waiting but leaves the work running, which is what a
	// job_output wait does: the job continues and the result can be collected
	// again later.
	yieldReturned
)

// yieldPolicy names what one tool does when a user message arrives mid-call.
//
// It is a property of the tool, not a guess: a shell command can be adopted by a
// job because it has a process and an output stream, while a file write cannot be
// interrupted at all — half a write is a broken file, not a slower one.
type yieldPolicy int

const (
	// yieldNotAllowed leaves the call alone. It runs to completion and the steer
	// is claimed at the next step boundary, which is the behaviour every call had
	// before this file existed.
	yieldNotAllowed yieldPolicy = iota
	// yieldToBackground hands the work to a job and returns a job id.
	yieldToBackground
	// yieldToAnswer returns what the wait has so far; the work continues.
	yieldToAnswer
	// yieldToCancel ends the call without recording a cancellation.
	yieldToCancel
)

// yieldPolicyFor reports what one tool does when a steer arrives.
//
// Only a call that can give up its foreground safely appears here. Reads and
// writes are absent on purpose: they are short, and a write cannot be handed to
// anything. Approvals are absent because a decision is not the model's to defer.
func yieldPolicyFor(name string) yieldPolicy {
	switch name {
	case "bash", "pwsh", "grep", "glob", "web_search", "web_fetch":
		// These either own a process with an output stream or can keep a goroutine
		// running to completion; both survive losing their foreground reader.
		return yieldToBackground
	case "job_output":
		// The job keeps running; only this wait ends.
		return yieldToAnswer
	case askUserQuestionToolName:
		// A question nobody has answered ends here and the model decides whether to
		// ask again. Keeping the card alive would offer an answer no wait reads.
		return yieldToCancel
	}
	return yieldNotAllowed
}

// errYieldRecorded reports that a yield was recorded but the call could not be
// handed over. The caller keeps waiting: the log now says the interruption
// happened, and the alternative — returning an error result — would end a call
// whose answer may still arrive.
var errYieldRecorded = errorString("the interruption was recorded but the call did not yield")

// yieldSignals is the per-session broadcast a running call waits on.
//
// It is deliberately a close-and-replace rather than a counter: any number of
// calls can wait at once, and closing the channel wakes all of them. A caller that
// registers after the close must not miss the message, which is why registration
// checks the durable queue first — the queue, not the signal, is the truth.
type yieldSignals struct {
	mu      sync.Mutex
	chans   map[string]chan struct{}
	pending map[string]bool
}

func newYieldSignals() *yieldSignals {
	return &yieldSignals{chans: map[string]chan struct{}{}, pending: map[string]bool{}}
}

// register returns the channel a call should wait on, and whether a steer is
// already queued for this session.
//
// The two answers come from one critical section on purpose: a caller that asked
// "is one queued?" and then registered separately could miss a steer that landed
// between the two, and wait for a message already in hand.
func (y *yieldSignals) register(sessionID string) (<-chan struct{}, bool) {
	y.mu.Lock()
	defer y.mu.Unlock()
	ch, ok := y.chans[sessionID]
	if !ok {
		ch = make(chan struct{})
		y.chans[sessionID] = ch
	}
	return ch, y.pending[sessionID]
}

// notify wakes every wait of one session and arms the next generation.
func (y *yieldSignals) notify(sessionID string) {
	y.mu.Lock()
	defer y.mu.Unlock()
	y.pending[sessionID] = true
	if ch, ok := y.chans[sessionID]; ok {
		close(ch)
	}
	y.chans[sessionID] = make(chan struct{})
}

// clear forgets one session's pending steer, when the step boundary has claimed it.
func (y *yieldSignals) clear(sessionID string) {
	y.mu.Lock()
	defer y.mu.Unlock()
	delete(y.pending, sessionID)
}

// registerYieldWait is what a running call calls before it blocks.
//
// It reports the channel to select on and whether a steer is really waiting. The
// durable queue answers the second question, never the in-memory flag: a flag can
// outlive the message it announced — it did, and every tool then yielded at once,
// which is what made an approval end before anyone could answer it.
func (r *Runner) registerYieldWait(sess *session.Session) (<-chan struct{}, bool) {
	if r == nil || r.yields == nil || sess == nil {
		return nil, false
	}
	ch, _ := r.yields.register(sess.ID())
	return ch, r.steerQueued(sess)
}

// steerQueued reports whether the session's next-step queue holds a message.
//
// A failure to read the queue answers false: the caller then waits normally, which is
// the behaviour every call had before steer could interrupt a step.
func (r *Runner) steerQueued(sess *session.Session) bool {
	if r == nil || sess == nil {
		return false
	}
	state, err := r.inboxState(sess)
	return err == nil && len(state.NextStep) > 0
}

// notifyYield wakes the waits of one session after a steer was queued.
func (r *Runner) notifyYield(sessionID string) {
	if r == nil || r.yields == nil {
		return
	}
	r.yields.notify(sessionID)
}

// clearYieldWait drops the pending flag once a step boundary claimed the queue.
func (r *Runner) clearYieldWait(sessionID string) {
	if r == nil || r.yields == nil {
		return
	}
	r.yields.clear(sessionID)
}

// hasPendingSteer reports whether the session's next-step queue holds a message.
//
// It reads the durable queue rather than the in-memory flag: the flag is a wake-up
// hint, and a call that starts after the hint was consumed must still see the
// message.
func (r *Runner) hasPendingSteer(sess *session.Session) bool {
	state, err := r.inboxState(sess)
	return err == nil && len(state.NextStep) > 0
}

// recordInterrupt writes the durable record of one yielded call and reports
// whether the caller may proceed to seal its wait.
//
// The order matters more than the code: the event goes to disk first, so a failure
// leaves the wait untouched and the answer can still land. A caller that sealed
// first would have to choose between an interruption nothing recorded and an answer
// nobody can deliver.
func (r *Runner) recordInterrupt(sess *session.Session, callID, cause string) error {
	if r == nil || sess == nil || callID == "" {
		return errors.New("agent: cannot record an interruption without a call")
	}
	_, err := sess.Append(session.EventQuestionInterrupted, map[string]any{
		"callId": callID,
		"cause":  cause,
	})
	if err != nil {
		return fmt.Errorf("record question interruption for %s: %w", callID, err)
	}
	return nil
}

// YieldNotice is the text one yielded result carries, so the model knows why the
// call ended early and what to do about it.
func YieldNotice(kind YieldKind, detail string) string {
	switch kind {
	case yieldPromoted:
		if detail == "" {
			return "[moved to the background because the user sent a message; collect it with job_output]"
		}
		return fmt.Sprintf("[moved to background job %s because the user sent a message; collect it with job_output]", detail)
	case yieldReturned:
		if detail == "" {
			return "[this wait ended because the user sent a message; the job is still running]"
		}
		return fmt.Sprintf("[this wait ended because the user sent a message; job %s is still running]", detail)
	case yieldSettled:
		return "[this question was set aside because the user sent a message before answering]"
	}
	return ""
}

// yieldContextKey marks a cancellation that means "a user message arrived".
type yieldContextKey struct{}

// withYieldCause marks one context as cancelled by a steer.
func withYieldCause(ctx context.Context) context.Context {
	return context.WithValue(ctx, yieldContextKey{}, true)
}

// isYieldCause reports whether a context was cancelled by a steer rather than by a
// user cancel or a shutdown.
func isYieldCause(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	yielded, _ := ctx.Value(yieldContextKey{}).(bool)
	return yielded
}

// adoptWork hands one already-running computation to a background job.
//
// This is the seam the non-streaming tools share: a grep or a web fetch produces one
// result rather than a stream, so "moving to the background" means keeping the
// computation running and letting the job hold its result. The computation is
// started exactly once by the caller — adoption never re-runs it — and the job's
// output is the result text, written when the computation finishes.
//
// kill releases whatever backs the computation: a process group for ripgrep, a
// context for an HTTP fetch, nothing for an in-process walk that already observes
// its context.
func (e *ToolExecutor) adoptWork(
	inv ToolInvocation, kind, label string,
	result <-chan workResult, kill func(),
) (*backgroundJob, bool) {
	if e.jobs == nil {
		return nil, false
	}
	job, err := e.jobs.register(inv, kind, label)
	if err != nil {
		return nil, false
	}
	job.attach(kill)
	go func() {
		outcome, ok := <-result
		if !ok {
			job.settle("killed", "stopped before it finished", true)
			return
		}
		job.appendOutput("stdout", []byte(outcome.Text))
		if outcome.ErrText != "" {
			job.appendOutput("stderr", []byte(outcome.ErrText))
		}
		switch {
		case outcome.ErrText != "":
			job.settle("failed", outcome.ErrText, true)
		default:
			job.settle("completed", "", true)
		}
	}()
	return job, true
}

// workResult is what one adopted computation produced.
type workResult struct {
	// Text is the result the model would have read in the foreground.
	Text string
	// ErrText is the failure, when the computation failed. It is kept apart from
	// Text so a job_output can report the job as failed rather than as succeeded
	// with an error message inside the output.
	ErrText string
}

// toolCaller is one tool body, separated from the dispatch switch so the steer
// wrapper can run it twice without duplicating the switch.
type toolCaller func(ctx context.Context) ToolOutcome

// yieldToJob runs one non-streaming call under the steer watch.
//
// It reports whether the call yielded. When it did, the computation keeps running
// in the background and its result lands in the job; the model gets a job id instead
// of the result. When it did not, the caller runs the tool normally and the returned
// outcome is ignored.
//
// The computation is started once, in a goroutine, before the select: adopting it
// later never re-runs it, which is what keeps a search from being paid for twice.
func (e *ToolExecutor) yieldToJob(ctx context.Context, inv ToolInvocation, args map[string]any) (ToolOutcome, bool) {
	steer, pending := e.yieldWaitFor(inv)
	if steer == nil && !pending {
		return ToolOutcome{}, false
	}
	if pending {
		// The message is already queued: there is nothing to wait for, so the call
		// runs in the background from the start.
		return e.startJobCall(ctx, inv, args)
	}
	select {
	case <-steer:
		return e.startJobCall(ctx, inv, args)
	default:
		return ToolOutcome{}, false
	}
}

// startJobCall runs one call in the background and returns the job handle the model
// will use to collect it.
func (e *ToolExecutor) startJobCall(ctx context.Context, inv ToolInvocation, args map[string]any) (ToolOutcome, bool) {
	result := make(chan workResult, 1)
	// The computation observes its own derived context so job_kill can stop it
	// without touching the turn.
	workCtx, cancel := context.WithCancel(ctx)
	call := func(callCtx context.Context) ToolOutcome {
		return e.dispatchOne(callCtx, inv, args)
	}
	go func() {
		defer cancel()
		outcome := call(workCtx)
		item := workResult{Text: outcome.Text}
		if outcome.IsError {
			item.ErrText = outcome.Text
		}
		result <- item
	}()
	label := inv.Name
	if raw, ok := args["command"].(string); ok && strings.TrimSpace(raw) != "" {
		label = raw
	} else if raw, ok := args["pattern"].(string); ok && strings.TrimSpace(raw) != "" {
		label = raw
	}
	job, ok := e.adoptWork(inv, inv.Name, label, result, cancel)
	if !ok {
		cancel()
		return ToolOutcome{}, false
	}
	return ToolOutcome{Text: YieldNotice(yieldPromoted, job.id)}, true
}

// dispatchOne runs one decoded tool call. It is dispatch without the steer watch,
// so the background path does not try to yield a call that is already in a job.
func (e *ToolExecutor) dispatchOne(ctx context.Context, inv ToolInvocation, args map[string]any) ToolOutcome {
	return e.runTool(ctx, inv, args)
}
