package agent

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// Approval is the one gate the model cannot pass on its own.
//
// DSH writes an `approval/asked` record, waits for an answerer, then writes the
// matching `approval/decided`. The pair is the audit trail: a decision with no
// question, or a question with no decision, is a log a reader cannot trust. The
// wait happens between the two writes, which is why the ask must be inside an
// open turn — a bare pair between turns is crash-tail garbage on reload.

// ApprovalOutcome is the closed vocabulary, identical to DSH's.
type ApprovalOutcome string

const (
	// ApprovalAllowedOnce is the only grant: one call, no standing permission.
	ApprovalAllowedOnce ApprovalOutcome = "allowed-once"
	ApprovalRejected    ApprovalOutcome = "rejected"
	ApprovalCancelled   ApprovalOutcome = "cancelled"
	// ApprovalUnavailable is the fail-closed answer when nobody can decide.
	ApprovalUnavailable ApprovalOutcome = "unavailable"
	// ApprovalInterrupted is a decision a user message ended before it was made.
	// It is not a cancellation: the person did not decline, they said something
	// else first, and the board shows that difference after a reload.
	ApprovalInterrupted ApprovalOutcome = "interrupted"
)

// ApprovalRequest is what the page is shown.
type ApprovalRequest struct {
	ID       string `json:"id"`
	Session  string `json:"sessionId"`
	ToolName string `json:"toolName"`
	CallID   string `json:"callId,omitempty"`
	Reason   string `json:"reason,omitempty"`
	// The escalation itself, in structured form.
	//
	// Reason already says it in a sentence, but a sentence is for a reader, not
	// for a page: a consumer that wants to show "workspace-write -> full access"
	// and the command would have to parse prose that is free to change. These
	// three are the same facts without the parsing.
	RequestedSandbox string `json:"requestedSandbox,omitempty"`
	EffectiveSandbox string `json:"effectiveSandbox,omitempty"`
	Command          string `json:"command,omitempty"`
}

// approvalGate carries pending approvals between the runner and the page.
type approvalGate struct {
	mu      sync.Mutex
	pending map[string]*pendingApproval
}

// pendingApproval is one question waiting for an answer.
type pendingApproval struct {
	request ApprovalRequest
	answer  chan ApprovalOutcome
}

// newApprovalGate builds an empty gate.
func newApprovalGate() *approvalGate {
	return &approvalGate{pending: map[string]*pendingApproval{}}
}

// ask registers one question and returns the channel its answer arrives on.
func (g *approvalGate) ask(request ApprovalRequest) chan ApprovalOutcome {
	answer := make(chan ApprovalOutcome, 1)
	g.mu.Lock()
	g.pending[request.ID] = &pendingApproval{request: request, answer: answer}
	g.mu.Unlock()
	return answer
}

// interrupt ends one approval because a user message arrived.
//
// Like settle, it decides under the gate's lock, so an answer and a steer cannot
// both win: whichever takes the entry owns the outcome. The caller must have written
// the interruption to the log first when it wants the record to survive a reload.
func (g *approvalGate) interrupt(id string) bool {
	g.mu.Lock()
	entry, ok := g.pending[id]
	if ok {
		delete(g.pending, id)
	}
	g.mu.Unlock()
	if !ok {
		return false
	}
	entry.answer <- ApprovalInterrupted
	return true
}

// claim removes one entry and reports whether this caller owned it.
//
// It is the arbitration a steer takes against a decision: settle delivers and claims
// in the same critical section, so whoever removes the entry decides the outcome.
// The steer branch must use this rather than delete-and-assume, or a decision already
// accepted would be reported as an interruption nobody made.
func (g *approvalGate) claim(id string) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if _, ok := g.pending[id]; !ok {
		return false
	}
	delete(g.pending, id)
	return true
}

// settle delivers one answer, reporting whether the question was still open.
func (g *approvalGate) settle(id string, outcome ApprovalOutcome) bool {
	g.mu.Lock()
	entry, ok := g.pending[id]
	if ok {
		delete(g.pending, id)
	}
	g.mu.Unlock()
	if !ok {
		return false
	}
	entry.answer <- outcome
	return true
}

// PendingApprovals lists the open questions, for a page that just reconnected.
func (r *Runner) PendingApprovals() []ApprovalRequest {
	r.approvals.mu.Lock()
	defer r.approvals.mu.Unlock()
	requests := make([]ApprovalRequest, 0, len(r.approvals.pending))
	for _, entry := range r.approvals.pending {
		requests = append(requests, entry.request)
	}
	return requests
}

// AnswerApproval delivers a user's decision. It reports whether a question was
// waiting: answering nothing must not read as success.
func (r *Runner) AnswerApproval(id string, outcome ApprovalOutcome) bool {
	switch outcome {
	case ApprovalAllowedOnce, ApprovalRejected, ApprovalCancelled, ApprovalUnavailable:
	default:
		return false
	}
	return r.approvals.settle(id, outcome)
}

// requestApproval writes the audit pair around one wait.
//
// The `never` policy short-circuits before any wait: it is a decision the log can
// state without asking, and pretending to ask would make the audit trail lie about
// whether the user was consulted.
func (r *Runner) requestApproval(ctx context.Context, sess *session.Session, requested, effective string, inv ToolInvocation, command string) ApprovalOutcome {
	toolName := inv.Name
	if toolName == "" {
		toolName = "bash"
	}
	reason := approvalReason(command, requested, effective)
	return r.askApproval(ctx, sess, toolName, inv.CallID, reason, escalation{
		Requested: requested,
		Effective: effective,
		Command:   command,
	})
}

// askApproval writes the audit pair around one wait.
//
// The wait has no deadline unless the deployment configured one: a person who
// comes back to the page later still finds the question and can answer it
// (DSH's behaviour). The turn it belongs to is the bound — a cancelled turn ends
// the wait as `cancelled`, a steer as `interrupted`.
func (r *Runner) askApproval(ctx context.Context, sess *session.Session, toolName, callID, reason string, esc escalation) ApprovalOutcome {
	policy := e_policyOf(r, sess)
	if policy.Approval == session.ApprovalNever {
		// No prompt is shown under `never`; the log states the refusal without
		// pretending a question was ever put to the user.
		return ApprovalRejected
	}
	id := "approval-" + session.NewID()
	asked := map[string]any{
		"id":       id,
		"toolName": toolName,
		"callId":   callID,
		"reason":   reason,
	}
	if esc.Requested != "" {
		asked["requestedSandbox"] = esc.Requested
	}
	if esc.Effective != "" {
		asked["effectiveSandbox"] = esc.Effective
	}
	if esc.Command != "" {
		asked["command"] = esc.Command
	}
	if _, err := sess.Append(session.EventApprovalAsked, asked); err != nil {
		// Without the question the pair cannot be honest; fail closed. The failure
		// is logged because the alternative is a silent `unavailable` that looks
		// identical to "nobody was listening" from the outside.
		r.logf("session %s: cannot record approval/asked: %v", sess.ID(), err)
		return ApprovalUnavailable
	}
	answer := r.approvals.ask(ApprovalRequest{
		ID: id, Session: sess.ID(), ToolName: toolName, CallID: callID, Reason: reason,
		RequestedSandbox: esc.Requested, EffectiveSandbox: esc.Effective, Command: esc.Command,
	})
	outcome := ApprovalUnavailable
	request := ApprovalRequest{
		ID: id, Session: sess.ID(), ToolName: toolName, CallID: callID, Reason: reason,
		RequestedSandbox: esc.Requested, EffectiveSandbox: esc.Effective, Command: esc.Command,
	}
	if r.answerer != nil {
		outcome = r.answerer(request)
	} else {
		// The page decides. With no listener installed, nobody can answer, so the
		// request fails closed immediately instead of waiting out a window that has
		// no one on the other end.
		if r.notifyApproval == nil {
			// No page hook: this deployment cannot ask. Logged so the difference
			// between "not wired" and "asked but unanswered" is visible.
			r.logf("session %s: approval %s has no notifier installed", sess.ID(), id)
			outcome = ApprovalUnavailable
		} else {
			// The notifier must only DELIVER the question. Running the wait inside it
			// made the answer undeliverable: the notifier blocked on the waterfall
			// until its own timeout, so a decision arriving on `answer` had nothing
			// reading it and the caller waited out the whole window while the page
			// showed no pending item. Publishing asynchronously and waiting here
			// keeps one wait, owned by the caller.
			go r.notifyApproval(request)
			// A user message ends the wait without a decision: the person said
			// something else first, and the board keeps the card to say so.
			//
			// The steer and a decision go through the same arbitration. Claiming the
			// entry is what decides the winner: a decision that already took it owns
			// the outcome, so a steer arriving at the same instant must read the
			// decision rather than overwrite it with an interruption nobody made.
			steer, steerPending := r.registerYieldWait(sess)
			if steerPending && r.approvals.claim(id) {
				outcome = ApprovalInterrupted
			} else {
				// Only a configured window ends the wait on its own; the default is
				// to wait for the person, as DSH does. A turn that is cancelled is
				// the third exit: without it, turning off the timer would leave a
				// cancelled call blocked on a question nobody can answer any more.
				var expire <-chan time.Time
				if window := r.approvalWindow(sess.ID()); window > 0 {
					timer := time.NewTimer(window)
					defer timer.Stop()
					expire = timer.C
				}
				var ctxDone <-chan struct{}
				if ctx != nil {
					ctxDone = ctx.Done()
				}
				select {
				case outcome = <-answer:
				case <-steer:
					if r.approvals.claim(id) {
						outcome = ApprovalInterrupted
					} else {
						// The decision won the claim, so its outcome is the one that
						// happened; read it rather than reporting an interruption.
						outcome = <-answer
					}
				case <-ctxDone:
					if r.approvals.claim(id) {
						outcome = ApprovalCancelled
					} else {
						// The decision landed just as the turn was cancelled; its
						// outcome is the decision that was actually made.
						outcome = <-answer
					}
				case <-expire:
					// Claim the entry the way the other exits do: a window that ended
					// must not leave the question in the gate, or a late answer would
					// still be accepted and PendingApprovals would list a closed ask.
					if r.approvals.claim(id) {
						outcome = ApprovalUnavailable
					} else {
						outcome = <-answer
					}
				}
			}
			// Whatever ends the wait — a timeout, a cancellation, another answerer —
			// the question is over. Withdrawing it is what keeps a consumer from
			// offering a button for a decision that can no longer take effect.
			if r.withdrawApproval != nil {
				r.withdrawApproval(request, outcome)
			}
		}
	}
	if outcome == "" {
		outcome = ApprovalUnavailable
	}
	if _, err := sess.Append(session.EventApprovalDecided, map[string]any{
		"id":      id,
		"outcome": string(outcome),
	}); err != nil {
		return ApprovalUnavailable
	}
	return outcome
}

// e_policyOf reads one session's folded permission state.
func e_policyOf(r *Runner, sess *session.Session) session.PermissionState {
	return session.FoldPermission(sess.Events(session.EventPermissionPreset, session.EventSandboxMode, session.EventApprovalPolicy))
}

// neverSentenceFor exposes the policy statement the model is shown.
func neverSentenceFor() string { return neverSentence }

// escalation is the structured half of a widening request.
type escalation struct {
	Requested string
	Effective string
	Command   string
}

// approvalReason renders the escalation a caller is asking for.
func approvalReason(command, requested, effective string) string {
	return fmt.Sprintf("Retry under %s (currently %s): %s", requested, effective, command)
}

// SetApprovalNotifier installs the callback that tells the page a question is
// waiting. Without it the question is recorded and fails closed on timeout.
func (r *Runner) SetApprovalNotifier(notify func(ApprovalRequest)) {
	r.mu.Lock()
	r.notifyApproval = notify
	r.mu.Unlock()
}

// RequestApprovalForTest asks one approval by hand, for tests and diagnostics.
func (r *Runner) RequestApprovalForTest(sess *session.Session, toolName, callID, reason string) ApprovalOutcome {
	return r.askApproval(context.Background(), sess, toolName, callID, reason, escalation{})
}

// RequestEscalationForTest asks one widening approval with its structured facts,
// so a test can assert the frame a page receives.
func (r *Runner) RequestEscalationForTest(sess *session.Session, toolName, callID, requested, effective, command string) ApprovalOutcome {
	return r.askApproval(context.Background(), sess, toolName, callID,
		approvalReason(command, requested, effective),
		escalation{Requested: requested, Effective: effective, Command: command})
}

// SetApprovalAnswerer installs an in-process decision, used by tests and by a
// deployment that answers approvals itself instead of through the page.
func (r *Runner) SetApprovalAnswerer(answer func(ApprovalRequest) ApprovalOutcome) {
	r.mu.Lock()
	r.answerer = answer
	r.mu.Unlock()
}

// ToolsExecuteForTest exposes the raw outcome of the real dispatch path.
//
// It returns the outcome rather than a summary: an earlier version guessed the
// result from the message text and reported success for a call that had failed for
// an unrelated reason, which is exactly the kind of helper that hides bugs.
func (r *Runner) ToolsExecuteForTest(ctx context.Context, sess *session.Session, name, arguments string) ToolOutcome {
	return r.tools.ExecuteOutcome(ctx, ToolInvocation{
		SessionID: sess.ID(),
		Session:   sess,
		Cwd:       sess.Cwd(),
		Name:      name,
		CallID:    "test-call",
		Arguments: arguments,
	})
}

// ClearApprovalNotifier removes the page hook, so an ask fails closed with no one
// to consult. Tests use it to exercise the no-listener path.
func (r *Runner) ClearApprovalNotifier() {
	r.mu.Lock()
	r.notifyApproval = nil
	r.mu.Unlock()
}

// approvalWindow answers how long one session waits for a decision.
//
// Zero means wait indefinitely, which is DSH's behaviour and the default: a
// question a person has not answered yet is still theirs when they come back.
// A positive window is an opt-in deployment setting; its end is recorded as
// `unavailable`, never as a refusal nobody made.
func (r *Runner) approvalWindow(sessionID string) time.Duration {
	r.mu.Lock()
	defer r.mu.Unlock()
	if window, ok := r.approvalWaitBySession[strings.TrimSpace(sessionID)]; ok {
		return window
	}
	if r.approvalWait < 0 {
		return 0
	}
	return r.approvalWait
}

// ApprovalTimeout answers the configured approval wait policy: the source
// default and the per-session overrides.
func (r *Runner) ApprovalTimeout() ApprovalTimeout {
	r.mu.Lock()
	defer r.mu.Unlock()
	policy := ApprovalTimeout{Default: r.approvalWait, Sessions: map[string]time.Duration{}}
	for id, window := range r.approvalWaitBySession {
		policy.Sessions[id] = window
	}
	return policy
}

// ApplyApprovalTimeout installs a whole policy: the source default and the
// per-session overrides in one step, replaced rather than merged.
func (r *Runner) ApplyApprovalTimeout(policy ApprovalTimeout) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.approvalWait = policy.Default
	r.approvalWaitBySession = map[string]time.Duration{}
	for id, window := range policy.Sessions {
		r.approvalWaitBySession[id] = window
	}
}

// SetApprovalWindow changes the source default window (zero waits indefinitely).
//
// A test shortens it rather than waiting out the production default; a deployment
// that wants an expiry sets it, and pays for it with an unanswered question that
// stops being answerable.
func (r *Runner) SetApprovalWindow(window time.Duration) {
	r.mu.Lock()
	r.approvalWait = window
	r.mu.Unlock()
}

// SetSessionApprovalWindow sets one session's own window, overriding the source
// default for it. Zero means this session waits indefinitely.
func (r *Runner) SetSessionApprovalWindow(sessionID string, window time.Duration) {
	id := strings.TrimSpace(sessionID)
	if id == "" {
		return
	}
	r.mu.Lock()
	if r.approvalWaitBySession == nil {
		r.approvalWaitBySession = map[string]time.Duration{}
	}
	r.approvalWaitBySession[id] = window
	r.mu.Unlock()
}

// ClearSessionApprovalWindow drops one session's override so it follows the
// source default again.
func (r *Runner) ClearSessionApprovalWindow(sessionID string) {
	r.mu.Lock()
	delete(r.approvalWaitBySession, strings.TrimSpace(sessionID))
	r.mu.Unlock()
}

// SetApprovalWithdrawer installs the callback that tells the page a question is
// over, whatever ended it.
//
// A consumer that only learns about questions would keep a card on screen after the
// window expired, and the user would answer a question whose answer is already
// recorded — the button would appear to do nothing.
func (r *Runner) SetApprovalWithdrawer(withdraw func(ApprovalRequest, ApprovalOutcome)) {
	r.mu.Lock()
	r.withdrawApproval = withdraw
	r.mu.Unlock()
}
