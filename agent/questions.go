package agent

import (
	"context"
	"encoding/json"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// Question handling mirrors DSH's two model-facing schemas.
//
// The blocking schema ("legacy", DSH's default) asks and waits: the call does not
// return until the page answers, so the answer *is* the call's result. The timed
// schema ("timed") asks, waits a foreground window, and — when nobody answers
// inside it — returns a pending result and lets the turn continue; the questions
// stay answerable afterwards through `userQuestions/answer`, which records the
// answer as a user message rather than a tool result.
//
// A question is therefore answered by one of two routes, and which one is legal
// depends only on where the call is: while it is in flight the live waterfall
// settles it; once it returned pending, the late-reply RPC does. The registry here
// exists only for the first route — the second one is authorized by the session's
// `userQuestions` projection, folded from the log, so it survives a restart.

// QuestionOption is one choice the user may pick.
type QuestionOption struct {
	Label string `json:"label"`
	// Description explains the tradeoff in one sentence; optional.
	Description string `json:"description,omitempty"`
}

// QuestionItem is one question inside an ask.
type QuestionItem struct {
	// ID is stable for the call and echoed in the answer, so a model that asks
	// several questions at once can tell which answer belongs where.
	ID       string           `json:"id"`
	Question string           `json:"question"`
	Header   string           `json:"header,omitempty"`
	Options  []QuestionOption `json:"options,omitempty"`
	// MultiSelect lets the user pick more than one option.
	MultiSelect bool `json:"multi_select,omitempty"`
}

// QuestionAnswer is one answer: what the user selected, plus anything written
// instead of or in addition to the options.
type QuestionAnswer struct {
	ID       string   `json:"id"`
	Selected []string `json:"selected"`
	Custom   string   `json:"custom,omitempty"`
}

// QuestionAnswerBatch is the whole reply to one ask.
type QuestionAnswerBatch struct {
	Answers []QuestionAnswer `json:"answers"`
}

// QuestionMode selects the model-facing schema, mirroring DSH's tool-ask-user row.
type QuestionMode string

const (
	// QuestionModeBlocking is DSH's default: the call waits for the answer.
	QuestionModeBlocking QuestionMode = "legacy"
	// QuestionModeTimed waits a foreground window, then continues with a pending
	// result and keeps the questions answerable.
	QuestionModeTimed QuestionMode = "timed"
)

// NormalizeQuestionMode reads a configured mode, defaulting to DSH's blocking one.
func NormalizeQuestionMode(mode string) QuestionMode {
	switch QuestionMode(strings.ToLower(strings.TrimSpace(mode))) {
	case QuestionModeTimed:
		return QuestionModeTimed
	default:
		return QuestionModeBlocking
	}
}

// QuestionRequest is one ask that a page is being shown.
type QuestionRequest struct {
	Session string
	CallID  string
	Items   []QuestionItem
	// Timed reports that the frame carries `wait`, which is what lets the page keep
	// a countdown of its own and answer after the window closed.
	Timed bool
}

// QuestionReply is how one ask ended.
type QuestionReply struct {
	// Kind is one of the Question* constants below.
	Kind string
	// Answers carries the batch for QuestionAnswered.
	Answers []QuestionAnswer
}

// The ways one ask can end.
const (
	// QuestionAnswered means the page submitted a batch.
	QuestionAnswered = "answered"
	// QuestionTimedOut means no batch arrived before the foreground window closed.
	// The questions stay answerable through the late-reply RPC.
	QuestionTimedOut = "timed-out"
	// QuestionCancelled means the user closed the panel without answering.
	QuestionCancelled = "cancelled"
	// QuestionAborted means the turn itself was cancelled.
	QuestionAborted = "aborted"
	// QuestionInterrupted means a user message ended the wait before anyone
	// answered. It is a separate word from Cancelled because the person did not
	// decline: the board shows that difference, and a model that reads "cancelled"
	// would take it for a refusal.
	QuestionInterrupted = "interrupted"
)

// Errors the question paths report.
var (
	// ErrQuestionNoPage reports a deployment that cannot show questions: nothing
	// can answer, so the call fails instead of waiting out a window with no one on
	// the other end.
	ErrQuestionNoPage = errorString("ask_user_question needs a page that can show questions")
	// ErrNoSuchQuestion reports a reply for a call this session does not hold.
	ErrNoSuchQuestion = errorString("this question is no longer waiting for an answer")
	// ErrIncompleteAnswers reports a batch that does not name each question once.
	ErrIncompleteAnswers = errorString("the answer batch must name each question exactly once")
)

type errorString string

func (e errorString) Error() string { return string(e) }

// errQuestionHandoff reports that a graceful shutdown took the wait over.
//
// It is deliberately NOT a failure: a tool that turned it into an error result
// would record the question as ended, and the next process could never restore it.
// The tool adapter maps it to ToolOutcome.Handoff instead.
var errQuestionHandoff = errorString("question handed off to the next process")

// qFate is how one wait ended. It is sealed once, under the gate's lock, before the
// waiter is woken; nothing rewrites it afterwards.
type qFate int

const (
	// qFatePending is a wait nothing has ended yet.
	qFatePending qFate = iota
	// qFateAnswered is a wait whose answer was accepted. Its result may not be
	// written yet, which is why the entry stays in the gate until it is.
	qFateAnswered
	// qFateHandoff is a wait a graceful shutdown took over. No result is recorded
	// for it: the next process rebuilds the question from the handoff snapshot.
	qFateHandoff
	// qFateCancelled is a wait the person (or its window) ended.
	qFateCancelled
	// qFateInterrupted is a wait a user message ended. It is not a cancel: the
	// person did not decline, they said something else first, and the board shows
	// the difference after a reload.
	qFateInterrupted
)

// pendingQuestion is one ask in flight.
//
// Its fate is immutable once sealed. A caller that needs to ask the same question
// again after a handoff builds a NEW one; reviving a sealed wait would close its
// done channel twice and race a reader that has already left.
type pendingQuestion struct {
	session string
	callID  string
	// deadline is the host-clock instant the wait expires, or the zero time for a
	// wait with no host deadline (the blocking schema, and the timed one's -1).
	deadline time.Time
	// done closes exactly once, when the fate is sealed. It is the only wake-up a
	// waiter has.
	done chan struct{}
	// claims counts the answer UIs currently holding this wait. DSH stops the host
	// clock while one is attached: the page owns the countdown, and expiring a
	// question under the reader's eyes would answer a decision they are still
	// making.
	claims int
	timer  *time.Timer

	// sealed is set in the same critical section that writes fate and closes done.
	// A second attempt is a no-op, which is what makes sealing idempotent.
	sealed bool
	fate   qFate
	reply  QuestionReply
	err    error
}

// questionGate carries asks in flight between a tool call and the answer route.
//
// Two tables, and the move between them is one-way:
//
//	pending  -> a wait no answer has reached; a settle can still land.
//	inFlight -> an answer was accepted and its result is not written yet.
//
// inFlight is what lets a graceful shutdown wait for an accepted answer instead of
// losing it: an entry leaves that table only when the turn confirms the append.
type questionGate struct {
	mu       sync.Mutex
	pending  map[string]*pendingQuestion
	inFlight map[string]*pendingQuestion
	// handoff reports that a graceful shutdown has claimed the gate. While it is
	// set no new settle is accepted: the answers already inside are the only ones
	// that can still land.
	handoff bool
}

func newQuestionGate() *questionGate {
	return &questionGate{
		pending:  map[string]*pendingQuestion{},
		inFlight: map[string]*pendingQuestion{},
	}
}

// questionKey identifies one ask. The session is part of the key because call ids
// are unique only within a session.
func questionKey(sessionID, callID string) string {
	return sessionID + "\x00" + callID
}

// ask registers one wait and arms its host deadline.
func (g *questionGate) ask(sessionID, callID string, timeout time.Duration) *pendingQuestion {
	q := &pendingQuestion{
		session: strings.TrimSpace(sessionID),
		callID:  strings.TrimSpace(callID),
		done:    make(chan struct{}),
	}
	if timeout >= 0 {
		q.deadline = time.Now().Add(timeout)
	}
	g.mu.Lock()
	g.pending[questionKey(q.session, q.callID)] = q
	g.armLocked(q)
	g.mu.Unlock()
	return q
}

// armLocked installs the host deadline, unless an answer UI holds the wait.
func (g *questionGate) armLocked(q *pendingQuestion) {
	if q == nil || q.sealed || q.timer != nil || q.claims > 0 || q.deadline.IsZero() {
		return
	}
	key := questionKey(q.session, q.callID)
	q.timer = time.AfterFunc(time.Until(q.deadline), func() {
		g.settle(key, QuestionReply{Kind: QuestionTimedOut})
	})
}

// disarmLocked stops the host deadline. A nil timer is a no-op.
func (g *questionGate) disarmLocked(q *pendingQuestion) {
	if q == nil || q.timer == nil {
		return
	}
	q.timer.Stop()
	q.timer = nil
}

// sealLocked fixes one wait's fate and wakes its waiter.
//
// It is the ONLY place that closes done, and it is idempotent: a second call is a
// no-op rather than a double close. Callers must hold g.mu.
func (g *questionGate) sealLocked(q *pendingQuestion, fate qFate, reply QuestionReply, err error) bool {
	if q == nil || q.sealed {
		return false
	}
	q.sealed = true
	q.fate = fate
	q.reply = reply
	q.err = err
	g.disarmLocked(q)
	close(q.done)
	return true
}

// settle ends one wait with a reply, reporting whether one was waiting.
//
// An accepted answer moves to inFlight instead of being forgotten: the result it
// produces is still owed, and a shutdown that could not see it would drop the
// answer.
func (g *questionGate) settle(key string, reply QuestionReply) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.handoff {
		return false
	}
	q, ok := g.pending[key]
	if !ok {
		return false
	}
	if !g.sealLocked(q, qFateAnswered, reply, nil) {
		return false
	}
	delete(g.pending, key)
	g.inFlight[key] = q
	return true
}

// confirmResult forgets an accepted answer whose result is on disk.
func (g *questionGate) confirmResult(key string) {
	g.mu.Lock()
	delete(g.inFlight, key)
	g.mu.Unlock()
}

// interrupt ends one wait because a user message arrived.
//
// It reports whether this call won the arbitration. The comparison with settle and
// drop happens under the same lock, so exactly one of "answered", "cancelled" and
// "interrupted" can be sealed for one call — which is what keeps the log and the
// card from disagreeing.
func (g *questionGate) interrupt(key string) (*pendingQuestion, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	q, ok := g.pending[key]
	if !ok {
		return nil, false
	}
	if !g.sealLocked(q, qFateInterrupted, QuestionReply{Kind: QuestionInterrupted}, nil) {
		return nil, false
	}
	delete(g.pending, key)
	return q, true
}

// drop forgets one wait without answering it.
func (g *questionGate) drop(key string) {
	g.mu.Lock()
	if q, ok := g.pending[key]; ok {
		if g.sealLocked(q, qFateCancelled, QuestionReply{Kind: QuestionCancelled}, nil) {
			delete(g.pending, key)
		}
	}
	g.mu.Unlock()
}

// attach parks one answer UI on the wait.
//
// The returned release must be called when the UI goes away; it re-arms the host
// clock with what is left of the original window, so a page that closes without
// answering does not extend the wait.
func (g *questionGate) attach(key string) (time.Duration, <-chan struct{}, func(), bool) {
	g.mu.Lock()
	q, ok := g.pending[key]
	if !ok || q.sealed {
		g.mu.Unlock()
		return 0, nil, nil, false
	}
	remaining := time.Duration(0)
	if !q.deadline.IsZero() {
		remaining = time.Until(q.deadline)
		if remaining < 0 {
			remaining = 0
		}
	}
	q.claims++
	g.disarmLocked(q)
	done := q.done
	g.mu.Unlock()
	release := func() {
		g.mu.Lock()
		defer g.mu.Unlock()
		if q.claims > 0 {
			q.claims--
		}
		g.armLocked(q)
	}
	return remaining, done, release, true
}

// pendingQuestionFor reports one ask in flight, for tests and diagnostics.
func (g *questionGate) pendingQuestionFor(sessionID, callID string) (time.Duration, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	q, ok := g.pending[questionKey(sessionID, callID)]
	if !ok || q.sealed {
		return 0, false
	}
	if q.deadline.IsZero() {
		return -1, true
	}
	return time.Until(q.deadline), true
}

// RestoreWaitingQuestions puts a handed-off session back into its wait.
//
// A restored question is a NEW pendingQuestion, never a revived one: the previous
// process sealed its own and dropped it, and its done channel must not be closed
// twice. Nothing is executed here -- no turn is started and no tool runs -- so the
// model stays exactly where it stopped until the answer arrives.
func (r *Runner) RestoreWaitingQuestions(sess *session.Session, callIDs []string) error {
	if r == nil {
		return errQuestionHandoff
	}
	if sess == nil {
		return ErrNoSuchQuestion
	}
	sessionID := sess.ID()
	questions := questionItemsFromLog(sess.Events(session.EventToolCall))
	for _, callID := range callIDs {
		callID = strings.TrimSpace(callID)
		if callID == "" {
			continue
		}
		items := questions[callID]
		if len(items) == 0 {
			// Without the recorded items there is nothing to show, and a card with no
			// question would be worse than none: the person would be asked to answer
			// they cannot read.
			r.logf("session %s: question %s has no recorded items to restore", sessionID, callID)
			continue
		}
		// Re-register the wait first, then publish: a page that answered the instant
		// the card appeared must find a wait to land in.
		wait := r.questions.ask(sessionID, callID, -1)
		if r.notifyQuestion != nil {
			go r.notifyQuestion(QuestionRequest{Session: sessionID, CallID: callID, Items: items})
		}
		// Something must be reading the wait, or the answer lands nowhere: the
		// goroutine that waited before is gone with the previous process. It runs in
		// the background so a boot is never blocked on a person answering.
		go r.resumeHandedOffQuestion(sess, wait, callID)
	}
	return nil
}

// resumeHandedOffQuestion waits for the answer to a restored question and lets the
// model continue from exactly the step that stopped.
//
// It rebuilds the turn/step and the committed calls from the log instead of taking
// them from a caller: the log is the only record of where the previous process
// stopped, and an in-memory copy would be a second source of truth.
func (r *Runner) resumeHandedOffQuestion(sess *session.Session, wait *pendingQuestion, callID string) {
	<-wait.done
	if wait.fate != qFateAnswered {
		// The restored wait was sealed again (a second shutdown, or a cancel). The
		// session stays parked, which is what the handoff record describes.
		return
	}
	turn, step, ok := openStepOf(sess.Events(session.EventTurnStart, session.EventTurnEnd, session.EventStepStart, session.EventStepEnd))
	if !ok {
		r.logf("session %s: question %s answered with no open step to resume", sess.ID(), callID)
		return
	}
	call, found := pendingCallOf(sess.Events(session.EventToolCall), turn, step, callID)
	if !found {
		r.logf("session %s: question %s has no recorded tool call", sess.ID(), callID)
		return
	}
	r.appendToolResult(sess, turn, step, call, ToolOutcome{Text: QuestionAnswerText(wait.reply)})
	// The rest of the batch still needs an answer before the model can be asked
	// again: a request carries the whole step, and a gap makes it invalid.
	calls, err := pendingCallsOf(sess.Events(session.EventToolCall), turn, step)
	if err != nil {
		r.logf("session %s: rebuild step calls: %v", sess.ID(), err)
		return
	}
	blocks := make([]llm.ContentBlock, 0, len(calls))
	for _, call := range calls {
		blocks = append(blocks, call.block)
	}
	recovery := newStepToolRecovery(blocks)
	for _, call := range calls {
		recovery.markStarted(call.block.ID, call.seq)
	}
	if err := r.settleToolRecovery(sess, turn, step, recovery); err != nil {
		r.logf("session %s: could not settle tool calls after question handoff: %v", sess.ID(), err)
		return
	}
	r.endStep(sess, turn, step)
	// Continue the turn the handoff left open: the model sees the answer it was
	// waiting for, and nothing else in the history changed.
	//
	// It goes through Start rather than run so the resumed turn is registered like
	// any other: Busy reports it, a shutdown can pause or terminate it, and Close
	// can cancel it. Driving run directly would leave a turn nothing could stop.
	if !r.Start(context.Background(), PromptRequest{Session: sess, Continuation: true}) {
		r.logf("session %s: the resumed turn did not start", sess.ID())
	}
}

// openStepOf reports the turn and step the log leaves open, if any.
func openStepOf(events []session.Event) (turn, step int, ok bool) {
	turn, step = -1, -1
	for _, event := range events {
		switch event.Type {
		case session.EventTurnStart:
			turn, step = -1, -1
			var data struct {
				Turn int `json:"turn"`
			}
			if json.Unmarshal(event.Data, &data) == nil {
				turn = data.Turn
			}
		case session.EventTurnEnd:
			turn, step = -1, -1
		case session.EventStepStart:
			var data struct {
				Step int `json:"step"`
			}
			if json.Unmarshal(event.Data, &data) == nil {
				step = data.Step
			}
		case session.EventStepEnd:
			step = -1
		}
	}
	return turn, step, turn >= 0 && step >= 0
}

// pendingCallOf rebuilds one committed call from the log.
func pendingCallOf(events []session.Event, turn, step int, callID string) (pendingCall, bool) {
	for _, call := range committedCalls(events, turn, step) {
		if call.block.ID == callID {
			return call, true
		}
	}
	return pendingCall{}, false
}

// pendingCallsOf rebuilds every call committed by one step, in model order.
func pendingCallsOf(events []session.Event, turn, step int) ([]pendingCall, error) {
	return committedCalls(events, turn, step), nil
}

// committedCalls reads one step's tool calls back out of the log.
//
// The tool/call event carries the id, name and arguments the model wrote, which is
// everything a pendingCall needs to append a result for it.
func committedCalls(events []session.Event, turn, step int) []pendingCall {
	var calls []pendingCall
	for _, event := range events {
		if event.Type != session.EventToolCall {
			continue
		}
		var call struct {
			Turn      int    `json:"turn"`
			Step      int    `json:"step"`
			CallID    string `json:"callId"`
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		}
		if json.Unmarshal(event.Data, &call) != nil {
			continue
		}
		if call.Turn != turn || call.Step != step || call.CallID == "" {
			continue
		}
		calls = append(calls, pendingCall{
			block: llm.ContentBlock{
				Type: "tool-call", ID: call.CallID, Name: call.Name, Arguments: call.Arguments,
			},
			seq: event.Seq,
		})
	}
	return calls
}

// questionItemsFromLog recovers each ask's questions from the session's own log.
//
// The tool/call event records the arguments the model wrote, which is the same text
// the original card showed. Restoring from the log -- rather than carrying the items
// in the handoff record -- keeps one authority for what was asked.
func questionItemsFromLog(events []session.Event) map[string][]QuestionItem {
	out := map[string][]QuestionItem{}
	for _, event := range events {
		if event.Type != session.EventToolCall {
			continue
		}
		var call struct {
			CallID    string `json:"callId"`
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		}
		if json.Unmarshal(event.Data, &call) != nil || call.Name != askUserQuestionToolName || call.CallID == "" {
			continue
		}
		var args map[string]any
		if json.Unmarshal([]byte(call.Arguments), &args) != nil {
			continue
		}
		items, err := decodeQuestions(args)
		if err != nil {
			continue
		}
		out[call.CallID] = items
	}
	return out
}

// QuestionHandoff is one ask a graceful shutdown left for the next process.
type QuestionHandoff struct {
	Session string
	CallID  string
}

// beginHandoff claims the gate for a graceful shutdown and splits the asks in two.
//
//   - accepted lists answers that already landed: their results are still owed, so
//     they are NOT closed here. The caller waits for each to be confirmed.
//   - waiting lists asks nobody answered: they are sealed as handoffs, which wakes
//     their waiter on the handoff path without withdrawing the card.
//
// Everything happens in one critical section with settle, so an answer either lands
// before this call and appears in accepted, or is refused afterwards. There is no
// interleaving in between.
func (g *questionGate) beginHandoff() (accepted, waiting []QuestionHandoff) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.handoff = true
	for _, q := range g.inFlight {
		accepted = append(accepted, QuestionHandoff{Session: q.session, CallID: q.callID})
	}
	for key, q := range g.pending {
		if g.sealLocked(q, qFateHandoff, QuestionReply{}, nil) {
			delete(g.pending, key)
			waiting = append(waiting, QuestionHandoff{Session: q.session, CallID: q.callID})
		}
	}
	sort.Slice(accepted, func(i, j int) bool {
		if accepted[i].Session != accepted[j].Session {
			return accepted[i].Session < accepted[j].Session
		}
		return accepted[i].CallID < accepted[j].CallID
	})
	sort.Slice(waiting, func(i, j int) bool {
		if waiting[i].Session != waiting[j].Session {
			return waiting[i].Session < waiting[j].Session
		}
		return waiting[i].CallID < waiting[j].CallID
	})
	return accepted, waiting
}

// endHandoff gives the gate back when the shutdown could not complete.
//
// It re-opens settle for the asks still pending. It deliberately does NOT revive a
// sealed wait: a rebuilt question is a new pendingQuestion, created by the caller.
func (g *questionGate) endHandoff() {
	g.mu.Lock()
	g.handoff = false
	g.mu.Unlock()
}

// inFlightCount reports how many accepted answers are still waiting for their
// result, for the shutdown barrier.
func (g *questionGate) inFlightCount() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return len(g.inFlight)
}

// askQuestion runs one ask to its reply.
//
// The wait is owned here, not in the notifier: a notifier that blocked would leave
// the answer with nothing reading it, and the call would wait out a window the page
// never saw.
func (r *Runner) askQuestion(sess *session.Session, callID string, items []QuestionItem, timed bool, timeout time.Duration) (QuestionReply, error) {
	if r == nil || sess == nil || strings.TrimSpace(callID) == "" {
		return QuestionReply{}, ErrNoSuchQuestion
	}
	sessionID := sess.ID()
	key := questionKey(sessionID, callID)
	q := r.questions.ask(sessionID, callID, timeout)
	request := QuestionRequest{Session: sessionID, CallID: callID, Items: items, Timed: timed}
	if r.notifyQuestion == nil {
		// Nothing can show the question, so waiting would only hide the failure
		// until the window ran out.
		r.questions.drop(key)
		return QuestionReply{}, ErrQuestionNoPage
	}
	go r.notifyQuestion(request)
	// The wait ends on an answer, a cancel, a handoff, or a user message. The last
	// one is the only branch that needs the gate to arbitrate mid-wait, so the
	// channel is read here rather than after the fact.
	steer, already := r.registerYieldWait(sess)
	if already {
		// The message was queued before this wait existed. Yield now instead of
		// blocking for a signal that already fired.
		if r.interruptQuestion(sess, key, callID) {
			r.withdrawQuestion(request, QuestionReply{Kind: QuestionInterrupted})
			return QuestionReply{Kind: QuestionInterrupted}, nil
		}
	}
	if steer != nil {
		select {
		case <-q.done:
		case <-steer:
			if r.interruptQuestion(sess, key, callID) {
				if r.withdrawQuestion != nil {
					r.withdrawQuestion(request, QuestionReply{Kind: QuestionInterrupted})
				}
				return QuestionReply{Kind: QuestionInterrupted}, nil
			}
			// The arbitration went to an answer or a cancel: fall through to the
			// normal read, which is where that outcome is already waiting.
			<-q.done
		}
	} else {
		<-q.done
	}
	// The fate is sealed before done closes, so this read is ordered without a lock
	// and cannot see a half-written answer.
	switch q.fate {
	case qFateAnswered:
		// Whatever ended the wait, the question is over for the page: withdrawing it
		// is what keeps a card from offering an answer that can no longer take
		// effect.
		if r.withdrawQuestion != nil {
			r.withdrawQuestion(request, q.reply)
		}
		return q.reply, nil
	case qFateHandoff:
		// Deliberately no withdraw: the next process publishes the question again
		// from the handoff snapshot, and a cancel here would take the card away from
		// a person who is still being asked.
		return QuestionReply{}, errQuestionHandoff
	case qFateInterrupted:
		if r.withdrawQuestion != nil {
			r.withdrawQuestion(request, q.reply)
		}
		return q.reply, nil
	default:
		if r.withdrawQuestion != nil {
			r.withdrawQuestion(request, q.reply)
		}
		if q.err != nil {
			return QuestionReply{}, q.err
		}
		return q.reply, nil
	}
}

// interruptQuestion ends one wait because a user message arrived, and records it.
//
// The order is: arbitrate, then record. A call that lost the arbitration has already
// been answered or cancelled, so nothing is written and nothing is claimed — the
// answer that won keeps its result. A call that won is interrupted from this moment;
// the event is the record of that, and a write that fails cannot undo it, which is
// why the caller still yields.
//
// The reverse order would be worse: recording first would let an answer land between
// the write and the arbitration, leaving a log that says "interrupted" about a call
// the person actually answered.
func (r *Runner) interruptQuestion(sess *session.Session, key, callID string) bool {
	if r == nil || sess == nil {
		return false
	}
	if _, won := r.questions.interrupt(key); !won {
		return false
	}
	// The wait is sealed, so the person can no longer answer this call: the card
	// must say so even if the next write fails.
	if err := r.recordInterrupt(sess, callID, "steer"); err != nil {
		r.logf("session %s: question %s interrupted but not recorded: %v", sess.ID(), callID, err)
	}
	return true
}

// SettleQuestion ends one in-flight ask with the reply its waterfall produced.
//
// It reports whether a wait was still open, which is how the caller tells "settled
// now" from "already gone" — DSH's `$events/result` treats both as success, and a
// caller that needs to know must read the result.
func (r *Runner) SettleQuestion(sessionID, callID string, reply QuestionReply) bool {
	if r == nil {
		return false
	}
	return r.questions.settle(questionKey(sessionID, callID), reply)
}

// AttachQuestionWait parks one answer UI on the wait and reports what is left of
// its window.
//
// ok is false when nothing is waiting: DSH's `userQuestions/attachWait` yields no
// frames for a question that already returned.
func (r *Runner) AttachQuestionWait(sessionID, callID string) (remaining time.Duration, done <-chan struct{}, release func(), ok bool) {
	if r == nil {
		return 0, nil, nil, false
	}
	return r.questions.attach(questionKey(sessionID, callID))
}

// SetQuestionNotifier installs the callback that shows a question to the page.
// Without it every ask fails closed instead of waiting for nobody.
func (r *Runner) SetQuestionNotifier(notify func(QuestionRequest)) {
	r.mu.Lock()
	r.notifyQuestion = notify
	r.mu.Unlock()
}

// SetQuestionWithdrawer installs the callback that tells the page a question is
// no longer waiting.
func (r *Runner) SetQuestionWithdrawer(withdraw func(QuestionRequest, QuestionReply)) {
	r.mu.Lock()
	r.withdrawQuestion = withdraw
	r.mu.Unlock()
}

// ValidateQuestionAnswerBatch checks the batch names each question of the ask once.
//
// A batch that repeats a question, or misses one, would leave the model unable to
// tell which answer belongs where, so it is refused instead of forwarded.
func ValidateQuestionAnswerBatch(questionIDs []string, batch QuestionAnswerBatch) error {
	if len(batch.Answers) != len(questionIDs) {
		return ErrIncompleteAnswers
	}
	seen := make(map[string]bool, len(batch.Answers))
	for _, answer := range batch.Answers {
		if seen[answer.ID] {
			return ErrIncompleteAnswers
		}
		seen[answer.ID] = true
	}
	for _, id := range questionIDs {
		if !seen[id] {
			return ErrIncompleteAnswers
		}
	}
	return nil
}

// QuestionAnswerText renders one answer batch the way the model reads it, matching
// DSH's tool result byte for byte.
func QuestionAnswerText(reply QuestionReply) string {
	answers := make([]map[string]any, 0, len(reply.Answers))
	for _, answer := range reply.Answers {
		selected := answer.Selected
		if selected == nil {
			// An empty selection is a real answer (the user skipped), and the model
			// must read it as an empty array rather than a missing field.
			selected = []string{}
		}
		entry := map[string]any{"id": answer.ID, "selected": selected}
		if answer.Custom != "" {
			entry["custom"] = answer.Custom
		}
		answers = append(answers, entry)
	}
	encoded, err := json.Marshal(map[string]any{"answers": answers})
	if err != nil {
		return `{"answers":[]}`
	}
	return string(encoded)
}

// PendingQuestionText renders the result DSH's timed schema returns when the
// foreground wait expired, including the notice the model is meant to read.
func PendingQuestionText(callID string) string {
	encoded, err := json.Marshal(map[string]any{
		"pending": true,
		"callId":  callID,
		"message": PendingQuestionNotice,
	})
	if err != nil {
		return `{"pending":true,"callId":"","message":""}`
	}
	return string(encoded)
}

// PendingQuestionNotice is DSH's wording for what a pending result means. It is a
// field of the result rather than prose beside it because the model reads the whole
// result as one JSON object.
const PendingQuestionNotice = "No answer batch arrived before the timeout. This is pending, not a skipped answer. " +
	"Continue useful independent work. The user can still answer; their reply will be a user message " +
	"identified as answer_to_pending_question with this callId and the original questions. " +
	"Do not treat this as permission."

// QuestionItemsWire renders questions in the page's vocabulary.
//
// The model spells the multi-select flag `multi_select`; every frame the page reads
// spells it `multiSelect`. The conversion lives here so the waterfall and the
// projection cannot drift apart on it.
func QuestionItemsWire(items []QuestionItem) []any {
	wire := make([]any, 0, len(items))
	for _, item := range items {
		entry := map[string]any{"id": item.ID, "question": item.Question}
		if item.Header != "" {
			entry["header"] = item.Header
		}
		if len(item.Options) > 0 {
			options := make([]any, 0, len(item.Options))
			for _, option := range item.Options {
				rendered := map[string]any{"label": option.Label}
				if option.Description != "" {
					rendered["description"] = option.Description
				}
				options = append(options, rendered)
			}
			entry["options"] = options
		}
		if item.MultiSelect {
			entry["multiSelect"] = true
		}
		wire = append(wire, entry)
	}
	return wire
}

// QuestionAnswerBatchOf reads one wire answer batch.
//
// The shape is the page's, and an empty selection is meaningful: it is how the page
// says the user skipped a question, which the model must read as an empty array
// rather than a missing field.
func QuestionAnswerBatchOf(raw json.RawMessage) (QuestionAnswerBatch, error) {
	var payload struct {
		Answers []struct {
			ID       string   `json:"id"`
			Selected []string `json:"selected"`
			Custom   string   `json:"custom"`
		} `json:"answers"`
	}
	if err := json.Unmarshal(raw, &payload); err != nil {
		return QuestionAnswerBatch{}, err
	}
	batch := QuestionAnswerBatch{Answers: make([]QuestionAnswer, 0, len(payload.Answers))}
	for _, answer := range payload.Answers {
		selected := answer.Selected
		if selected == nil {
			selected = []string{}
		}
		batch.Answers = append(batch.Answers, QuestionAnswer{
			ID: strings.TrimSpace(answer.ID), Selected: selected, Custom: answer.Custom,
		})
	}
	return batch, nil
}

// PendingQuestionWait reports one ask in flight, for diagnostics and for tests that
// must not depend on timing. The duration is what is left of the host window, or -1
// for a wait with no host deadline.
func (r *Runner) PendingQuestionWait(sessionID, callID string) (time.Duration, bool) {
	if r == nil {
		return 0, false
	}
	return r.questions.pendingQuestionFor(sessionID, callID)
}
