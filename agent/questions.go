package agent

import (
	"encoding/json"
	"strings"
	"sync"
	"time"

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

// pendingQuestion is one ask in flight.
type pendingQuestion struct {
	session string
	callID  string
	// deadline is the host-clock instant the wait expires, or the zero time for a
	// wait with no host deadline (the blocking schema, and the timed one's -1).
	deadline time.Time
	reply    chan QuestionReply
	// done closes when the ask ends, which is what releases an attached page.
	done chan struct{}
	// claims counts the answer UIs currently holding this wait. DSH stops the host
	// clock while one is attached: the page owns the countdown, and expiring a
	// question under the reader's eyes would answer a decision they are still
	// making.
	claims  int
	timer   *time.Timer
	settled bool
}

// questionGate carries asks in flight between a tool call and the answer route.
type questionGate struct {
	mu      sync.Mutex
	pending map[string]*pendingQuestion
}

func newQuestionGate() *questionGate {
	return &questionGate{pending: map[string]*pendingQuestion{}}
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
		reply:   make(chan QuestionReply, 1),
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
	if q == nil || q.settled || q.timer != nil || q.claims > 0 || q.deadline.IsZero() {
		return
	}
	key := questionKey(q.session, q.callID)
	q.timer = time.AfterFunc(time.Until(q.deadline), func() {
		g.settle(key, QuestionReply{Kind: QuestionTimedOut})
	})
}

func (g *questionGate) disarmLocked(q *pendingQuestion) {
	if q.timer == nil {
		return
	}
	q.timer.Stop()
	q.timer = nil
}

// settle ends one wait with a reply, reporting whether one was waiting.
func (g *questionGate) settle(key string, reply QuestionReply) bool {
	g.mu.Lock()
	q, ok := g.pending[key]
	if !ok || q.settled {
		g.mu.Unlock()
		return false
	}
	q.settled = true
	g.disarmLocked(q)
	delete(g.pending, key)
	close(q.done)
	g.mu.Unlock()
	q.reply <- reply
	return true
}

// drop forgets one wait without answering it.
func (g *questionGate) drop(key string) {
	g.mu.Lock()
	if q, ok := g.pending[key]; ok && !q.settled {
		q.settled = true
		g.disarmLocked(q)
		delete(g.pending, key)
		close(q.done)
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
	if !ok || q.settled {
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
	if !ok || q.settled {
		return 0, false
	}
	if q.deadline.IsZero() {
		return -1, true
	}
	return time.Until(q.deadline), true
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
	reply := <-q.reply
	// Whatever ended the wait, the question is over for the page: withdrawing it is
	// what keeps a card from offering an answer that can no longer take effect.
	if r.withdrawQuestion != nil {
		r.withdrawQuestion(request, reply)
	}
	return reply, nil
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
