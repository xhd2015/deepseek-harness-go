package api

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"sync"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/mux"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// Questions are answered by one of two routes, and which one is legal depends only
// on where the call is.
//
// While the call is in flight, the live waterfall (`user-questions/request`) settles
// it and the batch becomes the call's result — that is DSH's blocking schema, and
// the same frame is what a timed schema's foreground window answers through.
//
// Once the call returned pending, the result is already recorded, so a late answer
// cannot be a tool result: it becomes a user message that continues the turn, and
// `userQuestions/answer` is the only route. That route is authorized by the
// session's `userQuestions` projection, folded from the log, so it survives a
// restart — and answering a call the projection no longer lists is a no-op that
// reports false, exactly as DSH does.

// questionFrames maps a published question waterfall to the call it asks about.
//
// The waterfall id correlates the frame with its answer; the call id names the ask
// on the session. The mapping is explicit because the answer arrives keyed by the
// waterfall id only.
type questionFrames struct {
	mu      sync.Mutex
	byEvent map[string]questionFrame
}

// questionFrame is what one published question waterfall asks about.
type questionFrame struct {
	sessionID string
	callID    string
}

func newQuestionFrames() *questionFrames {
	return &questionFrames{byEvent: map[string]questionFrame{}}
}

func (f *questionFrames) track(eventID, sessionID, callID string) {
	f.mu.Lock()
	f.byEvent[eventID] = questionFrame{sessionID: sessionID, callID: callID}
	f.mu.Unlock()
}

// take consumes the mapping and reports the call it named.
func (f *questionFrames) take(eventID string) (questionFrame, bool) {
	f.mu.Lock()
	entry, ok := f.byEvent[eventID]
	if ok {
		delete(f.byEvent, eventID)
	}
	f.mu.Unlock()
	return entry, ok
}

// takeByCall consumes the frame one call published, if it is still mapped.
func (f *questionFrames) takeByCall(sessionID, callID string) (string, bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	for eventID, entry := range f.byEvent {
		if entry.sessionID != sessionID || entry.callID != callID {
			continue
		}
		delete(f.byEvent, eventID)
		return eventID, true
	}
	return "", false
}

// PublishQuestion shows one question to the page.
//
// It publishes and returns: the wait belongs to the tool call, which is blocked on
// the runner's question gate. Waiting here as well is what once made an answer
// arrive with nothing reading it.
func (s *Service) PublishQuestion(request agent.QuestionRequest) {
	payload := map[string]any{"questions": agent.QuestionItemsWire(request.Items)}
	if request.Timed {
		// The `wait` field is what tells the page the question has a foreground
		// window, which is also the field the projection's fold and a client's
		// identity check key on.
		payload["wait"] = map[string]any{"callId": request.CallID, "timed": true}
	}
	eventID, err := s.publishWaterfall("user-questions/request", request.Session, payload)
	if err != nil {
		s.logf("publish question: %v", err)
		return
	}
	s.questionFrames.track(eventID, request.Session, request.CallID)
}

// WithdrawQuestion tells the page an ask is no longer waiting.
//
// Whatever ended the wait — an answer, the window, a cancelled turn — the frame must
// stop being answerable, or a card would keep offering a button whose decision can
// no longer take effect. The waterfall registration is dropped with it, so a late
// `$events/result` for this frame is the idempotent no-op DSH defines it as.
func (s *Service) WithdrawQuestion(request agent.QuestionRequest, _ agent.QuestionReply) {
	eventID, ok := s.questionFrames.takeByCall(request.Session, request.CallID)
	if !ok {
		return
	}
	s.waterfalls.cancel(eventID)
}

// settleQuestionFrame routes one waterfall answer into the ask it belongs to.
//
// It reports whether the frame named a question. A frame whose call is already gone
// still reports true: DSH's `$events/result` is idempotent for a settled or
// superseded delivery, and a client that cannot tell "settled now" from "already
// settled" must read the projection rather than the reply.
func (s *Service) settleQuestionFrame(eventID string, value json.RawMessage) bool {
	frame, ok := s.questionFrames.take(eventID)
	if !ok {
		return false
	}
	batch, err := agent.QuestionAnswerBatchOf(value)
	if err != nil {
		s.logf("question %s: unreadable answer: %v", frame.callID, err)
		return true
	}
	if s.cfg.Runner != nil {
		s.cfg.Runner.SettleQuestion(frame.sessionID, frame.callID, agent.QuestionReply{
			Kind:    agent.QuestionAnswered,
			Answers: batch.Answers,
		})
	}
	s.waterfalls.cancel(eventID)
	return true
}

// rejectQuestionFrame routes one waterfall rejection into the ask it belongs to.
//
// The rejection code is the only thing that distinguishes the three ways a page can
// decline, and they land differently: only a local countdown expiring turns into the
// pending result that keeps the question answerable.
func (s *Service) rejectQuestionFrame(eventID string, rejection *remoteEventRejection) bool {
	frame, ok := s.questionFrames.take(eventID)
	if !ok {
		return false
	}
	kind := agent.QuestionAborted
	code := ""
	if rejection != nil {
		code = strings.TrimSpace(rejection.Code)
	}
	switch code {
	case "ASK_TIMED_OUT":
		kind = agent.QuestionTimedOut
	case "ASK_CANCELLED":
		kind = agent.QuestionCancelled
	}
	if s.cfg.Runner != nil {
		s.cfg.Runner.SettleQuestion(frame.sessionID, frame.callID, agent.QuestionReply{Kind: kind})
	}
	s.waterfalls.cancel(eventID)
	return true
}

// attachWait serves `userQuestions/attachWait`'s stream.
//
// The stream carries the remaining window once and then ends when the ask does,
// which is what lets one answer UI hold the wait: while a stream is attached the
// host clock is paused, so a question the reader is looking at cannot expire under
// them. A call that already returned yields no frame at all, exactly as DSH's
// generator ends without one.
func (s *Service) attachWait(payload json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
		// Session is the older spelling for the same value.
		Session string `json:"session"`
		CallID  string `json:"callId"`
	}
	if err := decodeEitherShape(payload, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	sessionID := strings.TrimSpace(request.SessionID)
	if sessionID == "" {
		sessionID = strings.TrimSpace(request.Session)
	}
	callID := strings.TrimSpace(request.CallID)
	if sessionID == "" || callID == "" {
		return nil, fail(CodeBadRequest, "sessionId and callId are required")
	}
	return &questionWait{
		runner:    s.cfg.Runner,
		sessionID: sessionID,
		callID:    callID,
	}, nil
}

// questionWait is one `attachWait` stream: one remaining-window frame, then silence
// until the ask ends.
type questionWait struct {
	runner    *agent.Runner
	sessionID string
	callID    string
	// done and release are installed on the first Next, once the ask is known to be
	// in flight; a call that already returned ends the stream with no frame.
	started bool
	sent    bool
	frame   []byte
	done    <-chan struct{}
	release func()
}

// Next yields the remaining window once, then ends with the ask.
func (w *questionWait) Next(ctx context.Context) ([]byte, error) {
	if !w.started {
		w.started = true
		if w.runner == nil {
			return nil, io.EOF
		}
		remaining, done, release, ok := w.runner.AttachQuestionWait(w.sessionID, w.callID)
		if !ok {
			return nil, io.EOF
		}
		w.done, w.release = done, release
		frame, err := encodeValue(map[string]any{"remainingMs": remaining.Milliseconds()})
		if err != nil {
			w.Close()
			return nil, err
		}
		w.frame = frame
	}
	if !w.sent {
		w.sent = true
		return w.frame, nil
	}
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-w.done:
		return nil, io.EOF
	}
}

// Close releases the claim the stream held.
func (w *questionWait) Close() {
	if w.release != nil {
		w.release()
		w.release = nil
	}
}

// answerQuestion answers a question whose call already returned.
//
// It reports false when the session's projection does not list the call as
// answerable — the call never asked under the timed schema, the window closed and it
// was answered elsewhere, or it was cancelled. False rather than an error because
// that is what DSH returns, and a caller that keeps a card open must be able to tell
// "not answerable" from "the request failed".
func (s *Service) answerQuestion(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
		// Session is the older spelling for the same value.
		Session string `json:"session"`
		CallID  string `json:"callId"`
		Answer  struct {
			Answers []struct {
				ID       string   `json:"id"`
				Selected []string `json:"selected"`
				Custom   string   `json:"custom"`
			} `json:"answers"`
		} `json:"answer"`
	}
	if err := decodeEitherShape(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	sessionID := strings.TrimSpace(request.SessionID)
	if sessionID == "" {
		sessionID = strings.TrimSpace(request.Session)
	}
	callID := strings.TrimSpace(request.CallID)
	if sessionID == "" {
		return nil, fail(CodeBadRequest, "sessionId is required")
	}
	if callID == "" {
		return nil, fail(CodeBadRequest, "callId is required")
	}

	batch := agent.QuestionAnswerBatch{Answers: make([]agent.QuestionAnswer, 0, len(request.Answer.Answers))}
	for _, answer := range request.Answer.Answers {
		selected := answer.Selected
		if selected == nil {
			// An empty selection is a real answer (the user skipped), and the model
			// must read it as an empty array rather than as a missing field.
			selected = []string{}
		}
		batch.Answers = append(batch.Answers, agent.QuestionAnswer{
			ID: strings.TrimSpace(answer.ID), Selected: selected, Custom: answer.Custom,
		})
	}

	opened, err := s.openSession(sessionID)
	if err != nil {
		return nil, err
	}
	// The projection is the authorization: its `active` entries are exactly the asks
	// that can still take an answer, so a call that is not listed there is not
	// answerable no matter what the caller believes.
	questionIDs, answerable := continuedQuestion(opened, callID)
	if !answerable {
		return false, nil
	}
	if err := agent.ValidateQuestionAnswerBatch(questionIDs, batch); err != nil {
		return nil, fail(CodeBadAnswer, err.Error())
	}
	if err := s.continueWithAnswer(sessionID, callID, batch); err != nil {
		return nil, err
	}
	return true, nil
}

// CodeBadAnswer is DSH's refusal for a batch that does not name each question once.
const CodeBadAnswer = "userQuestions/bad-answer"

// continuedQuestion reads one session's projection and reports the question ids of
// the one call listed as continued.
//
// Only `continued` counts: `open` is answered through the live waterfall, and a call
// the projection dropped was never answerable through this route.
func continuedQuestion(opened *session.Session, callID string) ([]string, bool) {
	baseline, err := opened.IndexBaseline(context.Background())
	if err != nil {
		return nil, false
	}
	values := baseline.Values
	raw, ok := values[session.QuestionProjectionKey]
	if !ok {
		return nil, false
	}
	face, ok := raw.(map[string]any)
	if !ok {
		return nil, false
	}
	active, _ := face["active"].([]any)
	for _, entry := range active {
		item, ok := entry.(map[string]any)
		if !ok || item["callId"] != callID || item["state"] != "continued" {
			continue
		}
		questions, _ := item["questions"].([]any)
		ids := make([]string, 0, len(questions))
		for _, question := range questions {
			rendered, ok := question.(map[string]any)
			if !ok {
				continue
			}
			if id, ok := rendered["id"].(string); ok && id != "" {
				ids = append(ids, id)
			}
		}
		return ids, true
	}
	return nil, false
}

// continueWithAnswer records the late answer as a user message and runs the turn it
// belongs to.
//
// The message is the record: reopening this session must show that the person
// answered, so it is written before the turn runs. The reply is a continuation, not
// a new prompt — the session already has the pending tool result, and adding another
// user message as if the person had typed it unprompted would lose the fact that it
// answers a specific call.
func (s *Service) continueWithAnswer(sessionID, callID string, batch agent.QuestionAnswerBatch) error {
	if s.cfg.Runner == nil {
		return fail(CodeUnimplemented, "continuing a turn is not configured")
	}
	opened, err := s.openSession(sessionID)
	if err != nil {
		return err
	}
	payload := map[string]any{
		"kind":    "answer_to_pending_question",
		"tool":    "ask_user_question",
		"callId":  callID,
		"answers": batch.Answers,
	}
	encoded, err := json.Marshal(payload)
	if err != nil {
		return fail(CodeInternal, "encode answer: "+err.Error())
	}
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"content": []any{map[string]any{"type": "text", "text": string(encoded)}},
		"source": map[string]any{
			"kind":    "user-question-reply",
			"callId":  callID,
			"outcome": "answered",
		},
		"role": "user",
		"id":   session.NewID(),
	}); err != nil {
		return fail(CodeInternal, "record answer: "+err.Error())
	}
	started := s.cfg.Runner.Start(context.Background(), agent.PromptRequest{
		Session: opened,
		// The reply is already recorded above, so the turn must not append a
		// second user message for it.
		Continuation: true,
	})
	_ = started
	return nil
}

// attachWaitStream adapts the attachWait state to a mux stream.
func (s *Service) attachWaitStream(args json.RawMessage) (mux.Stream, error) {
	stream, err := s.attachWait(args)
	if err != nil {
		return nil, err
	}
	wait, ok := stream.(*questionWait)
	if !ok {
		return nil, fail(CodeInternal, "attachWait did not build a stream")
	}
	return wait, nil
}

// decodeEitherShape accepts both request shapes the same page uses.
//
// Most methods wrap their arguments in {"request": {...}}, while a method that
// carries named parameters is sent flat. Accepting only one shape would make an
// answer fail with a message about envelopes instead of about the answer.
func decodeEitherShape(args json.RawMessage, target any) error {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(args, &envelope); err != nil {
		return fmt.Errorf("request args are not an object: %w", err)
	}
	if raw, ok := envelope["request"]; ok && len(envelope) == 1 {
		return decodeArgs(raw, target)
	}
	return decodeArgs(args, target)
}
