package api

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// askModel answers the first request with an ask_user_question call and every later
// request with plain text, the way a real model behaves when it wants a decision
// before it can continue.
type askModel struct {
	mu    sync.Mutex
	calls int
	// question is the JSON arguments the tool call carries.
	question string
}

func (m *askModel) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.calls++
	first := m.calls == 1
	m.mu.Unlock()
	w.Header().Set("Content-Type", "text/event-stream")
	if first {
		args, _ := json.Marshal(m.question)
		frame := `{"model":"fake-model","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-ask","type":"function","function":{"name":"ask_user_question","arguments":` + string(args) + `}}]}}]}` + "\n\n"
		_, _ = w.Write([]byte("data: " + frame))
		_, _ = w.Write([]byte(`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}` + "\n\n"))
	} else {
		answer, _ := json.Marshal("thanks, continuing")
		_, _ = w.Write([]byte(`data: {"model":"fake-model","choices":[{"delta":{"content":` + string(answer) + `}}]}` + "\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}
}

// askFixture is a service whose model asks one question, wired the way the host
// wires it: the runner publishes, the page answers.
type askFixture struct {
	*fixture
	feed <-chan []byte
}

// newAskFixture builds a service whose model asks one question.
//
// mode selects the schema under test — the blocking one DSH defaults to, or the timed
// one — and the notifier is installed for the same reason the host installs it:
// without it every ask fails closed instead of reaching a page.
func newAskFixture(t *testing.T, question, mode string, timeout time.Duration) *askFixture {
	t.Helper()
	model := httptest.NewServer(&askModel{question: question})
	t.Cleanup(model.Close)
	root := t.TempDir()
	store, err := session.NewStore(filepath.Join(root, "sessions"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	runner := agent.New(agent.Config{
		Client:   llm.New(llm.Config{BaseURL: model.URL, Model: "fake-model", APIKey: "k"}),
		Provider: "fake-provider",
		Model:    "fake-model",
		// An auxiliary title call would compete with the blocking question model.
		DisableTitleProvider: true,
		QuestionMode:         mode,
		QuestionTimeout:      timeout,
	})
	t.Cleanup(runner.Close)
	service := New(Config{
		Store:       store,
		Runner:      runner,
		DefaultCwd:  filepath.Join(root, "project"),
		AgentPreset: "std-no-subagent",
		HomeDir:     root,
	})
	// The page side of the chain: publish only, and let $events/result settle the
	// wait the tool call is blocked on.
	runner.SetQuestionNotifier(service.PublishQuestion)
	runner.SetQuestionWithdrawer(service.WithdrawQuestion)
	return &askFixture{
		fixture: &fixture{service: service, store: store, runner: runner, root: root},
		feed:    service.events.subscribe(nil),
	}
}

// questionWaterfall is one published question frame.
type questionWaterfall struct {
	EventID string         `json:"eventId"`
	AgentID string         `json:"agentId"`
	Event   string         `json:"event"`
	Request map[string]any `json:"request"`
}

// waitForQuestionWaterfall reads frames until a question arrives.
func waitForQuestionWaterfall(t *testing.T, feed <-chan []byte, budget time.Duration) questionWaterfall {
	t.Helper()
	deadline := time.After(budget)
	for {
		select {
		case frame, ok := <-feed:
			if !ok {
				t.Fatal("the event feed closed before a question arrived")
			}
			var decoded questionWaterfall
			if json.Unmarshal(frame, &decoded) != nil || decoded.Event != "user-questions/request" {
				continue
			}
			if decoded.EventID == "" {
				t.Fatalf("the frame carries no eventId: %s", frame)
			}
			return decoded
		case <-deadline:
			t.Fatal("no question waterfall arrived")
		}
	}
}

// answerThroughWaterfall submits one batch the way the page does.
func answerThroughWaterfall(t *testing.T, f *askFixture, eventID string, answers []map[string]any) {
	t.Helper()
	f.invoke(t, "$events/result", map[string]any{
		"clientId": "test-page",
		"eventId":  eventID,
		"outcome": map[string]any{
			"kind":  "result",
			"value": map[string]any{"answers": answers},
		},
	}).mustSucceed(t)
}

// rejectThroughWaterfall declines one waterfall with a code.
func rejectThroughWaterfall(t *testing.T, f *askFixture, eventID, code string) {
	t.Helper()
	f.invoke(t, "$events/result", map[string]any{
		"clientId": "test-page",
		"eventId":  eventID,
		"outcome": map[string]any{
			"kind": "rejected",
			"error": map[string]any{
				"name":    "UserQuestionError",
				"code":    code,
				"message": "declined",
			},
		},
	}).mustSucceed(t)
}

// TestBlockingQuestionRoundTrip is DSH's default contract: the call waits, the page
// answers through the waterfall, and the batch becomes that call's result.
func TestBlockingQuestionRoundTrip(t *testing.T) {
	question := `{"questions":[{"id":"mode","question":"Which mode should the service use?","header":"Choose Mode",` +
		`"options":[{"label":"embed (Recommended)","description":"No extra port"},{"label":"standalone"}],"multi_select":false}]}`
	f := newAskFixture(t, question, "", 0)
	opened := f.createSession(t)

	promptTurn(t, f, opened, "set up the service")
	frame := waitForQuestionWaterfall(t, f.feed, 10*time.Second)
	if frame.AgentID != opened.ID() {
		t.Fatalf("agentId = %q, want the asking session %q", frame.AgentID, opened.ID())
	}
	if _, hasWait := frame.Request["wait"]; hasWait {
		t.Fatalf("the blocking schema must not declare a foreground window: %v", frame.Request)
	}
	questions, _ := frame.Request["questions"].([]any)
	if len(questions) != 1 {
		t.Fatalf("questions = %v", questions)
	}
	rendered := questions[0].(map[string]any)
	if rendered["id"] != "mode" || rendered["header"] != "Choose Mode" {
		t.Fatalf("question = %v", rendered)
	}

	answerThroughWaterfall(t, f, frame.EventID, []map[string]any{{
		"id":       "mode",
		"selected": []string{"standalone"},
		"custom":   "and keep the data dir",
	}})
	waitForTurnEnd(t, opened, 10*time.Second)

	if end := lastTurnEnd(t, opened); end != session.TurnCompleted {
		t.Fatalf("turn ended as %q, want %q", end, session.TurnCompleted)
	}
	resultText, resultError := toolResultText(t, findEvent(t, opened, session.EventToolResult))
	if resultError {
		t.Fatalf("answering was recorded as a failure: %s", resultText)
	}
	var answered struct {
		Answers []struct {
			ID       string   `json:"id"`
			Selected []string `json:"selected"`
			Custom   string   `json:"custom"`
		} `json:"answers"`
	}
	if err := json.Unmarshal([]byte(resultText), &answered); err != nil {
		t.Fatalf("decode answer result %q: %v", resultText, err)
	}
	if len(answered.Answers) != 1 || answered.Answers[0].ID != "mode" ||
		answered.Answers[0].Custom != "and keep the data dir" {
		t.Fatalf("result answers = %+v", answered.Answers)
	}
	// The answer is the call's result, not a user message: nothing continues the
	// turn afterwards, because the turn never ended.
	if reply := findQuestionReply(t, opened); reply != nil {
		t.Fatalf("a blocking answer was recorded as a late reply: %s", reply.Data)
	}
}

// TestBlockingAnswerThroughTheLateReplyIsRefused pins DSH's authorization: the
// blocking schema publishes no projection state, so `userQuestions/answer` has
// nothing to answer and reports false instead of steering a stray message.
func TestBlockingAnswerThroughTheLateReplyIsRefused(t *testing.T) {
	question := `{"questions":[{"id":"mode","question":"Which mode?"}]}`
	f := newAskFixture(t, question, "", 0)
	opened := f.createSession(t)

	promptTurn(t, f, opened, "set up the service")
	frame := waitForQuestionWaterfall(t, f.feed, 10*time.Second)

	answer := f.invoke(t, "userQuestions/answer", map[string]any{
		"sessionId": opened.ID(),
		"callId":    "call-ask",
		"answer":    map[string]any{"answers": []map[string]any{{"id": "mode", "selected": []string{"standalone"}}}},
	}).mustSucceed(t)
	if answerValue(t, answer) {
		t.Fatal("a blocking call reported itself answerable through the late-reply route")
	}
	answerThroughWaterfall(t, f, frame.EventID, []map[string]any{{"id": "mode", "selected": []string{"standalone"}}})
	waitForTurnEnd(t, opened, 10*time.Second)
}

// TestTimedQuestionTimesOutAndIsAnsweredLater is the timed schema's whole point: the
// turn continues without the answer, and the questions stay answerable afterwards —
// as a user message, because the call already returned.
func TestTimedQuestionTimesOutAndIsAnsweredLater(t *testing.T) {
	question := `{"questions":[{"id":"mode","question":"Which mode?","options":[{"label":"embed"},{"label":"standalone"}]}]}`
	f := newAskFixture(t, question, "timed", 80*time.Millisecond)
	opened := f.createSession(t)

	promptTurn(t, f, opened, "set up the service")
	frame := waitForQuestionWaterfall(t, f.feed, 10*time.Second)
	wait, ok := frame.Request["wait"].(map[string]any)
	if !ok {
		t.Fatalf("the timed schema must declare its window: %v", frame.Request)
	}
	if wait["callId"] != "call-ask" || wait["timed"] != true {
		t.Fatalf("wait = %v", wait)
	}

	// Nobody answers: the window closes and the turn continues.
	waitForTurnEnd(t, opened, 10*time.Second)
	resultText, resultError := toolResultText(t, findEvent(t, opened, session.EventToolResult))
	if resultError {
		t.Fatalf("a timed-out ask was recorded as a failure: %s", resultText)
	}
	var pending struct {
		Pending bool   `json:"pending"`
		CallID  string `json:"callId"`
		Message string `json:"message"`
	}
	if err := json.Unmarshal([]byte(resultText), &pending); err != nil {
		t.Fatalf("decode pending result %q: %v", resultText, err)
	}
	if !pending.Pending || pending.CallID != "call-ask" || !strings.Contains(pending.Message, "pending, not a skipped answer") {
		t.Fatalf("pending result = %+v", pending)
	}

	// The question survives the window: the projection lists it, and the late-reply
	// route accepts the batch.
	answer := f.invoke(t, "userQuestions/answer", map[string]any{
		"sessionId": opened.ID(),
		"callId":    "call-ask",
		"answer": map[string]any{
			"answers": []map[string]any{{"id": "mode", "selected": []string{"standalone"}, "custom": "notes"}},
		},
	}).mustSucceed(t)
	if !answerValue(t, answer) {
		t.Fatal("a continued question reported itself unanswerable")
	}
	if reply := waitForQuestionReply(t, opened, 10*time.Second); reply == nil {
		t.Fatal("the late answer was not recorded as a reply")
	}
	waitForTurnEnds(t, opened, 2, 10*time.Second)
}

// TestTimedBatchMustNameEachQuestion keeps a malformed reply from reaching the model.
func TestTimedBatchMustNameEachQuestion(t *testing.T) {
	question := `{"questions":[{"id":"a","question":"A"},{"id":"b","question":"B"}]}`
	f := newAskFixture(t, question, "timed", 50*time.Millisecond)
	opened := f.createSession(t)

	promptTurn(t, f, opened, "ask me")
	waitForQuestionWaterfall(t, f.feed, 10*time.Second)
	waitForTurnEnd(t, opened, 10*time.Second)

	partial := f.invoke(t, "userQuestions/answer", map[string]any{
		"sessionId": opened.ID(),
		"callId":    "call-ask",
		"answer":    map[string]any{"answers": []map[string]any{{"id": "a", "selected": []string{"x"}}}},
	})
	if partial.Error == nil {
		t.Fatalf("a partial batch was accepted: %s", partial.Value)
	}
	if !strings.Contains(partial.Error.Message, "exactly once") {
		t.Fatalf("error = %s, want the batch complaint", partial.Error.Message)
	}
}

// TestTimedQuestionAppearsInTheServedProjection is the page's own path: it renders
// the card from `session/projections`, so a timed-out question has to be listed.
func TestTimedQuestionAppearsInTheServedProjection(t *testing.T) {
	question := `{"questions":[{"id":"color","question":"Which color?","header":"Pick one",` +
		`"options":[{"label":"Blue","description":"calm"},{"label":"Green"}],"multi_select":true}]}`
	f := newAskFixture(t, question, "timed", 50*time.Millisecond)
	opened := f.createSession(t)

	promptTurn(t, f, opened, "ask me")
	waitForQuestionWaterfall(t, f.feed, 10*time.Second)
	waitForTurnEnd(t, opened, 10*time.Second)

	value := f.invoke(t, "session/projections", map[string]any{
		"request": map[string]any{"sessionId": opened.ID()},
	}).mustSucceed(t)
	var payload struct {
		Values map[string]json.RawMessage `json:"values"`
	}
	if err := json.Unmarshal(value, &payload); err != nil {
		t.Fatalf("decode projections: %v", err)
	}
	raw, ok := payload.Values[session.QuestionProjectionKey]
	if !ok {
		t.Fatal("the served projections have no userQuestions face")
	}
	var face struct {
		Active []struct {
			CallID    string `json:"callId"`
			State     string `json:"state"`
			Questions []struct {
				ID          string `json:"id"`
				MultiSelect bool   `json:"multiSelect"`
			} `json:"questions"`
		} `json:"active"`
	}
	if err := json.Unmarshal(raw, &face); err != nil {
		t.Fatalf("decode face: %v", err)
	}
	if len(face.Active) != 1 {
		t.Fatalf("active = %+v", face.Active)
	}
	if face.Active[0].CallID != "call-ask" || face.Active[0].State != "continued" {
		t.Fatalf("active entry = %+v", face.Active[0])
	}
	if !face.Active[0].Questions[0].MultiSelect {
		t.Fatalf("multiSelect was not carried: %+v", face.Active[0].Questions)
	}
}

// TestAskUserQuestionIsOfferedToTheModel pins the schema each mode advertises.
//
// The projection reads the timed parameter out of the logged header, so a mode that
// forgot to declare it would look answerable forever and a mode that declared it
// would look timed under a blocking call.
func TestAskUserQuestionIsOfferedToTheModel(t *testing.T) {
	question := `{"questions":[{"id":"mode","question":"Which mode?"}]}`
	for _, testCase := range []struct {
		mode     string
		wantTime bool
	}{
		{mode: "", wantTime: false},
		{mode: "timed", wantTime: true},
	} {
		t.Run("mode="+testCase.mode, func(t *testing.T) {
			f := newAskFixture(t, question, testCase.mode, 0)
			opened := f.createSession(t)
			promptTurn(t, f, opened, "ask me")
			frame := waitForQuestionWaterfall(t, f.feed, 10*time.Second)

			// The header is written before the model is called, so the frame proves it
			// is there; the question still has to be answered to let the turn finish.
			header := lastRequestHeader(t, opened)
			properties := askToolProperties(t, header)
			_, hasTimeout := properties["timeout"]
			if hasTimeout != testCase.wantTime {
				t.Fatalf("timeout parameter present = %v, want %v: %v", hasTimeout, testCase.wantTime, properties)
			}
			answerThroughWaterfall(t, f, frame.EventID, []map[string]any{{"id": "mode", "selected": []string{"embed"}}})
			waitForTurnEnd(t, opened, 10*time.Second)
		})
	}
}

// TestAttachWaitPausesTheHostClock is DSH's rule for the foreground window: while an
// answer UI holds the question, the host does not expire it.
func TestAttachWaitPausesTheHostClock(t *testing.T) {
	question := `{"questions":[{"id":"mode","question":"Which mode?"}]}`
	f := newAskFixture(t, question, "timed", 60*time.Millisecond)
	opened := f.createSession(t)

	promptTurn(t, f, opened, "ask me")
	frame := waitForQuestionWaterfall(t, f.feed, 10*time.Second)

	stream, err := f.service.Open(t.Context(), "userQuestions/attachWait", []byte(`{"args":{"sessionId":"`+opened.ID()+`","callId":"call-ask"}}`), nil)
	if err != nil {
		t.Fatalf("attachWait: %v", err)
	}
	first, err := stream.Next(t.Context())
	if err != nil {
		t.Fatalf("attachWait first frame: %v", err)
	}
	var remaining struct {
		RemainingMS int64 `json:"remainingMs"`
	}
	if err := json.Unmarshal(first, &remaining); err != nil {
		t.Fatalf("decode remaining: %v (%s)", err, first)
	}
	if remaining.RemainingMS <= 0 || remaining.RemainingMS > 60 {
		t.Fatalf("remainingMs = %d", remaining.RemainingMS)
	}

	// The claim holds the window open well past its deadline.
	time.Sleep(150 * time.Millisecond)
	if _, pending := f.runner.PendingQuestionWait(opened.ID(), "call-ask"); !pending {
		t.Fatal("the host expired a question an answer UI was holding")
	}
	answerThroughWaterfall(t, f, frame.EventID, []map[string]any{{"id": "mode", "selected": []string{"embed"}}})
	waitForTurnEnd(t, opened, 10*time.Second)
	if _, err := stream.Next(t.Context()); err == nil {
		t.Fatal("the wait stream outlived its question")
	}
	stream.Close()
}

func promptTurn(t *testing.T, f *askFixture, opened *session.Session, text string) {
	t.Helper()
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(),
			"content":   []map[string]any{{"type": "text", "text": text}},
		},
	}).mustSucceed(t)
}

// countTurnEnds reports how many turns this session has closed.
func countTurnEnds(opened *session.Session) int {
	total := 0
	for _, event := range opened.Events() {
		if event.Type == session.EventTurnEnd {
			total++
		}
	}
	return total
}

// waitForTurnEnd blocks until the session has recorded at least one turn end.
func waitForTurnEnd(t *testing.T, opened *session.Session, budget time.Duration) int {
	t.Helper()
	deadline := time.Now().Add(budget)
	for time.Now().Before(deadline) {
		if ends := countTurnEnds(opened); ends > 0 {
			return ends
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("the turn never ended")
	return 0
}

// waitForTurnEnds blocks until the session has recorded `want` turn ends.
func waitForTurnEnds(t *testing.T, opened *session.Session, want int, budget time.Duration) {
	t.Helper()
	deadline := time.Now().Add(budget)
	for time.Now().Before(deadline) {
		if countTurnEnds(opened) >= want {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("only %d turn ends were recorded, want %d", countTurnEnds(opened), want)
}

// lastTurnEnd reports how the session's last turn ended.
func lastTurnEnd(t *testing.T, opened *session.Session) string {
	t.Helper()
	events := opened.Events()
	for i := len(events) - 1; i >= 0; i-- {
		if events[i].Type != session.EventTurnEnd {
			continue
		}
		var payload struct {
			Reason struct {
				Kind string `json:"kind"`
			} `json:"reason"`
		}
		if err := json.Unmarshal(events[i].Data, &payload); err != nil {
			t.Fatalf("decode turn end: %v", err)
		}
		return payload.Reason.Kind
	}
	t.Fatal("no turn/end was recorded")
	return ""
}

// findEvent returns the first event of one type.
func findEvent(t *testing.T, opened *session.Session, typ string) session.Event {
	t.Helper()
	for _, event := range opened.Events() {
		if event.Type == typ {
			return event
		}
	}
	t.Fatalf("no %s event", typ)
	return session.Event{}
}

// findQuestionReply returns the user message that carries a late answer.
func findQuestionReply(t *testing.T, opened *session.Session) *session.Event {
	t.Helper()
	for _, event := range opened.Events() {
		if event.Type != session.EventUserMessage {
			continue
		}
		if strings.Contains(string(event.Data), "user-question-reply") {
			found := event
			return &found
		}
	}
	return nil
}

// waitForQuestionReply waits for the user message that carries a late answer.
func waitForQuestionReply(t *testing.T, opened *session.Session, budget time.Duration) *session.Event {
	t.Helper()
	deadline := time.Now().Add(budget)
	for time.Now().Before(deadline) {
		if reply := findQuestionReply(t, opened); reply != nil {
			return reply
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("the late answer was never recorded as a message")
	return nil
}

// toolResultText returns a tool result's text and failure flag.
func toolResultText(t *testing.T, event session.Event) (string, bool) {
	t.Helper()
	var payload struct {
		Message struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
			IsError bool `json:"isError"`
		} `json:"message"`
	}
	if err := json.Unmarshal(event.Data, &payload); err != nil {
		t.Fatalf("decode tool result: %v", err)
	}
	if len(payload.Message.Content) == 0 {
		t.Fatalf("tool result has no content: %s", event.Data)
	}
	return payload.Message.Content[0].Text, payload.Message.IsError
}

// lastRequestHeader decodes the newest logged request header.
func lastRequestHeader(t *testing.T, opened *session.Session) map[string]any {
	t.Helper()
	events := opened.Events()
	for i := len(events) - 1; i >= 0; i-- {
		if events[i].Type != session.EventRequestHeader {
			continue
		}
		var payload struct {
			Header map[string]any `json:"header"`
		}
		if err := json.Unmarshal(events[i].Data, &payload); err != nil {
			t.Fatalf("decode request header: %v", err)
		}
		return payload.Header
	}
	t.Fatal("no request header was recorded")
	return nil
}

// askToolProperties reads the ask tool's declared parameters out of one header.
func askToolProperties(t *testing.T, header map[string]any) map[string]any {
	t.Helper()
	tools, _ := header["tools"].([]any)
	for _, entry := range tools {
		tool, ok := entry.(map[string]any)
		if !ok || tool["name"] != "ask_user_question" {
			continue
		}
		parameters, _ := tool["parameters"].(map[string]any)
		properties, _ := parameters["properties"].(map[string]any)
		return properties
	}
	t.Fatal("the header does not offer ask_user_question")
	return nil
}

// answerValue decodes the boolean an answer call replies with.
func answerValue(t *testing.T, raw json.RawMessage) bool {
	t.Helper()
	var value bool
	if err := json.Unmarshal(raw, &value); err != nil {
		t.Fatalf("decode answer value %s: %v", raw, err)
	}
	return value
}
