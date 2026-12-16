package api

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// fillHistory appends n user/assistant pairs so there is something to compact.
func fillHistory(t *testing.T, opened *session.Session, n int) {
	t.Helper()
	fillHistorySized(t, opened, n, "question", "answer")
}

// fillHistorySized writes n exchanges of a given size.
//
// The size matters now that the retained tail is measured in tokens: a handful of
// tiny messages fits inside any retain budget, so nothing is replaceable and a
// compaction is rightly a no-op. A test that wants compaction has to exceed the
// budget, which is what a real session under pressure looks like.
func fillHistorySized(t *testing.T, opened *session.Session, n int, question, answer string) {
	t.Helper()
	for i := 0; i < n; i++ {
		if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
			"role": "user", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": question}},
		}); err != nil {
			t.Fatalf("append user: %v", err)
		}
		if _, err := opened.AppendSurface(session.EventAssistantMessage, map[string]any{
			"turn": 1, "step": 1,
			"message": map[string]any{
				"id": session.NewID(), "role": "assistant",
				"content": []any{map[string]any{"type": "text", "text": answer}},
			},
		}); err != nil {
			t.Fatalf("append assistant: %v", err)
		}
	}
}

// TestManualCompactWritesTheSameEventsAsAutomatic is the acceptance criterion: an
// idle session can be compacted on request and produces the four events.
func TestManualCompactWritesTheSameEventsAsAutomatic(t *testing.T) {
	f := newFixture(t)
	// A manual compaction measures its result against the window, so the fixture
	// has to declare one; a runner without a window refuses rather than run blind.
	// A window has to exist and be smaller than the history: a manual compaction
	// measures its result against it, and a retained tail that already fits means
	// the compaction is correctly a no-op.
	f.runner.SetCompactionWindow(8000)
	opened := f.createSession(t)
	fillPressured(t, opened)

	f.invoke(t, "session/compact", map[string]any{
		"request": map[string]any{"sessionId": opened.ID()},
	}).mustSucceed(t)

	var kinds []string
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventCompactionStart, session.EventCompactionSummary, session.EventCompactionEnd:
			kinds = append(kinds, event.Type)
		}
	}
	if got := strings.Join(kinds, ","); got != "compaction/start,compaction/summary,compaction/end" {
		t.Fatalf("events = %q", got)
	}
}

// TestCompactReportsWhatHappened lets the page draw the state it just created.
func TestCompactReportsWhatHappened(t *testing.T) {
	f := newFixture(t)
	f.runner.SetCompactionWindow(8000)
	opened := f.createSession(t)
	fillPressured(t, opened)
	f.invoke(t, "session/compact", map[string]any{
		"request": map[string]any{"sessionId": opened.ID()},
	}).mustSucceed(t)

	value := f.invoke(t, "session/compaction", map[string]any{
		"request": map[string]any{"sessionId": opened.ID()},
	}).mustSucceed(t)
	var report struct {
		Compactions   []map[string]any `json:"compactions"`
		CompactedSeqs []int64          `json:"compactedSeqs"`
		Active        bool             `json:"active"`
		LastEndSeq    int64            `json:"lastEndSeq"`
	}
	if err := json.Unmarshal(value, &report); err != nil {
		t.Fatalf("decode %s: %v", value, err)
	}
	if len(report.Compactions) != 1 {
		t.Fatalf("compactions = %v", report.Compactions)
	}
	if len(report.CompactedSeqs) == 0 {
		t.Fatal("no compacted seqs were reported")
	}
	if report.Active {
		t.Fatal("the compaction is still open")
	}
	if report.LastEndSeq == 0 {
		t.Fatal("lastEndSeq was not reported")
	}
}

// TestCompactRefusesWhileRunning keeps a live turn's context intact: compacting it
// would replace events the model has already been shown this step.
func TestCompactRefusesWhileRunning(t *testing.T) {
	// A model that never answers keeps the turn open for the whole test.
	block := make(chan struct{})
	t.Cleanup(func() { close(block) })
	f := newBlockingFixture(t, block)
	opened := f.createSession(t)
	fillHistory(t, opened, 12)

	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(),
			"content":   []map[string]any{{"type": "text", "text": "go"}},
		},
	}).mustSucceed(t)
	deadline := time.Now().Add(5 * time.Second)
	for !f.runner.Busy(opened.ID()) && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if !f.runner.Busy(opened.ID()) {
		t.Fatal("the turn never started")
	}

	f.invoke(t, "session/compact", map[string]any{
		"request": map[string]any{"sessionId": opened.ID()},
	}).mustFail(t, CodeBusy)
}

// TestCompactCommandRunsTheManualPath proves `/compact` is not a no-op: the line
// the page sends produces the same events, plus its own lifecycle.
func TestCompactCommandRunsTheManualPath(t *testing.T) {
	f := newFixture(t)
	f.runner.SetCompactionWindow(8000)
	opened := f.createSession(t)
	fillPressured(t, opened)

	value := f.invoke(t, "commands/execute", map[string]any{
		"sessionId": opened.ID(),
		"line":      "/compact",
	}).mustSucceed(t)
	var execution struct {
		CommandID string `json:"commandId"`
		Result    struct {
			Kind string `json:"kind"`
			Text string `json:"text"`
		} `json:"result"`
	}
	if err := json.Unmarshal(value, &execution); err != nil {
		t.Fatalf("decode %s: %v", value, err)
	}
	if execution.Result.Kind != "success" {
		t.Fatalf("result = %+v", execution.Result)
	}
	if execution.CommandID == "" {
		t.Fatal("no command id was minted")
	}

	var sawRun, sawDone, sawSummary bool
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventCommandRun:
			sawRun = true
		case session.EventCommandDone:
			sawDone = true
		case session.EventCompactionSummary:
			sawSummary = true
		}
	}
	if !sawRun || !sawDone {
		t.Fatalf("command lifecycle = run:%v done:%v", sawRun, sawDone)
	}
	if !sawSummary {
		t.Fatal("/compact produced no compaction")
	}
}

// TestCompactCommandRejectsArguments pins the usage line the DSH command enforces.
func TestCompactCommandRejectsArguments(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	value := f.invoke(t, "commands/execute", map[string]any{
		"sessionId": opened.ID(),
		"line":      "/compact now",
	}).mustSucceed(t)
	var execution struct {
		Result struct {
			Kind string `json:"kind"`
			Text string `json:"text"`
		} `json:"result"`
	}
	if err := json.Unmarshal(value, &execution); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if execution.Result.Kind != "error" || !strings.Contains(execution.Result.Text, "Usage") {
		t.Fatalf("result = %+v", execution.Result)
	}
}

// blockingModel holds its response open until released, so a test can observe the
// running state deterministically.
type blockingModel struct {
	release chan struct{}
}

func (m *blockingModel) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	// The block is bounded: a server's Close waits for every in-flight connection, so
	// a handler parked forever turns a test failure into a hung package. The window is
	// long enough that no test can outlive it by accident and short enough that a
	// leaked connection cannot stall the suite.
	select {
	case <-m.release:
	case <-r.Context().Done():
		return
	case <-time.After(10 * time.Second):
		return
	}
	// Every call is answered once the release closes, including a retry: the
	// executor retries a failed stream, and a handler that blocked again would keep
	// the server's Close waiting forever.
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = w.Write([]byte(`data: {"choices":[{"delta":{"content":"done"}}]}` + "\n\n"))
	_, _ = w.Write([]byte("data\n"))
}

// newBlockingFixture builds a service whose model never answers on its own.
func newBlockingFixture(t *testing.T, release chan struct{}) *fixture {
	t.Helper()
	model := httptest.NewServer(&blockingModel{release: release})
	// The server's Close waits for every in-flight connection, so the blocked
	// handler must be released first. Registering the release here, before Close,
	// makes it run after it under last-in-first-out — which is still too late.
	// The close is therefore registered in this order and the caller's channel is
	// drained by a finalizer that runs before Close.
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
		Store:    store,
		// Compaction tests assert exact model call counts.
		DisableTitleProvider: true,
	})
	t.Cleanup(runner.Close)
	service := New(Config{
		Store:       store,
		Runner:      runner,
		DefaultCwd:  filepath.Join(root, "project"),
		AgentPreset: "std-no-subagent",
		HomeDir:     root,
	})
	return &fixture{service: service, store: store, runner: runner, root: root}
}

// TestPruneReachesTheDisk proves the prune survives a process boundary: a second
// store over the same root, which can only read what was written, sees it. The
// log is compressed, so reading the file bytes would prove nothing.
func TestPruneReachesTheDisk(t *testing.T) {
	f := newFixture(t)
	// The manual path measures its result against a window, so one has to exist.
	f.runner.SetCompactionWindow(8000)
	opened := f.createSession(t)
	if _, err := opened.AppendSurface(session.EventToolResult, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"id": session.NewID(), "role": "tool", "toolCallId": "c1",
			"content": []any{map[string]any{"type": "text", "text": strings.Repeat("Z", 40000)}},
		},
	}); err != nil {
		t.Fatalf("append: %v", err)
	}
	f.invoke(t, "session/compact", map[string]any{
		"request": map[string]any{"sessionId": opened.ID()},
	}).mustSucceed(t)

	reader, err := session.NewStore(filepath.Join(f.root, "sessions"))
	if err != nil {
		t.Fatalf("second store: %v", err)
	}
	defer reader.Close()
	reopened, err := reader.OpenRead(opened.ID())
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	var prunes int
	for _, event := range reopened.Events() {
		if event.Type == session.EventCompactionPrune {
			prunes++
		}
	}
	if prunes == 0 {
		t.Fatal("a second process would not see the prune")
	}
}

// TestCompactSentAsPromptTextRunsTheCommand closes the second route a slash
// command takes: the composer sometimes sends `/compact` as an ordinary prompt,
// and treating it as chat text would hand the model a line it cannot execute.
func TestCompactSentAsPromptTextRunsTheCommand(t *testing.T) {
	f := newFixture(t)
	f.runner.SetCompactionWindow(8000)
	opened := f.createSession(t)
	fillPressured(t, opened)

	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(),
			"content":   []map[string]any{{"type": "text", "text": "/compact"}},
		},
	}).mustSucceed(t)

	var sawRun, sawSummary, sawPromptMessage bool
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventCommandRun:
			sawRun = true
		case session.EventCompactionSummary:
			sawSummary = true
		case session.EventUserMessage:
			// The line must not also be recorded as something the person said.
			var payload struct {
				Content []struct {
					Text string `json:"text"`
				} `json:"content"`
			}
			if json.Unmarshal(event.Data, &payload) == nil && len(payload.Content) > 0 &&
				strings.TrimSpace(payload.Content[0].Text) == "/compact" {
				sawPromptMessage = true
			}
		}
	}
	if !sawRun {
		t.Fatal("/compact was not recorded as a command")
	}
	if !sawSummary {
		t.Fatal("/compact did not compact")
	}
	if sawPromptMessage {
		t.Fatal("the command line was also recorded as a chat message")
	}
}

// TestOrdinarySlashMessagesStillReachTheModel keeps the interception narrow: a
// message that merely starts with a slash is not a command.
func TestOrdinarySlashMessagesStillReachTheModel(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(),
			"content":   []map[string]any{{"type": "text", "text": "/etc/hosts is broken, please look"}},
		},
	}).mustSucceed(t)
	for _, event := range opened.Events() {
		if event.Type == session.EventCommandRun {
			t.Fatal("an ordinary message was treated as a command")
		}
	}
}

// TestCompactionSummaryAnswersOneFoldsText is what a reader's "show me the
// summary" press asks for. It must be one small answer: the page read that this
// replaced returned the whole turn that held the seq (~4.7 MB on a real session)
// where the text itself is 6 KB.
func TestCompactionSummaryAnswersOneFoldsText(t *testing.T) {
	f := newFixture(t)
	f.runner.SetCompactionWindow(8000)
	opened := f.createSession(t)
	fillPressured(t, opened)
	if _, err := f.runner.CompactCommand(opened.ID(), "cmd-9"); err != nil {
		t.Fatalf("compact: %v", err)
	}
	// What the log itself wrote, so the method is measured against the truth
	// rather than against its own projection.
	want, wantSeq, wantID := "", int64(0), ""
	for _, event := range opened.Events() {
		if event.Type != session.EventCompactionSummary {
			continue
		}
		var payload struct {
			CompactionID string `json:"compactionId"`
			Summary      []struct {
				Text string `json:"text"`
			} `json:"summary"`
		}
		if err := json.Unmarshal(event.Data, &payload); err != nil {
			t.Fatalf("decode summary event: %v", err)
		}
		for _, block := range payload.Summary {
			want += block.Text
		}
		wantSeq, wantID = event.Seq, payload.CompactionID
	}
	if strings.TrimSpace(want) == "" {
		t.Fatal("the fixture wrote no summary")
	}

	for _, query := range []map[string]any{
		{"compactionId": wantID},
		{"sourceCommandId": "cmd-9"},
	} {
		request := map[string]any{"sessionId": opened.ID()}
		for key, value := range query {
			request[key] = value
		}
		value := f.invoke(t, "session/compactionSummary", map[string]any{"request": request}).mustSucceed(t)
		var answer struct {
			CompactionID string `json:"compactionId"`
			SummarySeq   int64  `json:"summarySeq"`
			Summary      string `json:"summary"`
		}
		if err := json.Unmarshal(value, &answer); err != nil {
			t.Fatalf("decode %s: %v", value, err)
		}
		if answer.CompactionID != wantID || answer.SummarySeq != wantSeq {
			t.Fatalf("%v answered %+v, want %s at seq %d", query, answer, wantID, wantSeq)
		}
		if answer.Summary != strings.TrimSpace(want) {
			t.Fatalf("%v summary = %q, want the log's own text", query, answer.Summary)
		}
	}
}

// TestCompactionSummarySaysWhenTheLogHasNoSuchFold keeps the two absences apart:
// a fold this log does not know is not the same answer as a fold that wrote
// nothing, and a reader shows a different sentence for each.
func TestCompactionSummarySaysWhenTheLogHasNoSuchFold(t *testing.T) {
	f := newFixture(t)
	f.runner.SetCompactionWindow(8000)
	opened := f.createSession(t)
	fillPressured(t, opened)
	f.invoke(t, "session/compactionSummary", map[string]any{
		"request": map[string]any{"sessionId": opened.ID(), "compactionId": "compaction-never-happened"},
	}).mustFail(t, CodeNotFound)
}

// fillPressured exceeds the fixture window while leaving a prefix that can
// bring the remaining conversation under the window in one compaction.
func fillPressured(t *testing.T, opened *session.Session) {
	t.Helper()
	fillHistorySized(t, opened, 16, strings.Repeat("q", 12_000), strings.Repeat("a", 12_000))
}

// TestCompactionSpansNameTheCommandThatAsked: a manual fold's visible row is the
// command, so its identity on the transcript is the command id. A reader holding
// that row can only reach the summary this span points at if the span carries the
// command it was asked by.
func TestCompactionSpansNameTheCommandThatAsked(t *testing.T) {
	f := newFixture(t)
	f.runner.SetCompactionWindow(8000)
	opened := f.createSession(t)
	fillPressured(t, opened)
	if _, err := f.runner.CompactCommand(opened.ID(), "cmd-7"); err != nil {
		t.Fatalf("compact: %v", err)
	}
	value := f.invoke(t, "session/compaction", map[string]any{
		"request": map[string]any{"sessionId": opened.ID()},
	}).mustSucceed(t)
	var report struct {
		Compactions []struct {
			CompactionID    string `json:"compactionId"`
			SourceCommandID string `json:"sourceCommandId"`
			SummarySeq      int64  `json:"summarySeq"`
		} `json:"compactions"`
	}
	if err := json.Unmarshal(value, &report); err != nil {
		t.Fatalf("decode %s: %v", value, err)
	}
	if len(report.Compactions) != 1 {
		t.Fatalf("compactions = %+v", report.Compactions)
	}
	span := report.Compactions[0]
	if span.SourceCommandID != "cmd-7" {
		t.Fatalf("sourceCommandId = %q, want the command that asked", span.SourceCommandID)
	}
	if span.SummarySeq == 0 {
		t.Fatal("the span was reported without the seq its summary sits at")
	}
}

// TestServedEventsDropAnInvalidSurfaceOp: a log written before the write-side
// guard may carry a surfaceOp on a non-surface type, and a DSH client refuses the
// entire history for it. The serving path normalizes instead.
func TestServedEventsDropAnInvalidSurfaceOp(t *testing.T) {
	event := session.Event{Type: session.EventSessionTitle, Seq: 0, Data: []byte(`{"title":"t"}`), SurfaceOp: session.SplitSurface}
	entry := recordOf(event)
	if entry.Event.SurfaceOp != nil {
		t.Fatal("a title kept a surfaceOp through the serving path")
	}
	surface := session.Event{Type: session.EventUserMessage, Seq: 1, Data: []byte(`{}`), SurfaceOp: session.SplitSurface}
	if recordOf(surface).Event.SurfaceOp == nil {
		t.Fatal("a user message lost its surfaceOp")
	}
}

// TestCompactCommandReportsASummarizerRefusal: a `/compact` whose summary the
// model refused is a failed command, not a success with smaller history. DSH
// answers it with its own sentence (compaction/command-compact: "Compaction could
// not produce a useful summary. The attempt is recorded in the session log.") and
// folds nothing; the recorded attempt is what carries the reason.
func TestCompactCommandReportsASummarizerRefusal(t *testing.T) {
	f := newFixture(t)
	f.runner.SetCompactionWindow(8000)
	// The real refusal this incident produced: the summarizer replayed a span
	// another provider had written and the route would not take it.
	f.runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		return "", errors.New("summarizer call failed on p/m (invalid_encrypted_content): the encrypted content could not be verified")
	})
	opened := f.createSession(t)
	fillPressured(t, opened)
	before := len(opened.Surface())

	value := f.invoke(t, "commands/execute", map[string]any{
		"sessionId": opened.ID(),
		"line":      "/compact",
	}).mustSucceed(t)
	var execution struct {
		CommandID string `json:"commandId"`
		Result    struct {
			Kind string `json:"kind"`
			Text string `json:"text"`
		} `json:"result"`
	}
	if err := json.Unmarshal(value, &execution); err != nil {
		t.Fatalf("decode %s: %v", value, err)
	}
	if execution.Result.Kind != "error" {
		t.Fatalf("result = %+v, want a failed command", execution.Result)
	}
	want := "Compaction could not produce a useful summary. The attempt is recorded in the session log."
	if execution.Result.Text != want {
		t.Fatalf("text = %q, want %q", execution.Result.Text, want)
	}

	var sawSummary, sawCheckpoint, sawDone bool
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventCompactionSummary:
			sawSummary = true
		case session.EventCommandDone:
			var done struct {
				Kind string `json:"kind"`
			}
			_ = json.Unmarshal(event.Data, &done)
			if done.Kind != "error" {
				t.Fatalf("command/done kind = %q, want error", done.Kind)
			}
			sawDone = true
		case session.EventUserMessage:
			var payload struct {
				Source map[string]any `json:"source"`
			}
			_ = json.Unmarshal(event.Data, &payload)
			if payload.Source["kind"] == "compact-checkpoint" {
				sawCheckpoint = true
			}
		}
	}
	if sawSummary || sawCheckpoint {
		t.Fatalf("a refused summary wrote summary=%v checkpoint=%v", sawSummary, sawCheckpoint)
	}
	if !sawDone {
		t.Fatal("the command did not settle")
	}
	if after := len(opened.Surface()); after != before {
		t.Fatalf("surface = %d rows, want the %d it had", after, before)
	}
	if _, err := f.runner.CompactCommand(opened.ID(), "cmd-retry"); err == nil {
		t.Fatal("a retry with the same summarizer succeeded")
	}
}

// TestCompactionSummaryReportsARefusedFold: the reader asked for the summary of a
// fold that has none. "There is nothing to show" and "the summarizer refused this
// history" are different answers, and the log's recorded error is what says which.
func TestCompactionSummaryReportsARefusedFold(t *testing.T) {
	f := newFixture(t)
	f.runner.SetCompactionWindow(8000)
	f.runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		return "", errors.New("summarizer call failed on p/m (invalid_encrypted_content): the encrypted content could not be verified")
	})
	opened := f.createSession(t)
	fillPressured(t, opened)

	value := f.invoke(t, "commands/execute", map[string]any{
		"sessionId": opened.ID(),
		"line":      "/compact",
	}).mustSucceed(t)
	var execution struct {
		CommandID string `json:"commandId"`
	}
	if err := json.Unmarshal(value, &execution); err != nil {
		t.Fatalf("decode %s: %v", value, err)
	}

	failure := f.invoke(t, "session/compactionSummary", map[string]any{
		"request": map[string]any{"sessionId": opened.ID(), "sourceCommandId": execution.CommandID},
	}).mustFail(t, CodeNotFound)
	if !strings.Contains(failure.Message, "invalid_encrypted_content") {
		t.Fatalf("message = %q, want the recorded reason", failure.Message)
	}
	if !strings.Contains(failure.Message, "p/m") {
		t.Fatalf("message = %q, want the route that failed", failure.Message)
	}

	// The failed attempt is also visible on the fold report, with its reason.
	report := f.invoke(t, "session/compaction", map[string]any{
		"request": map[string]any{"sessionId": opened.ID()},
	}).mustSucceed(t)
	var spans struct {
		Compactions []struct {
			CompactionID    string `json:"compactionId"`
			SourceCommandID string `json:"sourceCommandId"`
			Error           string `json:"error"`
		} `json:"compactions"`
	}
	if err := json.Unmarshal(report, &spans); err != nil {
		t.Fatalf("decode %s: %v", report, err)
	}
	if len(spans.Compactions) != 1 {
		t.Fatalf("compactions = %+v", spans.Compactions)
	}
	if spans.Compactions[0].Error == "" {
		t.Fatalf("the failed attempt was reported without its reason: %+v", spans.Compactions[0])
	}
	if spans.Compactions[0].SourceCommandID != execution.CommandID {
		t.Fatalf("sourceCommandId = %q, want %q", spans.Compactions[0].SourceCommandID, execution.CommandID)
	}
}
