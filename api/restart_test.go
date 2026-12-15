package api

import (
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// The main path this feature exists for: a graceful restart keeps the question
// waiting, the model is not called, and the answer given afterwards continues the
// same call.
//
// Two real service instances share one data directory, which is what a restart is:
// the first closes its store (releasing the write lease and syncing the log), the
// second opens the same files and must find the question still open.

// bootAskService starts one service instance over root, wired the way the host wires
// it: the runner publishes, the page answers.
func bootAskService(t *testing.T, root, modelURL, question string) *askFixture {
	t.Helper()
	store, err := session.NewStore(filepath.Join(root, "sessions"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	runner := agent.New(agent.Config{
		Client:               llm.New(llm.Config{BaseURL: modelURL, Model: "fake-model", APIKey: "k"}),
		Provider:             "fake-provider",
		Model:                "fake-model",
		DisableTitleProvider: true,
	})
	service := New(Config{
		Store:       store,
		Runner:      runner,
		DefaultCwd:  filepath.Join(root, "project"),
		AgentPreset: "std-no-subagent",
		HomeDir:     root,
	})
	runner.SetQuestionNotifier(service.PublishQuestion)
	runner.SetQuestionWithdrawer(service.WithdrawQuestion)
	return &askFixture{
		fixture: &fixture{service: service, store: store, runner: runner, root: root},
		feed:    service.events.subscribe(nil),
	}
}

// modelCallCount reads the fake model's call counter.
func modelCallCount(t *testing.T, model *askModel) int {
	t.Helper()
	model.mu.Lock()
	defer model.mu.Unlock()
	return model.calls
}

// A restart keeps the question waiting and does not call the model.
func TestRestartKeepsTheQuestionWaiting(t *testing.T) {
	root := t.TempDir()
	model := &askModel{question: handoffQuestion}
	server := httptest.NewServer(model)
	t.Cleanup(server.Close)

	first := bootAskService(t, root, server.URL, handoffQuestion)
	opened := first.createSession(t)
	sessionID := opened.ID()
	promptTurn(t, first, opened, "set up the service")
	waitForQuestionWaterfall(t, first.feed, 10*time.Second)
	if _, pending := first.runner.PendingQuestionWait(sessionID, "call-ask"); !pending {
		t.Fatal("the ask never reached the gate")
	}
	if calls := modelCallCount(t, model); calls != 1 {
		t.Fatalf("model calls before the restart = %d, want 1", calls)
	}

	// Graceful shutdown: claim the questions, then close the store the way the host
	// does, which syncs the log and releases the write lease.
	_, waiting := first.runner.BeginQuestionHandoff()
	if len(waiting) != 1 || waiting[0].CallID != "call-ask" {
		t.Fatalf("handoff = %+v, want one waiting call-ask", waiting)
	}
	time.Sleep(200 * time.Millisecond)
	if _, found := resultFor(t, opened, "call-ask"); found {
		t.Fatal("the handoff recorded a result for the question it kept open")
	}
	first.runner.Close()
	if err := first.store.Close(); err != nil {
		t.Fatalf("close the first store: %v", err)
	}

	// Restart over the same files.
	second := bootAskService(t, root, server.URL, handoffQuestion)
	t.Cleanup(second.runner.Close)
	reopened, err := second.store.Open(sessionID)
	if err != nil {
		t.Fatalf("reopen the session: %v", err)
	}

	// The model must not have run again, and the question must be waiting.
	if calls := modelCallCount(t, model); calls != 1 {
		t.Fatalf("the restart called the model: %d calls, want 1", calls)
	}
	if _, found := resultFor(t, reopened, "call-ask"); found {
		t.Fatal("the restart found a result for a question that was never answered")
	}

	// Restoring the wait is what a boot does for a handed-off session.
	if err := second.runner.RestoreWaitingQuestions(reopened, []string{"call-ask"}); err != nil {
		t.Fatalf("restore the question: %v", err)
	}
	if _, pending := second.runner.PendingQuestionWait(sessionID, "call-ask"); !pending {
		t.Fatal("the restored question is not waiting")
	}

	// The answer continues the same call, and only then does the model run.
	frame := waitForQuestionWaterfall(t, second.feed, 10*time.Second)
	answerThroughWaterfall(t, second, frame.EventID, []map[string]any{{
		"id":       "mode",
		"selected": []string{"standalone"},
	}})
	if _, found := waitForResult(t, reopened, "call-ask", 10*time.Second); !found {
		t.Fatal("the answer recorded no result for the restored call")
	}
	waitForTurnEnd(t, reopened, 10*time.Second)
	if calls := modelCallCount(t, model); calls != 2 {
		t.Fatalf("model calls after the answer = %d, want 2 (one to ask, one to continue)", calls)
	}
}

// waitForResult blocks until the log carries a result for one call.
func waitForResult(t *testing.T, opened *session.Session, callID string, budget time.Duration) (session.Event, bool) {
	t.Helper()
	deadline := time.Now().Add(budget)
	for time.Now().Before(deadline) {
		if event, found := resultFor(t, opened, callID); found {
			return event, true
		}
		time.Sleep(10 * time.Millisecond)
	}
	return session.Event{}, false
}
