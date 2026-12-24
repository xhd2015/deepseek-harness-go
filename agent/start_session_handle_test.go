package agent

import (
	"context"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

func newRunnerWithStore(t *testing.T, fake *fakeModel, store *session.Store) *Runner {
	t.Helper()
	server := httptest.NewServer(fake)
	t.Cleanup(server.Close)
	runner := New(Config{
		Client:               llm.New(llm.Config{BaseURL: server.URL, Model: "fake-model", APIKey: "k"}),
		Provider:             "fake-provider",
		Model:                "fake-model",
		DisableTitleProvider: true,
		Store:                store,
	})
	t.Cleanup(runner.Close)
	return runner
}

func awaitResult(t *testing.T, ch <-chan bool, what string) bool {
	t.Helper()
	select {
	case value := <-ch:
		return value
	case <-time.After(2 * time.Second):
		t.Fatalf("%s did not return within 2s; the runner lock is held", what)
		return false
	}
}

func assertRunnerNotHeld(t *testing.T, runner *Runner, sessionID string) {
	t.Helper()
	done := make(chan bool, 1)
	go func() { done <- runner.Cancel(sessionID) }()
	if awaitResult(t, done, "Cancel") {
		t.Fatal("Cancel cancelled a session that was never started")
	}
}

// A session whose handle was closed cannot record the preamble. Start must
// report refusal and release the runner mutex, not re-lock the mutex it already
// holds (that left every prompt, pause and cancel blocked forever).
func TestStartOnClosedSessionDoesNotHoldRunnerLock(t *testing.T) {
	fake := &fakeModel{answer: "hello"}
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if err := opened.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	// No Store on the runner: Start cannot reopen the closed handle and has to
	// take the preamble error branch.
	runner := newRunnerWithStore(t, fake, nil)

	done := make(chan bool, 1)
	go func() {
		done <- runner.Start(context.Background(), PromptRequest{
			Session: opened,
			Content: []ContentPart{{Type: "text", Text: "hello"}},
			RPCID:   "rpc-closed",
		})
	}()
	if started := awaitResult(t, done, "Start on a closed session"); started {
		t.Fatal("Start reported a closed session started")
	}
	assertRunnerNotHeld(t, runner, opened.ID())
}

// The enqueue branch (preamble present, the inbox append refused) is the same
// pattern: its error path re-locks the mutex Start already holds.
func TestStartOnReadOnlySessionDoesNotHoldRunnerLock(t *testing.T) {
	fake := &fakeModel{answer: "hello"}
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	perm := session.DefaultPermission()
	if _, err := opened.Append(session.EventPermissionPreset, map[string]any{"preset": perm.Preset}); err != nil {
		t.Fatalf("append permission preset: %v", err)
	}
	if _, err := opened.Append(session.EventSandboxMode, map[string]any{"mode": perm.Sandbox}); err != nil {
		t.Fatalf("append sandbox mode: %v", err)
	}
	if _, err := opened.Append(session.EventApprovalPolicy, map[string]any{"policy": perm.Approval}); err != nil {
		t.Fatalf("append approval policy: %v", err)
	}
	if _, err := opened.Append(session.EventModelSelection, session.ModelSelection{Provider: "fake-provider", Model: "fake-model"}); err != nil {
		t.Fatalf("append model selection: %v", err)
	}
	if err := opened.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	readOnly, err := store.OpenRead(opened.ID())
	if err != nil {
		t.Fatalf("OpenRead: %v", err)
	}
	runner := newRunnerWithStore(t, fake, nil)
	if _, err := runner.Catalog().Resolve(modelconfig.Selection{Provider: "fake-provider", Model: "fake-model"}); err != nil {
		t.Fatalf("catalog does not resolve the seeded selection: %v", err)
	}

	done := make(chan bool, 1)
	go func() {
		done <- runner.Start(context.Background(), PromptRequest{
			Session: readOnly,
			Content: []ContentPart{{Type: "text", Text: "hello"}},
		})
	}()
	if started := awaitResult(t, done, "Start on a read-only session"); started {
		t.Fatal("Start reported a read-only session started")
	}
	assertRunnerNotHeld(t, runner, opened.ID())
}

// The store closes a handle after IdleTTL while a job notice or late answer
// still names that session by the old pointer. Start must reopen the session by
// id through the configured store so the new prompt lands instead of failing on
// a closed handle.
func TestStartReopensSessionClosedByIdleSweep(t *testing.T) {
	fake := &fakeModel{answer: "hello after idle"}
	store, err := session.NewStoreWithConfig(session.Config{Root: t.TempDir(), IdleTTL: 10 * time.Millisecond})
	if err != nil {
		t.Fatalf("NewStoreWithConfig: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	waitFor(t, func() bool { return opened.Closed() })

	runner := newRunnerWithStore(t, fake, store)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened,
		Content: []ContentPart{{Type: "text", Text: "hello after idle"}},
		RPCID:   "rpc-after-idle",
	}) {
		t.Fatal("Start refused the prompt after the idle sweep closed the handle")
	}
	waitIdle(t, runner, opened)

	fresh, err := store.Open(opened.ID())
	if err != nil {
		t.Fatalf("Open after turn: %v", err)
	}
	found := false
	for _, event := range fresh.Events(session.EventUserMessage) {
		if strings.Contains(string(event.Data), "hello after idle") {
			found = true
			break
		}
	}
	if !found {
		t.Fatal("the prompt reopened through Store.Open never landed in the session")
	}
}
