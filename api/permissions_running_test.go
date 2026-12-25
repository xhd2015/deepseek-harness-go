package api

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestPermissionSetAcceptedWhileRunning: a gear change issued while a turn is
// running is accepted and records the three knobs, like native DSH's
// permissionPresets/set (which has no busy gate).
func TestPermissionSetAcceptedWhileRunning(t *testing.T) {
	block := make(chan struct{})
	f := newBlockingFixture(t, block)
	var once sync.Once
	release := func() { once.Do(func() { close(block) }) }
	t.Cleanup(release)
	opened := f.createSession(t)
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

	before := countPermissionRows(opened.Events())
	var answer struct {
		CurrentValue string `json:"currentValue"`
	}
	decode(t, f.invoke(t, "permissionPresets/set", map[string]any{
		"request": map[string]any{"sessionId": opened.ID(), "preset": "danger-full-access"},
	}).mustSucceed(t), &answer)
	if answer.CurrentValue != "danger-full-access" {
		t.Fatalf("currentValue = %q, want danger-full-access", answer.CurrentValue)
	}

	state := session.FoldPermission(opened.Events())
	if state.Preset != session.PresetDangerFull || state.Sandbox != session.SandboxDangerFull || state.Approval != session.ApprovalNever {
		t.Fatalf("folded permission = %+v, want danger-full-access / never", state)
	}
	after := countPermissionRows(opened.Events())
	for _, typ := range []string{session.EventPermissionPreset, session.EventSandboxMode, session.EventApprovalPolicy} {
		if after[typ] != before[typ]+1 {
			t.Fatalf("%s rows = %d, want %d", typ, after[typ], before[typ]+1)
		}
	}
}

func countPermissionRows(events []session.Event) map[string]int {
	counts := map[string]int{}
	for _, event := range events {
		switch event.Type {
		case session.EventPermissionPreset, session.EventSandboxMode, session.EventApprovalPolicy:
			counts[event.Type]++
		}
	}
	return counts
}

// midTurnModel blocks its first response until released, then asks for a file
// to be created inside the session workspace; every later response ends the
// turn. It records each request body so the test can see the runtime context the
// next step carries.
type midTurnModel struct {
	release chan struct{}

	mu     sync.Mutex
	calls  int
	bodies []string
}

func (m *midTurnModel) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	m.mu.Lock()
	m.calls++
	call := m.calls
	m.bodies = append(m.bodies, string(body))
	m.mu.Unlock()
	if call == 1 {
		select {
		case <-m.release:
		case <-r.Context().Done():
			return
		case <-time.After(10 * time.Second):
			return
		}
		args, _ := json.Marshal(`{"file_path":"midturn.txt","content":"ok"}`)
		w.Header().Set("Content-Type", "text/event-stream")
		frame := `{"model":"fake-model","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-write","type":"function","function":{"name":"write","arguments":` + string(args) + `}}]}}]}` + "\n\n"
		_, _ = w.Write([]byte("data: " + frame))
		_, _ = w.Write([]byte(`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}` + "\n\n"))
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	answer, _ := json.Marshal("done")
	_, _ = w.Write([]byte(`data: {"model":"fake-model","choices":[{"delta":{"content":` + string(answer) + `}}]}` + "\n\n"))
	_, _ = w.Write([]byte("data: [DONE]\n\n"))
}

// newPermissionFixture is newBlockingFixture with a scripted model. Its cleanup
// order matches: the release must run before the model's Close.
func newPermissionFixture(t *testing.T, handler http.Handler) *fixture {
	t.Helper()
	model := httptest.NewServer(handler)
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
		// The scripted model counts calls as steps; a title call would be one more.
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

// TestPermissionSetWhileRunningAppliesToLaterToolCalls is the acceptance test
// for the mid-turn effect: a session starts read-only, a turn blocks in its
// first model response, the test changes the gear to workspace-write while the
// turn is running, and the write the model asks for after the release lands.
// Under read-only that write is refused (TestReadOnlyRefusesEveryWrite), so the
// file's presence proves the same turn's later tool call used the new gear.
func TestPermissionSetWhileRunningAppliesToLaterToolCalls(t *testing.T) {
	block := make(chan struct{})
	model := &midTurnModel{release: block}
	f := newPermissionFixture(t, model)
	var once sync.Once
	release := func() { once.Do(func() { close(block) }) }
	// Registered after the fixture's cleanups, so it runs first (LIFO).
	t.Cleanup(release)

	if err := os.MkdirAll(filepath.Join(f.root, "project"), 0o755); err != nil {
		t.Fatal(err)
	}
	opened := f.createSession(t)
	f.invoke(t, "permissionPresets/set", map[string]any{
		"sessionId": opened.ID(), "preset": "read-only",
	}).mustSucceed(t)
	if state := session.FoldPermission(opened.Events()); state.Sandbox != session.SandboxReadOnly {
		t.Fatalf("starting permission = %+v, want read-only", state)
	}

	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(),
			"content":   []map[string]any{{"type": "text", "text": "write a file"}},
		},
	}).mustSucceed(t)
	deadline := time.Now().Add(5 * time.Second)
	for !f.runner.Busy(opened.ID()) && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if !f.runner.Busy(opened.ID()) {
		t.Fatal("the turn never started")
	}

	f.invoke(t, "permissionPresets/set", map[string]any{
		"request": map[string]any{"sessionId": opened.ID(), "preset": "workspace-write"},
	}).mustSucceed(t)

	release()
	waitForTurnEnds(t, opened, 1, 10*time.Second)

	target := filepath.Join(f.root, "project", "midturn.txt")
	body, err := os.ReadFile(target)
	if err != nil || string(body) != "ok" {
		t.Fatalf("write under the mid-turn gear = %q (err=%v), want ok", string(body), err)
	}

	model.mu.Lock()
	bodies := append([]string(nil), model.bodies...)
	model.mu.Unlock()
	if len(bodies) < 2 {
		t.Fatalf("model requests = %d, want at least 2", len(bodies))
	}
	if !strings.Contains(bodies[1], "Current DSH file policy: workspace-write") {
		t.Fatalf("the next step's runtime context did not state the new policy: %.400q", bodies[1])
	}
}
