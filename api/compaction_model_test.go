package api

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

type apiModelRecorder struct {
	mu     sync.Mutex
	models []string
}

func (m *apiModelRecorder) record(model string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.models = append(m.models, model)
}

func (m *apiModelRecorder) askCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.models)
}

func writeAnthropicSummarySSE(w http.ResponseWriter, text string) {
	w.Header().Set("Content-Type", "text/event-stream")
	quoted, _ := json.Marshal(text)
	events := []string{
		`{"type":"message_start","message":{"model":"m"}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":` + string(quoted) + `}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7,"input_tokens":900}}`,
		`{"type":"message_stop"}`,
	}
	for _, event := range events {
		_, _ = w.Write([]byte("event: test\ndata: " + event + "\n\n"))
	}
}

// newCompactionModelFixture is newFixture with a multi-model catalog and the
// production route-aware summarizer installed, so a request can prove which
// model the compaction actually called.
func newCompactionModelFixture(t *testing.T, models ...string) (*fixture, map[string]*apiModelRecorder) {
	t.Helper()
	recorders := map[string]*apiModelRecorder{}
	clients := map[string]*llm.Client{}
	catalogModels := make([]modelconfig.Model, 0, len(models))
	for _, name := range models {
		recorder := &apiModelRecorder{}
		recorders[name] = recorder
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body struct {
				Model string `json:"model"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			recorder.record(body.Model)
			writeAnthropicSummarySSE(w, "summary from "+name)
		}))
		t.Cleanup(server.Close)
		clients["p\x00"+name] = llm.New(llm.Config{
			BaseURL: server.URL, APIKey: "k", Model: name, Protocol: llm.ProtocolAnthropicMessages,
		})
		catalogModels = append(catalogModels, modelconfig.Model{ID: name, Name: name, ContextWindow: 200_000})
	}
	catalog := &modelconfig.Catalog{
		Default: modelconfig.Selection{Provider: "p", Model: models[0]},
		Providers: []modelconfig.Provider{{
			ID: "p", Name: "p", Protocol: "anthropic-messages", Models: catalogModels,
		}},
	}
	root := t.TempDir()
	store, err := session.NewStore(filepath.Join(root, "sessions"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	dshHome := filepath.Join(root, ".dsh-go")
	runner := agent.New(agent.Config{
		Clients:              clients,
		Catalog:              catalog,
		Store:                store,
		DSHHome:              dshHome,
		Compaction:           &agent.CompactionConfig{},
		DisableTitleProvider: true,
	})
	t.Cleanup(runner.Close)
	runner.SetSummarizeRouteCall(runner.SummarizeSpanCallWithRoute)
	cwd := filepath.Join(root, "project")
	service := New(Config{
		Store:       store,
		Runner:      runner,
		DefaultCwd:  cwd,
		AgentPreset: "std-no-subagent",
		HomeDir:     root,
		DSHHome:     dshHome,
	})
	return &fixture{service: service, store: store, runner: runner, root: root}, recorders
}

func addAnsweredModel(t *testing.T, opened *session.Session, provider, model string) {
	t.Helper()
	if _, err := opened.AppendSurface(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"id": session.NewID(), "role": "assistant",
			"content": []any{map[string]any{"type": "text", "text": "an old answer"}},
			"source":  map[string]any{"provider": provider, "model": model},
		},
	}); err != nil {
		t.Fatal(err)
	}
}

func addSelectedModel(t *testing.T, opened *session.Session, provider, model string) {
	t.Helper()
	if _, err := opened.Append(session.EventModelSelection, session.ModelSelection{
		Provider: provider, Model: model,
	}); err != nil {
		t.Fatal(err)
	}
}

func compactionSummaryModel(t *testing.T, opened *session.Session) string {
	t.Helper()
	model := ""
	saw := false
	for _, event := range opened.Events() {
		if event.Type != session.EventCompactionSummary {
			continue
		}
		var stored struct {
			Model string `json:"model"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			t.Fatalf("decode summary: %v", err)
		}
		model = stored.Model
		saw = true
	}
	if !saw {
		t.Fatal("no compaction summary was written")
	}
	return model
}

// TestSessionCompactAcceptsModelSelection: session/compact carries an optional
// model suggestion to the summarizer and records it on compaction/summary.
func TestSessionCompactAcceptsModelSelection(t *testing.T) {
	f, recorders := newCompactionModelFixture(t, "answered", "selected", "suggested")
	opened := f.createSession(t)
	fillPressured(t, opened)
	addAnsweredModel(t, opened, "p", "answered")
	addSelectedModel(t, opened, "p", "selected")

	f.invoke(t, "session/compact", map[string]any{
		"request": map[string]any{
			"sessionId":      opened.ID(),
			"modelSelection": map[string]any{"provider": "p", "model": "suggested"},
		},
	}).mustSucceed(t)

	if got := recorders["suggested"].askCount(); got != 1 {
		t.Fatalf("suggested model requests = %d, want 1", got)
	}
	if got := recorders["answered"].askCount(); got != 0 {
		t.Fatalf("answered model requests = %d, want 0", got)
	}
	if got := compactionSummaryModel(t, opened); got != "suggested" {
		t.Fatalf("summary model = %q, want suggested", got)
	}
}

// TestCommandsExecuteCompactAcceptsModelSelection: `/compact` over commands/execute
// accepts the same suggestion and keeps its command lifecycle rows.
func TestCommandsExecuteCompactAcceptsModelSelection(t *testing.T) {
	f, recorders := newCompactionModelFixture(t, "answered", "selected", "suggested")
	opened := f.createSession(t)
	fillPressured(t, opened)
	addAnsweredModel(t, opened, "p", "answered")
	addSelectedModel(t, opened, "p", "selected")

	value := f.invoke(t, "commands/execute", map[string]any{
		"sessionId":      opened.ID(),
		"line":           "/compact",
		"modelSelection": map[string]any{"provider": "p", "model": "suggested"},
	}).mustSucceed(t)
	var execution struct {
		CommandID string `json:"commandId"`
		Result    struct {
			Kind string `json:"kind"`
		} `json:"result"`
	}
	if err := json.Unmarshal(value, &execution); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if execution.Result.Kind != "success" {
		t.Fatalf("result = %+v", execution.Result)
	}
	if got := recorders["suggested"].askCount(); got != 1 {
		t.Fatalf("suggested model requests = %d, want 1", got)
	}
	if got := recorders["answered"].askCount(); got != 0 {
		t.Fatalf("answered model requests = %d, want 0", got)
	}
	if got := compactionSummaryModel(t, opened); got != "suggested" {
		t.Fatalf("summary model = %q, want suggested", got)
	}
	var sawRun, sawDone bool
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventCommandRun:
			sawRun = true
		case session.EventCommandDone:
			sawDone = true
		}
	}
	if !sawRun || !sawDone {
		t.Fatalf("command lifecycle = run:%v done:%v", sawRun, sawDone)
	}
}

// TestCommandsExecuteCompactAcceptsRequestEnvelope: the wrapped `{request: ...}`
// shape resolves the session, the line and the suggestion just like the flat one.
func TestCommandsExecuteCompactAcceptsRequestEnvelope(t *testing.T) {
	f, recorders := newCompactionModelFixture(t, "answered", "selected", "suggested")
	opened := f.createSession(t)
	fillPressured(t, opened)
	addSelectedModel(t, opened, "p", "selected")

	f.invoke(t, "commands/execute", map[string]any{
		"request": map[string]any{
			"sessionId":      opened.ID(),
			"line":           "/compact",
			"modelSelection": map[string]any{"provider": "p", "model": "suggested"},
		},
	}).mustSucceed(t)
	if got := recorders["suggested"].askCount(); got != 1 {
		t.Fatalf("suggested model requests = %d, want 1", got)
	}
}

// TestCompactWithoutSuggestionUsesLastSelectedModel: an older caller that sends
// no modelSelection still gets the fixed behavior, not the old answered model.
func TestCompactWithoutSuggestionUsesLastSelectedModel(t *testing.T) {
	f, recorders := newCompactionModelFixture(t, "answered", "selected")
	opened := f.createSession(t)
	fillPressured(t, opened)
	addAnsweredModel(t, opened, "p", "answered")
	addSelectedModel(t, opened, "p", "selected")

	f.invoke(t, "commands/execute", map[string]any{
		"sessionId": opened.ID(),
		"line":      "/compact",
	}).mustSucceed(t)
	if got := recorders["selected"].askCount(); got != 1 {
		t.Fatalf("selected model requests = %d, want 1", got)
	}
	if got := recorders["answered"].askCount(); got != 0 {
		t.Fatalf("answered model requests = %d, want 0", got)
	}
	if got := compactionSummaryModel(t, opened); got != "selected" {
		t.Fatalf("summary model = %q, want selected", got)
	}
}

// TestCompactRejectsPartialModelSelection: half a route is a caller error on both
// entry points, and the rejected command leaves no orphan command/run row.
func TestCompactRejectsPartialModelSelection(t *testing.T) {
	f, _ := newCompactionModelFixture(t, "answered", "selected")
	opened := f.createSession(t)
	fillPressured(t, opened)

	f.invoke(t, "session/compact", map[string]any{
		"request": map[string]any{
			"sessionId":      opened.ID(),
			"modelSelection": map[string]any{"provider": "p"},
		},
	}).mustFail(t, CodeBadRequest)
	f.invoke(t, "commands/execute", map[string]any{
		"sessionId":      opened.ID(),
		"line":           "/compact",
		"modelSelection": map[string]any{"model": "selected"},
	}).mustFail(t, CodeBadRequest)

	for _, event := range opened.Events() {
		if event.Type == session.EventCommandRun {
			t.Fatalf("rejected command left a command/run row: %s", strings.TrimSpace(string(event.Data)))
		}
	}
}
