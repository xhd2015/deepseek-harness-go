package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// modelRequestRecorder answers a summary request and records which model the
// request named, which is the fact these tests observe: a compaction's route is
// the model it actually asks.
type modelRequestRecorder struct {
	mu     sync.Mutex
	models []string
}

func (m *modelRequestRecorder) record(model string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.models = append(m.models, model)
}

func (m *modelRequestRecorder) askCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.models)
}

// compactionRouteFixture builds a runner with several models on one provider,
// each with its own client that records the model the summary request named.
func compactionRouteFixture(t *testing.T, defaultModel string, windows map[string]int) (*Runner, *session.Session, map[string]*modelRequestRecorder) {
	t.Helper()
	recorders := map[string]*modelRequestRecorder{}
	clients := map[string]*llm.Client{}
	models := make([]modelconfig.Model, 0, len(windows))
	for _, name := range []string{"answered", "selected", "suggested", "default"} {
		window, ok := windows[name]
		if !ok {
			continue
		}
		recorder := &modelRequestRecorder{}
		recorders[name] = recorder
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body struct {
				Model string `json:"model"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			recorder.record(body.Model)
			writeSSE(w, summaryAnswer("summary from "+name))
		}))
		t.Cleanup(server.Close)
		clients[routeKey("p", name)] = llm.New(llm.Config{
			BaseURL: server.URL, APIKey: "k", Model: name, Protocol: llm.ProtocolAnthropicMessages,
		})
		models = append(models, modelconfig.Model{ID: name, Name: name, ContextWindow: window})
	}
	catalog := &modelconfig.Catalog{
		Default: modelconfig.Selection{Provider: "p", Model: defaultModel},
		Providers: []modelconfig.Provider{{
			ID: "p", Name: "p", Protocol: "anthropic-messages", Models: models,
		}},
	}
	store := newTestStore(t)
	runner := New(Config{
		Clients:              clients,
		Catalog:              catalog,
		Store:                store,
		Compaction:           &CompactionConfig{},
		DisableTitleProvider: true,
	})
	// Production installs the route-aware summarizer (host/host.go:
	// SetSummarizeRouteCall); a legacy hook would choose its own route and hide
	// whether the compaction's choice reached the call.
	runner.SetSummarizeRouteCall(runner.SummarizeSpanCallWithRoute)
	opened := newTestSession(t, store)
	for i := 0; i < 20; i++ {
		if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
			"role": "user", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": strings.Repeat("x", 2_000)}},
			"source":  map[string]any{"kind": "user"},
		}); err != nil {
			t.Fatal(err)
		}
	}
	return runner, opened, recorders
}

func recordAnsweredModel(t *testing.T, opened *session.Session, provider, model string) {
	t.Helper()
	if _, err := opened.AppendSurface(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"id": session.NewID(), "role": "assistant",
			"content": []any{map[string]any{"type": "text", "text": "the old model's answer"}},
			"source":  map[string]any{"provider": provider, "model": model},
		},
	}); err != nil {
		t.Fatal(err)
	}
}

func selectSessionModel(t *testing.T, opened *session.Session, provider, model string) {
	t.Helper()
	if _, err := opened.Append(session.EventModelSelection, session.ModelSelection{
		Provider: provider, Model: model,
	}); err != nil {
		t.Fatal(err)
	}
}

type compactionSummaryRecord struct {
	Provider string `json:"provider"`
	Model    string `json:"model"`
}

func lastCompactionSummary(t *testing.T, opened *session.Session) compactionSummaryRecord {
	t.Helper()
	var found compactionSummaryRecord
	saw := false
	for _, event := range opened.Events() {
		if event.Type != session.EventCompactionSummary {
			continue
		}
		if err := json.Unmarshal(event.Data, &found); err != nil {
			t.Fatalf("decode compaction/summary: %v", err)
		}
		saw = true
	}
	if !saw {
		t.Fatal("no compaction/summary event was written")
	}
	return found
}

func lastCompactionBudget(t *testing.T, opened *session.Session) session.CompactionBudget {
	t.Helper()
	var found session.CompactionBudget
	saw := false
	for _, event := range opened.Events() {
		if event.Type != session.EventCompactionStart {
			continue
		}
		var stored struct {
			Budget *session.CompactionBudget `json:"budget"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			t.Fatalf("decode compaction/start: %v", err)
		}
		if stored.Budget != nil {
			found = *stored.Budget
			saw = true
		}
	}
	if !saw {
		t.Fatal("no compaction budget was recorded")
	}
	return found
}

// TestManualCompactUsesSuggestedModel: a manual compaction handed a model
// suggestion summarizes on that model, its budget window follows that model, and
// compaction/summary records it.
func TestManualCompactUsesSuggestedModel(t *testing.T) {
	runner, opened, recorders := compactionRouteFixture(t, "answered", map[string]int{
		"answered": 12_000, "selected": 12_000, "suggested": 16_000,
	})
	recordAnsweredModel(t, opened, "p", "answered")
	selectSessionModel(t, opened, "p", "selected")

	compacted, err := runner.Compact(opened.ID(), CompactOptions{
		Model: &modelconfig.Selection{Provider: "p", Model: "suggested"},
	})
	if err != nil || !compacted {
		t.Fatalf("Compact = %v, %v", compacted, err)
	}
	if got := recorders["suggested"].askCount(); got != 1 {
		t.Fatalf("suggested model requests = %d, want 1", got)
	}
	if got := recorders["selected"].askCount(); got != 0 {
		t.Fatalf("selected model requests = %d, want 0", got)
	}
	if got := recorders["answered"].askCount(); got != 0 {
		t.Fatalf("answered model requests = %d, want 0", got)
	}
	summary := lastCompactionSummary(t, opened)
	if summary.Provider != "p" || summary.Model != "suggested" {
		t.Fatalf("summary route = %+v, want p/suggested", summary)
	}
	budget := lastCompactionBudget(t, opened)
	if budget.ContextWindowTokens != 16_000 {
		t.Fatalf("budget window = %d, want the suggested model's 16000", budget.ContextWindowTokens)
	}
	if !strings.Contains(budget.WindowSource, "suggested model") {
		t.Fatalf("window source = %q, want it to name the suggested model", budget.WindowSource)
	}
}

// TestManualCompactUsesLastSelectedModelNotAnswered is the reported failure: the
// user switched away from a failing model, and `/compact` kept calling the model
// that last answered (the failing one), so the session could never recover.
func TestManualCompactUsesLastSelectedModelNotAnswered(t *testing.T) {
	runner, opened, recorders := compactionRouteFixture(t, "default", map[string]int{
		"answered": 12_000, "selected": 12_000, "default": 12_000,
	})
	recordAnsweredModel(t, opened, "p", "answered")
	selectSessionModel(t, opened, "p", "selected")

	compacted, err := runner.CompactCommand(opened.ID(), "")
	if err != nil || !compacted {
		t.Fatalf("CompactCommand = %v, %v", compacted, err)
	}
	if got := recorders["selected"].askCount(); got != 1 {
		t.Fatalf("selected model requests = %d, want 1", got)
	}
	if got := recorders["answered"].askCount(); got != 0 {
		t.Fatalf("answered (old) model requests = %d, want 0", got)
	}
	summary := lastCompactionSummary(t, opened)
	if summary.Provider != "p" || summary.Model != "selected" {
		t.Fatalf("summary route = %+v, want p/selected", summary)
	}
	budget := lastCompactionBudget(t, opened)
	if budget.WindowSource != "session model p/selected" {
		t.Fatalf("window source = %q", budget.WindowSource)
	}
}

// TestAutoCompactionUsesLastSelectedModel: pressure compaction runs before the
// new model has answered anything, so it must take the session's selection rather
// than the model that last answered.
func TestAutoCompactionUsesLastSelectedModel(t *testing.T) {
	runner, opened, recorders := compactionRouteFixture(t, "default", map[string]int{
		"answered": 12_000, "selected": 12_000, "default": 12_000,
	})
	recordAnsweredModel(t, opened, "p", "answered")
	selectSessionModel(t, opened, "p", "selected")

	turn := int64(1)
	if err := runner.compactUnderPressure(context.Background(), opened, &turn); err != nil {
		t.Fatalf("compactUnderPressure: %v", err)
	}
	if got := recorders["selected"].askCount(); got != 1 {
		t.Fatalf("selected model requests = %d, want 1", got)
	}
	if got := recorders["answered"].askCount(); got != 0 {
		t.Fatalf("answered (old) model requests = %d, want 0", got)
	}
	summary := lastCompactionSummary(t, opened)
	if summary.Model != "selected" {
		t.Fatalf("summary model = %q, want selected", summary.Model)
	}
}

// TestCompactionFallsBackToAnsweredRouteWithoutSelection keeps logs that never
// recorded a model/selection measurable on the route that answered them.
func TestCompactionFallsBackToAnsweredRouteWithoutSelection(t *testing.T) {
	runner, opened, recorders := compactionRouteFixture(t, "default", map[string]int{
		"answered": 12_000, "default": 12_000,
	})
	recordAnsweredModel(t, opened, "p", "answered")

	compacted, err := runner.CompactCommand(opened.ID(), "")
	if err != nil || !compacted {
		t.Fatalf("CompactCommand = %v, %v", compacted, err)
	}
	if got := recorders["answered"].askCount(); got != 1 {
		t.Fatalf("answered model requests = %d, want 1", got)
	}
	if got := recorders["default"].askCount(); got != 0 {
		t.Fatalf("catalog default requests = %d, want 0", got)
	}
	summary := lastCompactionSummary(t, opened)
	if summary.Model != "answered" {
		t.Fatalf("summary model = %q, want answered", summary.Model)
	}
}

// TestUnusableModelSuggestionFallsBackToSessionSelection: the suggestion is
// advisory; a route the catalog does not know does not fail the compaction.
func TestUnusableModelSuggestionFallsBackToSessionSelection(t *testing.T) {
	runner, opened, recorders := compactionRouteFixture(t, "default", map[string]int{
		"answered": 12_000, "selected": 12_000, "default": 12_000,
	})
	recordAnsweredModel(t, opened, "p", "answered")
	selectSessionModel(t, opened, "p", "selected")

	compacted, err := runner.Compact(opened.ID(), CompactOptions{
		Model: &modelconfig.Selection{Provider: "p", Model: "missing"},
	})
	if err != nil || !compacted {
		t.Fatalf("Compact = %v, %v", compacted, err)
	}
	if got := recorders["selected"].askCount(); got != 1 {
		t.Fatalf("selected model requests = %d, want 1", got)
	}
	summary := lastCompactionSummary(t, opened)
	if summary.Model != "selected" {
		t.Fatalf("summary model = %q, want selected", summary.Model)
	}
}

// TestCompactionRejectsPartialModelSuggestion keeps half a route from being
// silently dropped: a caller that named a provider but no model has a bug.
func TestCompactionRejectsPartialModelSuggestion(t *testing.T) {
	runner, opened, _ := compactionRouteFixture(t, "answered", map[string]int{"answered": 12_000})
	if _, err := runner.Compact(opened.ID(), CompactOptions{
		Model: &modelconfig.Selection{Provider: "p"},
	}); err == nil || !strings.Contains(err.Error(), "both provider and model") {
		t.Fatalf("Compact with half a route = %v", err)
	}
}
