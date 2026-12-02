package agent

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// imageDemandingModel refuses the first request until an image is offloaded.
type imageDemandingModel struct {
	mu     sync.Mutex
	demand int
	calls  int
}

func (m *imageDemandingModel) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.calls++
	demand := m.demand
	m.demand = 0
	m.mu.Unlock()
	if demand > 0 {
		w.WriteHeader(http.StatusBadRequest)
		body, _ := json.Marshal(map[string]any{"error": map[string]any{
			"code": "IMAGE_OFFLOAD_REQUIRED", "message": "too many images", "offloadImages": demand,
		}})
		_, _ = w.Write(body)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = w.Write([]byte("data: " + `{"choices":[{"delta":{"content":"ok"}}]}` + "\n\n"))
	_, _ = w.Write([]byte("data: " + `{"choices":[{"delta":{},"finish_reason":"stop"}]}` + "\n\n"))
	_, _ = w.Write([]byte("data: [DONE]\n\n"))
}

func (m *imageDemandingModel) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

// appendUserImage adds a user row carrying one inline image.
func appendUserImage(t *testing.T, opened *session.Session, name string, size int) int64 {
	t.Helper()
	payload := make([]byte, size)
	for i := range payload {
		payload[i] = byte(i)
	}
	event, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"role": "user",
		"id":   session.NewID(),
		"content": []any{
			map[string]any{"type": "text", "text": "look at " + name},
			map[string]any{"type": "image", "mediaType": "image/png", "data": base64.StdEncoding.EncodeToString(payload), "name": name},
		},
		"source": map[string]any{"kind": "user"},
	})
	if err != nil {
		t.Fatal(err)
	}
	return event.Seq
}

func offloadTargets(events []session.Event) []imageOffloadTarget {
	var targets []imageOffloadTarget
	for _, event := range events {
		if event.Type != session.EventImageOffload {
			continue
		}
		var stored struct {
			Targets []imageOffloadTarget `json:"targets"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		targets = append(targets, stored.Targets...)
	}
	return targets
}

// TestProactiveImageOffloadDropsTheOldest: a request over the budget is trimmed
// before it is sent, so the provider never has to reject it.
func TestProactiveImageOffloadDropsTheOldest(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	first := appendUserImage(t, opened, "old.png", 64)
	second := appendUserImage(t, opened, "new.png", 64)

	// A budget of one image forces exactly one of the two out.
	dropped, err := runner.enforceImageBudget(opened, llm.ImageBudget{MaxImages: 1, CountQuantum: 1})
	if err != nil {
		t.Fatal(err)
	}
	if dropped != 1 {
		t.Fatalf("dropped %d images, want 1", dropped)
	}
	targets := offloadTargets(opened.Events())
	if len(targets) != 1 || targets[0].Seq != first {
		t.Fatalf("targets = %+v, want the oldest message %d", targets, first)
	}
	if targets[0].Seq == second {
		t.Fatal("the newest image was dropped")
	}

	history := runner.history(opened)
	sawPlaceholder := false
	for _, message := range history {
		if strings.Contains(message.Content, "image omitted to fit request image limits") {
			sawPlaceholder = true
		}
	}
	if !sawPlaceholder {
		t.Fatal("the request carries no placeholder for the dropped image")
	}
	// The surviving image still travels.
	retained := 0
	for _, message := range history {
		retained += len(message.Images)
	}
	if retained != 1 {
		t.Fatalf("the request carries %d images, want 1", retained)
	}
}

// TestReactiveImageOffloadSpendsNoRetryBudget: the provider's demand is repaired and
// the request is resent without recording a retry, the way DSH's reaction does.
func TestReactiveImageOffloadSpendsNoRetryBudget(t *testing.T) {
	model := &imageDemandingModel{demand: 1}
	server := httptest.NewServer(model)
	t.Cleanup(server.Close)
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = opened.Close() })
	runner := New(Config{
		Client:               llm.New(llm.Config{BaseURL: server.URL, Model: "fake-model", APIKey: "k"}),
		Provider:             "fake-provider",
		Model:                "fake-model",
		DisableTitleProvider: true,
	})
	t.Cleanup(runner.Close)
	appendUserImage(t, opened, "only.png", 32)

	runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hello"}}, RPCID: "rpc-1",
	})
	waitIdle(t, runner, opened)

	if got := model.callCount(); got != 2 {
		t.Fatalf("model calls = %d, want 2 (refused, then repaired)", got)
	}
	if scheduled, started := retryEvents(opened.Events()); scheduled != 0 || started != 0 {
		t.Fatalf("the repair spent retry budget: %d/%d", scheduled, started)
	}
	if targets := offloadTargets(opened.Events()); len(targets) != 1 {
		t.Fatalf("offload targets = %+v", targets)
	}
	ended := false
	for _, event := range opened.Events() {
		if event.Type == session.EventTurnEnd {
			ended = true
		}
	}
	if !ended {
		t.Fatal("the turn did not end")
	}
}
