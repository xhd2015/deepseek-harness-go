package host

import (
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/schedule"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// fakeModelStream answers one chat completion with a fixed text.
func fakeModelStream(t *testing.T) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(server.Close)
	return server
}

// TestDeliverTaskQueuesThePromptAndAdvances: a due task prompts its session,
// records a receipt, and moves to the next occurrence.
func TestDeliverTaskQueuesThePromptAndAdvances(t *testing.T) {
	dir := t.TempDir()
	store, err := session.NewStore(filepath.Join(dir, "sessions"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(dir, "standard")
	if err != nil {
		t.Fatal(err)
	}
	model := fakeModelStream(t)
	runner := agent.New(agent.Config{
		Client:               llm.New(llm.Config{BaseURL: model.URL, APIKey: "k", Model: "m"}),
		Provider:             "fake",
		Model:                "m",
		Store:                store,
		DisableTitleProvider: true,
	})
	t.Cleanup(runner.Close)

	service := schedule.NewService(mustScheduleStore(t, dir))
	past := time.Now().UTC().Add(-time.Minute)
	task, err := service.Create(schedule.CreateRequest{
		Title: "Ping", Prompt: "Do the thing",
		RRULE:  "DTSTART:" + past.Format("20060102T150405Z") + "\nRRULE:FREQ=DAILY",
		Target: schedule.ChoiceThisSession, Actor: opened.ID(), Now: past,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := deliverTask(runner, store, service, task, time.Now().UTC()); err != nil {
		t.Fatalf("deliver: %v", err)
	}
	updated, err := service.View(task.Record.ID)
	if err != nil {
		t.Fatal(err)
	}
	if updated.LastDelivery == nil || updated.LastDelivery.TargetSessionID != opened.ID() {
		t.Fatalf("lastDelivery = %+v", updated.LastDelivery)
	}
	if updated.Record.At == task.Record.At {
		t.Fatal("the task did not advance")
	}
	// The prompt is in the session transcript.
	found := false
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) && !found {
		for _, event := range opened.Events() {
			if event.Type == session.EventUserMessage && strings.Contains(string(event.Data), "Do the thing") {
				found = true
			}
		}
		if !found {
			time.Sleep(20 * time.Millisecond)
		}
	}
	if !found {
		t.Fatal("the delivered prompt is not in the session")
	}
}

func mustScheduleStore(t *testing.T, dir string) *schedule.Store {
	t.Helper()
	store, err := schedule.Open(filepath.Join(dir, "storages"))
	if err != nil {
		t.Fatal(err)
	}
	return store
}
