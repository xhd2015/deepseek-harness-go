package agent

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// newPauseFixture builds a runner whose model is scripted, so a turn can be
// driven to a real tool step and stopped there.
func newPauseFixture(t *testing.T, model *scriptedModel) (*Runner, *session.Session) {
	t.Helper()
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
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = opened.Close() })
	runner := New(Config{
		Client:   llm.New(llm.Config{BaseURL: server.URL, Model: "fake-model", APIKey: "k"}),
		Provider: "fake-provider",
		Model:    "fake-model",
		// A title call would consume the next scripted response and leave the turn
		// with prose instead of the tool call this test is about.
		DisableTitleProvider: true,
	})
	t.Cleanup(runner.Close)
	return runner, opened
}

// awaitEvent waits for one event type to appear.
func awaitEvent(t *testing.T, opened *session.Session, typ string) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		for _, event := range opened.Events() {
			if event.Type == typ {
				return
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("no %s event", typ)
}

// TestGracefulPauseStopsAtStepBoundary is the whole point of pausing "at the next
// checkpoint": a shutdown asked for while a tool runs must not cut the tool, must
// not lose its result, and must end the turn as a pause rather than a disposal.
func TestGracefulPauseStopsAtStepBoundary(t *testing.T) {
	model := &scriptedModel{bodies: []string{
		// Step 1: one tool call slow enough to ask for a pause while it runs.
		"data: " + `{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-slow","type":"function","function":{"name":"bash","arguments":"{\"command\":\"sleep 1\",\"description\":\"hold the step open so a pause lands mid-tool\"}"}}]}}]}` + "\n\n" +
			"data: " + `{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}` + "\n\n" +
			"data: [DONE]\n\n",
		// Step 2 would be reached only if the pause were ignored.
		"data: " + `{"choices":[{"delta":{"content":"second step ran"}}]}` + "\n\n" +
			"data: " + `{"choices":[{"delta":{},"finish_reason":"stop"}]}` + "\n\n" +
			"data: [DONE]\n\n",
	}}
	runner, opened := newPauseFixture(t, model)

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened,
		Content: []ContentPart{{Type: "text", Text: "go"}},
	}) {
		t.Fatal("the turn was refused")
	}
	// The tool call is committed and running: ask for the graceful pause now.
	awaitEvent(t, opened, session.EventToolCall)
	if !runner.RequestPauseAtCheckpoint(opened.ID()) {
		t.Fatal("the pause request was refused while a turn was running")
	}
	awaitEvent(t, opened, session.EventTurnEnd)

	var ended bool
	for _, event := range opened.Events() {
		if event.Type != session.EventTurnEnd {
			continue
		}
		var data struct {
			Reason struct {
				Kind   string `json:"kind"`
				Reason struct {
					Kind   string `json:"kind"`
					Reason string `json:"reason"`
				} `json:"reason"`
			} `json:"reason"`
		}
		if err := json.Unmarshal(event.Data, &data); err != nil {
			t.Fatalf("turn end data = %s: %v", event.Data, err)
		}
		if data.Reason.Kind != "aborted" || data.Reason.Reason.Kind != "hook" || data.Reason.Reason.Reason != "paused" {
			t.Fatalf("turn ended as %+v, want aborted/hook/paused", data.Reason)
		}
		ended = true
	}
	if !ended {
		t.Fatal("the turn never ended")
	}
	// The tool that was running finished and answered: a pause waits for it.
	if !hasEventOfType(opened, session.EventToolResult) {
		t.Fatal("the running tool lost its result")
	}
	// The step after the checkpoint was never requested.
	if steps := model.steps(); steps != 1 {
		t.Fatalf("the model was called %d times, want 1 (the pause stopped the turn)", steps)
	}
	// The session is idle and resumable rather than stuck.
	if runner.Busy(opened.ID()) {
		t.Fatal("the session stayed running after the pause")
	}
	if !runner.RestoreSession(opened.ID(), opened) {
		t.Fatal("a paused session did not resume")
	}
	awaitEvent(t, opened, session.EventTurnEnd)
}

// hasEventOfType reports whether the session logged one event type.
func hasEventOfType(opened *session.Session, typ string) bool {
	for _, event := range opened.Events() {
		if event.Type == typ {
			return true
		}
	}
	return false
}

// TestPauseRequestNeedsARunningTurn keeps a graceful pause from claiming work it
// did not do.
func TestPauseRequestNeedsARunningTurn(t *testing.T) {
	runner, opened := newPauseFixture(t, &scriptedModel{bodies: []string{
		"data: " + `{"choices":[{"delta":{"content":"hi"}}]}` + "\n\n" +
			"data: " + `{"choices":[{"delta":{},"finish_reason":"stop"}]}` + "\n\n" +
			"data: [DONE]\n\n",
	}})
	if runner.RequestPauseAtCheckpoint(opened.ID()) {
		t.Fatal("an idle session accepted a checkpoint pause")
	}
	if got := runner.RunningSessions(); len(got) != 0 {
		t.Fatalf("running sessions = %v, want none", got)
	}
}
