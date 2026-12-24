package agent

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestFailedTurnStopsTheQueue pins DSH's driver containment: a turn that cannot
// resolve a route ends with exactly one turn/end error, the prompt returns to the
// inbox, and run() does not re-claim it. Before this check the same prompt ran
// 464 failed turns in 2.8s.
func TestFailedTurnStopsTheQueue(t *testing.T) {
	store := newTestStore(t)
	opened := newTestSession(t, store)
	runner := New(Config{Catalog: &modelconfig.Catalog{}})
	t.Cleanup(runner.Close)

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "ping"}}, RPCID: "rpc-fail",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	starts, ends := 0, 0
	var errorData map[string]any
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventTurnStart:
			starts++
		case session.EventTurnEnd:
			ends++
			var end struct {
				Reason struct {
					Kind  string         `json:"kind"`
					Error map[string]any `json:"error"`
				} `json:"reason"`
			}
			if err := json.Unmarshal(event.Data, &end); err != nil {
				t.Fatalf("decode turn/end: %v", err)
			}
			if end.Reason.Kind != session.TurnError {
				t.Fatalf("turn/end reason kind = %q, want %q", end.Reason.Kind, session.TurnError)
			}
			errorData = end.Reason.Error
		}
	}
	if starts != 1 || ends != 1 {
		t.Fatalf("turn/start = %d, turn/end = %d, want 1 each: a failed turn must stop the queue", starts, ends)
	}
	// DSH: a plain Error (not an LlmError) records code UNKNOWN.
	if code, _ := errorData["code"].(string); code != "UNKNOWN" {
		t.Fatalf("error code = %q, want UNKNOWN", code)
	}
	message, _ := errorData["message"].(string)
	if !strings.Contains(message, "has no provider/model") || !strings.Contains(message, "record a model selection") {
		t.Fatalf("error message = %q, want the DSH no-provider/model sentence", message)
	}
	if strings.Contains(message, llm.CodeNoAdapter) {
		t.Fatalf("error message %q must not name NO_ADAPTER", message)
	}
	if got := opened.Events(session.EventModelSelection); len(got) != 0 {
		t.Fatalf("an empty catalog wrote %d model/selection event(s)", len(got))
	}
	if got := opened.Events(session.EventUserMessage); len(got) != 0 {
		t.Fatalf("a turn that failed before committing recorded %d user message(s)", len(got))
	}
	nextTurn, _ := runner.QueuedPrompts(opened)
	if len(nextTurn) != 1 {
		t.Fatalf("queued prompts = %#v, want the failed prompt still waiting", nextTurn)
	}
}

// TestFailedTurnPromptRunsWhenTheCatalogReturns: the prompt parked by a failed
// turn is the next turn's input once a route exists, under the id it was queued
// with.
func TestFailedTurnPromptRunsWhenTheCatalogReturns(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("content-type", "text/event-stream")
		_, _ = io.WriteString(w,
			"data: "+`{"choices":[{"delta":{"content":"done"}}]}`+"\n\n"+
				"data: "+`{"choices":[{"delta":{},"finish_reason":"stop"}]}`+"\n\n"+
				"data: [DONE]\n\n")
	}))
	t.Cleanup(server.Close)
	store := newTestStore(t)
	opened := newTestSession(t, store)
	runner := New(Config{Catalog: &modelconfig.Catalog{}})
	t.Cleanup(runner.Close)

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "first"}}, RPCID: "rpc-first",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)
	nextTurn, _ := runner.QueuedPrompts(opened)
	if len(nextTurn) != 1 {
		t.Fatalf("queued prompts = %#v, want the failed prompt waiting", nextTurn)
	}
	queuedID := nextTurn[0].ID

	runner.ReplaceSurface(surfaceFor(t, server.URL, "m"))
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "second"}}, RPCID: "rpc-second",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	// Only prompts carry source.kind "user": the runtime and time context
	// snapshots are user/message events too.
	var promptIDs []string
	for _, event := range opened.Events(session.EventUserMessage) {
		var data struct {
			ID     string `json:"id"`
			Source struct {
				Kind string `json:"kind"`
			} `json:"source"`
		}
		if err := json.Unmarshal(event.Data, &data); err != nil {
			t.Fatalf("decode user/message: %v", err)
		}
		if data.Source.Kind == "user" {
			promptIDs = append(promptIDs, data.ID)
		}
	}
	if len(promptIDs) != 2 {
		t.Fatalf("prompt messages = %v, want the parked prompt then the second", promptIDs)
	}
	if promptIDs[0] != queuedID {
		t.Fatalf("first committed prompt id = %q, want the queued prompt %q", promptIDs[0], queuedID)
	}
	if got := len(opened.Events(session.EventAssistantMessage)); got != 2 {
		t.Fatalf("assistant messages = %d, want 2", got)
	}
}

// TestRouteFailureCarriesDSHCode: route-resolution errors are LlmError-shaped, so
// failureOf keeps DSH's code instead of flattening to UNKNOWN.
func TestRouteFailureCarriesDSHCode(t *testing.T) {
	runner := New(Config{Catalog: &modelconfig.Catalog{}})
	t.Cleanup(runner.Close)

	_, _, err := runner.resolve(modelconfig.Selection{Provider: "gone", Model: "m"})
	var failure *llm.Failure
	if !errors.As(err, &failure) || failure.Code != llm.CodeNoAdapter {
		t.Fatalf("resolve error = %v, want a %s failure", err, llm.CodeNoAdapter)
	}
	if got := failure.Message; got != `no adapter registered for provider "gone"` {
		t.Fatalf("message = %q", got)
	}
	if got := failureOf(err)["code"]; got != llm.CodeNoAdapter {
		t.Fatalf("failureOf code = %v, want %s", got, llm.CodeNoAdapter)
	}

	catalog := &modelconfig.Catalog{
		Default: modelconfig.Selection{Provider: "p", Model: "m"},
		Providers: []modelconfig.Provider{{
			ID: "p", Name: "p", Protocol: llm.ProtocolOpenAIChat, BaseURL: "http://127.0.0.1:1",
			Models: []modelconfig.Model{{ID: "m", Name: "m", ContextWindow: modelconfig.DefaultContextWindow}},
		}},
	}
	runner.ReplaceSurface(NewSurface(catalog, nil))
	_, _, err = runner.resolve(modelconfig.Selection{Provider: "p", Model: "nope"})
	failure = nil
	if !errors.As(err, &failure) || failure.Code != llm.CodeUnknownModel {
		t.Fatalf("resolve error = %v, want a %s failure", err, llm.CodeUnknownModel)
	}
	if got := failure.Message; got != `provider "p" has no configured model "nope"` {
		t.Fatalf("message = %q", got)
	}
}
