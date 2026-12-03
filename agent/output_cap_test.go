package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// anthropicAnswer is the smallest stream that settles a turn: one text block and
// a normal stop. The point of these tests is the request, not the reply.
var anthropicAnswer = []string{
	`{"type":"message_start","message":{"model":"deepseek/deepseek-v4.1-flash","usage":{"input_tokens":11,"output_tokens":0}}}`,
	`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
	`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"done"}}`,
	`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}`,
	`{"type":"message_stop"}`,
}

// newCappedFixture runs one session over a catalog route that declares an output
// cap, and returns the runner, the session, and the bodies the fake provider saw.
func newCappedFixture(t *testing.T, maxTokens int) (*Runner, *session.Session, func() []map[string]any) {
	t.Helper()
	var (
		mu     sync.Mutex
		bodies []map[string]any
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
			return
		}
		mu.Lock()
		bodies = append(bodies, body)
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		for _, event := range anthropicAnswer {
			if _, err := w.Write([]byte("event: test\ndata: " + event + "\n\n")); err != nil {
				return
			}
		}
	}))
	t.Cleanup(server.Close)

	catalog := &modelconfig.Catalog{
		Default: modelconfig.Selection{Provider: "p", Model: "m", ReasoningEffort: "high"},
		Providers: []modelconfig.Provider{{
			ID:       "p",
			Name:     "p",
			Protocol: "anthropic-messages",
			Models: []modelconfig.Model{{
				ID:            "m",
				Name:          "m",
				MaxTokens:     maxTokens,
				ContextWindow: 1000000,
				Efforts: []modelconfig.Effort{
					{ID: "low", Name: "Low"},
					{ID: "high", Name: "High"},
					{ID: "max", Name: "Max"},
				},
			}},
		}},
	}
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	t.Cleanup(func() { _ = opened.Close() })
	runner := New(Config{
		Clients: map[string]*llm.Client{
			routeKey("p", "m"): llm.New(llm.Config{
				BaseURL:  server.URL + "/v1",
				APIKey:   "k",
				Model:    "m",
				Protocol: llm.ProtocolAnthropicMessages,
			}),
		},
		Catalog:              catalog,
		DisableTitleProvider: true,
	})
	t.Cleanup(runner.Close)
	return runner, opened, func() []map[string]any {
		mu.Lock()
		defer mu.Unlock()
		return append([]map[string]any(nil), bodies...)
	}
}

// TestTurnRequestStatesTheModelOutputCap is the regression test for a turn cut
// far below what the model can emit: the request must carry the route's declared
// capability, so the provider is asked for the whole thing.
func TestTurnRequestStatesTheModelOutputCap(t *testing.T) {
	runner, opened, bodies := newCappedFixture(t, 384000)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hi"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	sent := bodies()
	if len(sent) != 1 {
		t.Fatalf("provider saw %d requests, want 1", len(sent))
	}
	if got := sent[0]["max_tokens"]; got != float64(384000) {
		t.Fatalf("max_tokens = %v, want the route's 384000", got)
	}
	thinking, ok := sent[0]["thinking"].(map[string]any)
	if !ok {
		t.Fatalf("request has no thinking config: %v", sent[0])
	}
	if got := thinking["budget_tokens"]; got != float64(16384) {
		t.Fatalf("budget_tokens = %v, want 16384 for high", got)
	}
}

// TestRequestHeaderRecordsTheOutputCap makes the log self-diagnosing: the budget
// a turn ran under is recorded with the route, so a max-tokens ending can be
// read back instead of guessed at.
func TestRequestHeaderRecordsTheOutputCap(t *testing.T) {
	runner, opened, _ := newCappedFixture(t, 384000)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hi"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	header := eventOfType(t, opened.Events(), session.EventRequestHeader)
	var stored struct {
		Header struct {
			Config map[string]any `json:"config"`
		} `json:"header"`
	}
	decode(t, header.Data, &stored)
	if got := stored.Header.Config["maxTokens"]; got != float64(384000) {
		t.Fatalf("header config = %v, want maxTokens 384000", stored.Header.Config)
	}
}

// TestRequestHeaderOmitsAnUndeclaredOutputCap keeps the row honest for a catalog
// that declares nothing: an absent cap is not a zero-token request.
func TestRequestHeaderOmitsAnUndeclaredOutputCap(t *testing.T) {
	runner, opened, _ := newCappedFixture(t, 0)
	if err := runner.logRequestHeader(opened, modelconfig.Route{
		Selection: modelconfig.Selection{Provider: "p", Model: "m"},
	}); err != nil {
		t.Fatal(err)
	}
	header := eventOfType(t, opened.Events(), session.EventRequestHeader)
	var stored struct {
		Header struct {
			Config map[string]any `json:"config"`
		} `json:"header"`
	}
	decode(t, header.Data, &stored)
	if _, ok := stored.Header.Config["maxTokens"]; ok {
		t.Fatalf("header config stated an undeclared cap: %v", stored.Header.Config)
	}
}
