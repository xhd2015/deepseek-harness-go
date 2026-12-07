package agent

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestRequestContextRecordsTheResolvedWindow pins what a context panel reads.
//
// The row used to omit contextWindow when the route declared none, so the panel
// kept dividing by the previous route's number while compaction used another.
// A window the reader cannot see is not a detail: it is the denominator of every
// percentage on the page.
func TestRequestContextRecordsTheResolvedWindow(t *testing.T) {
	model := &scriptedModel{bodies: []string{
		"data: " + `{"choices":[{"delta":{"content":"done"}}]}` + "\n\n" +
			"data: " + `{"choices":[{"delta":{},"finish_reason":"stop"}]}` + "\n\n" +
			"data: [DONE]\n\n",
	}}
	server := httptest.NewServer(model)
	t.Cleanup(server.Close)

	catalog := &modelconfig.Catalog{
		Default:              modelconfig.Selection{Provider: "p", Model: "undeclared"},
		DefaultContextWindow: modelconfig.DefaultLiveContextWindow,
		DefaultMaxTokens:     modelconfig.DefaultLiveMaxTokens,
		Providers: []modelconfig.Provider{{
			ID: "p", Protocol: llm.ProtocolOpenAIChat, BaseURL: server.URL, APIKey: "k",
			Models: []modelconfig.Model{{ID: "undeclared"}},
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
		Catalog:  catalog,
		Clients:  map[string]*llm.Client{routeKey("p", "undeclared"): llm.New(llm.Config{BaseURL: server.URL, Model: "undeclared", APIKey: "k"})},
		Provider: "p", Model: "undeclared", Store: store,
	})
	t.Cleanup(runner.Close)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hi"}}, RPCID: "rpc-win",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	var found bool
	for _, event := range opened.Events() {
		if event.Type != session.EventRequestContext {
			continue
		}
		found = true
		var row struct {
			ContextWindow int `json:"contextWindow"`
		}
		if err := json.Unmarshal(event.Data, &row); err != nil {
			t.Fatalf("context row: %v", err)
		}
		if row.ContextWindow != modelconfig.DefaultLiveContextWindow {
			t.Fatalf("contextWindow = %d, want the resolved %d", row.ContextWindow, modelconfig.DefaultLiveContextWindow)
		}
	}
	if !found {
		t.Fatal("no request/context row was recorded")
	}
}
