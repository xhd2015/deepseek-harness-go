package agent

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// compactionFixture builds a runner whose one route is the given server, with a
// small window so a manual compaction has a span to replace. It mirrors the
// production wiring: the model-backed summarizer installed on the runner
// (host/host.go: SetSummarizeCall).
func compactionFixture(t *testing.T, handler http.Handler) (*Runner, *session.Session) {
	t.Helper()
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	catalog := &modelconfig.Catalog{
		Default: modelconfig.Selection{Provider: "p", Model: "m"},
		Providers: []modelconfig.Provider{{
			ID: "p", Name: "p", Protocol: "anthropic-messages",
			Models: []modelconfig.Model{{ID: "m", Name: "m", ContextWindow: 8_000}},
		}},
	}
	store := newTestStore(t)
	runner := New(Config{
		Clients: map[string]*llm.Client{routeKey("p", "m"): llm.New(llm.Config{
			BaseURL: server.URL, APIKey: "k", Model: "m", Protocol: llm.ProtocolAnthropicMessages,
		})},
		Catalog:              catalog,
		Store:                store,
		Compaction:           &CompactionConfig{},
		DisableTitleProvider: true,
	})
	runner.SetSummarizeCall(runner.SummarizeSpanCall)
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
	return runner, opened
}

// summaryAnswer is one complete Anthropic Messages answer, the protocol the
// fixture route speaks.
func summaryAnswer(text string) []string {
	return []string{
		`{"type":"message_start","message":{"model":"m"}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":` + quotedJSON(text) + `}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7,"input_tokens":900}}`,
		`{"type":"message_stop"}`,
	}
}

func quotedJSON(value string) string {
	encoded, _ := json.Marshal(value)
	return string(encoded)
}

func writeSSE(w http.ResponseWriter, events []string) {
	w.Header().Set("Content-Type", "text/event-stream")
	for _, event := range events {
		_, _ = w.Write([]byte("event: test\ndata: " + event + "\n\n"))
	}
}

// routeFixture is a runner whose one route has a client but no model behind it:
// enough to answer "which route would this call go to" without making the call.
func routeFixture(t *testing.T) (*Runner, *session.Session) {
	t.Helper()
	catalog := &modelconfig.Catalog{
		Default: modelconfig.Selection{Provider: "p", Model: "m"},
		Providers: []modelconfig.Provider{{
			ID: "p", Name: "p", Protocol: "anthropic-messages",
			Models: []modelconfig.Model{{ID: "m", Name: "m", ContextWindow: 8_000}},
		}},
	}
	store := newTestStore(t)
	runner := New(Config{
		Clients: map[string]*llm.Client{routeKey("p", "m"): llm.New(llm.Config{
			BaseURL: "http://127.0.0.1:1", APIKey: "k", Model: "m", Protocol: llm.ProtocolAnthropicMessages,
		})},
		Catalog:              catalog,
		Store:                store,
		DisableTitleProvider: true,
	})
	return runner, newTestSession(t, store)
}

// TestCompactCommandNamesTheCommandOnEveryEvent: one `/compact` is one fold that
// every event of it names. DSH writes `sourceCommandId` on start, summary, end and
// the checkpoint source (compaction/src/types.ts, compaction/src/checkpoint.ts);
// when the checkpoint did not carry it, a reader projected the fold as automatic
// and the command drew a second row whose summary it could not resolve.
func TestCompactCommandNamesTheCommandOnEveryEvent(t *testing.T) {
	runner, opened := compactionFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeSSE(w, summaryAnswer("## Working state\n- a summary"))
	}))

	compacted, err := runner.CompactCommand(opened.ID(), "command-1")
	if err != nil || !compacted {
		t.Fatalf("CompactCommand = %v, %v", compacted, err)
	}

	seen := map[string]bool{}
	for _, event := range opened.Events() {
		var payload map[string]any
		if err := json.Unmarshal(event.Data, &payload); err != nil {
			t.Fatalf("decode %s: %v", event.Type, err)
		}
		switch event.Type {
		case session.EventCompactionStart, session.EventCompactionSummary, session.EventCompactionEnd:
			if got, _ := payload["sourceCommandId"].(string); got != "command-1" {
				t.Fatalf("%s sourceCommandId = %q", event.Type, got)
			}
			seen[event.Type] = true
		case session.EventUserMessage:
			source, _ := payload["source"].(map[string]any)
			if source["kind"] != "compact-checkpoint" {
				continue
			}
			if got, _ := source["sourceCommandId"].(string); got != "command-1" {
				t.Fatalf("checkpoint sourceCommandId = %q", got)
			}
			seen["checkpoint"] = true
		}
	}
	if len(seen) != 4 {
		t.Fatalf("events carrying the command = %v, want start, summary, end and checkpoint", seen)
	}
}

// TestSummarizerRefusalKeepsHistoryAndNamesTheRoute is the incident this exists
// for: a provider that refuses the replayed history with its own code. DSH records
// the attempt and folds nothing (compaction-basic/src/region.ts); the alternative
// was a placeholder that replaced 496 messages and called the result a success.
func TestSummarizerRefusalKeepsHistoryAndNamesTheRoute(t *testing.T) {
	runner, opened := compactionFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"code":"invalid_encrypted_content","message":"The encrypted content for item rs_1 could not be verified."}}`))
	}))
	before := len(opened.Surface())

	compacted, err := runner.CompactCommand(opened.ID(), "command-2")
	if compacted {
		t.Fatal("a refused summary reported a compaction")
	}
	if !errors.Is(err, ErrCompactionSummary) {
		t.Fatalf("err = %v, want ErrCompactionSummary", err)
	}

	var failure, sawSummary, sawCheckpoint bool
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventCompactionSummary:
			sawSummary = true
		case session.EventCompactionStart:
			var payload struct {
				SourceCommandID string `json:"sourceCommandId"`
			}
			_ = json.Unmarshal(event.Data, &payload)
			if payload.SourceCommandID != "command-2" {
				t.Fatalf("start sourceCommandId = %q", payload.SourceCommandID)
			}
		case session.EventCompactionEnd:
			var payload struct {
				SourceCommandID string `json:"sourceCommandId"`
				Error           string `json:"error"`
			}
			_ = json.Unmarshal(event.Data, &payload)
			if payload.SourceCommandID != "command-2" {
				t.Fatalf("end sourceCommandId = %q", payload.SourceCommandID)
			}
			if !strings.Contains(payload.Error, "summarizer call failed on p/m") {
				t.Fatalf("end error = %q, want the route that failed", payload.Error)
			}
			if !strings.Contains(payload.Error, "invalid_encrypted_content") {
				t.Fatalf("end error = %q, want the provider's code", payload.Error)
			}
			failure = true
		case session.EventUserMessage:
			var payload struct {
				Source map[string]any `json:"source"`
			}
			_ = json.Unmarshal(event.Data, &payload)
			if payload.Source["kind"] == "compact-checkpoint" {
				sawCheckpoint = true
			}
		}
	}
	if !failure {
		t.Fatal("the failed attempt was not recorded")
	}
	if sawSummary {
		t.Fatal("a refused summary wrote compaction/summary")
	}
	if sawCheckpoint {
		t.Fatal("a refused summary replaced the span with a checkpoint")
	}
	if after := len(opened.Surface()); after != before {
		t.Fatalf("surface = %d rows, want the %d it had", after, before)
	}
}

// TestCompactUnderPressureKeepsHistoryWhenTheSummarizerFails: the automatic path
// logs and continues the turn (DSH: "step compaction failed: …; continuing the
// turn"), and records the attempt so the next reading has a reason to show.
func TestCompactUnderPressureKeepsHistoryWhenTheSummarizerFails(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 0)
	runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		return "", errors.New("invalid_encrypted_content: refused")
	})
	seedAnchoredPressure(t, runner, opened, 455_118)
	before := len(opened.Surface())
	turn := int64(1)

	runner.compactUnderPressure(context.Background(), opened, &turn)

	var starts, ends, summaries, replaces int
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventCompactionStart:
			starts++
		case session.EventCompactionEnd:
			ends++
		case session.EventCompactionSummary:
			summaries++
		}
		if event.SurfaceOp != nil && event.SurfaceOp.IsReplace() {
			replaces++
		}
	}
	if starts != 1 || ends != 1 {
		t.Fatalf("start/end = %d/%d, want one recorded attempt", starts, ends)
	}
	if summaries != 0 {
		t.Fatalf("a failed automatic compaction wrote %d summaries", summaries)
	}
	if replaces != 0 {
		t.Fatalf("a failed automatic compaction wrote %d surface replacements", replaces)
	}
	if after := len(opened.Surface()); after != before {
		t.Fatalf("surface = %d rows, want the %d it had", after, before)
	}
	if _, pressed := runner.shouldCompact(opened); !pressed {
		t.Fatal("the session no longer reads as pressed after a failed compaction")
	}
}

// TestAssistantSourceNamesTheRequestedModel: DSH records the model the request
// asked for and keeps the provider's own spelling in `responseModel`
// (llm-pi-ai/src/replay.ts). Recording the reported name instead made the last
// assistant message a route no catalog could resolve, so the summarizer fell back
// to whatever was selected now and read someone else's history.
func TestAssistantSourceNamesTheRequestedModel(t *testing.T) {
	runner, opened := routeFixture(t)
	attempt := opened.BeginAssistantAttempt(1, 1)
	route := modelconfig.Route{
		Selection:     modelconfig.Selection{Provider: "p", Model: "m"},
		ContextWindow: 8_000,
	}
	if _, err := runner.appendAssistantMessage(opened, 1, 1, route, llm.Completion{
		Model: "m-reported", FinishReason: "stop", Text: "hi",
	}, []any{map[string]any{"type": "text", "text": "hi"}}, attempt, false); err != nil {
		t.Fatalf("appendAssistantMessage: %v", err)
	}
	var source struct {
		Model         string `json:"model"`
		ResponseModel string `json:"responseModel"`
	}
	found := false
	for _, event := range opened.Events() {
		if event.Type != session.EventAssistantMessage {
			continue
		}
		var payload struct {
			Message struct {
				Source json.RawMessage `json:"source"`
			} `json:"message"`
		}
		if err := json.Unmarshal(event.Data, &payload); err != nil {
			t.Fatalf("decode assistant message: %v", err)
		}
		if err := json.Unmarshal(payload.Message.Source, &source); err != nil {
			t.Fatalf("decode source: %v", err)
		}
		found = true
	}
	if !found {
		t.Fatal("no assistant message was written")
	}
	if source.Model != "m" {
		t.Fatalf("source.model = %q, want the requested id", source.Model)
	}
	if source.ResponseModel != "m-reported" {
		t.Fatalf("source.responseModel = %q, want the reported name", source.ResponseModel)
	}
	// The recorded identity is one the catalog resolves, which is what lets the
	// summarizer keep reading the route that wrote the history.
	if _, _, _, err := runner.answeredRoute(opened); err != nil {
		t.Fatalf("answeredRoute: %v", err)
	}
}

// TestAnsweredRouteKeepsReadingLegacyLogs: a log written before the identity was
// the requested one still answers — it just falls back — so an older session is
// not turned into an error by this change.
func TestAnsweredRouteKeepsReadingLegacyLogs(t *testing.T) {
	runner, opened := routeFixture(t)
	if _, err := opened.Append(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"id":      session.NewID(),
			"role":    "assistant",
			"content": []any{map[string]any{"type": "text", "text": "hi"}},
			"source":  map[string]any{"kind": "model", "provider": "p", "model": "m-reported"},
		},
	}); err != nil {
		t.Fatalf("append: %v", err)
	}
	selection, route, _, err := runner.answeredRoute(opened)
	if err != nil {
		t.Fatalf("answeredRoute: %v", err)
	}
	// The reported name does not resolve, so the fallback names the session's
	// own selection rather than failing the compaction.
	if route.Provider == "" || route.Model == "" {
		t.Fatalf("answeredRoute = %+v, want a usable route", selection)
	}
}
