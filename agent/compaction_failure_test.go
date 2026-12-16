package agent

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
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
			Models: []modelconfig.Model{{ID: "m", Name: "m", ContextWindow: 12_000}},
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

// TestCompactUnderPressureKeepsHistoryWhenTheSummarizerFails records the
// failed attempt and leaves the selected span available for the next turn.
func TestCompactUnderPressureKeepsHistoryWhenTheSummarizerFails(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 0)
	runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		return "", errors.New("invalid_encrypted_content: refused")
	})
	seedAnchoredPressure(t, runner, opened, 455_118)
	before := len(opened.Surface())
	turn := int64(1)

	if err := runner.compactUnderPressure(context.Background(), opened, &turn); !errors.Is(err, ErrCompactionSummary) {
		t.Fatalf("automatic compaction returned %v", err)
	}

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
	}, []any{map[string]any{"type": "text", "text": "hi"}}, attempt, false, ""); err != nil {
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

// A failed summary ends the turn instead of being retried on the next step.
//
// The old behaviour logged the failure and returned, so the next step asked the same
// route again: one session recorded 612 identical failures and 145 MB of log while the
// person watched a session that looked alive and never progressed.
func TestAFailedSummaryEndsTheTurn(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 0)
	calls := 0
	runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		calls++
		return "", &summarizerFailure{
			provider: "llm-proxy-commandcode", model: "deepseek/deepseek-v4.1-flash-from-dsh",
			code: "EMPTY_RESPONSE", raw: "(provider sent no content)",
			err: errors.New("model returned no content"),
		}
	})
	seedAnchoredPressure(t, runner, opened, 455_118)
	turn := int64(1)

	err := runner.compactUnderPressure(context.Background(), opened, &turn)
	if err == nil {
		t.Fatal("a failed summary returned no error, so the turn would continue")
	}
	if calls != 1 {
		t.Fatalf("summarizer calls = %d, want 1: the failure must end the turn, not retry it", calls)
	}
	var ends int
	for _, event := range opened.Events() {
		if event.Type == session.EventCompactionEnd {
			ends++
		}
	}
	if ends != 1 {
		t.Fatalf("compaction/end = %d, want one attempt recorded", ends)
	}
}

// The failure records what the provider actually sent, so the next diagnosis does not
// have to guess between "they sent nothing" and "this build dropped it".
func TestAFailedSummaryRecordsTheRawResponse(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 0)
	runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		return "", &summarizerFailure{
			provider: "llm-proxy-commandcode", model: "m",
			code: "EMPTY_RESPONSE", raw: "(provider sent no content)",
			err: errors.New("model returned no content"),
		}
	})
	seedAnchoredPressure(t, runner, opened, 455_118)
	turn := int64(1)

	if err := runner.compactUnderPressure(context.Background(), opened, &turn); err == nil {
		t.Fatal("expected a failure")
	}
	raw := ""
	for _, event := range opened.Events() {
		if event.Type != session.EventCompactionEnd {
			continue
		}
		var payload struct {
			RawResponse string `json:"rawResponse"`
		}
		if json.Unmarshal(event.Data, &payload) == nil {
			raw = payload.RawResponse
		}
	}
	if raw != "(provider sent no content)" {
		t.Fatalf("rawResponse = %q, want the captured stream", raw)
	}
}

// A successful compaction returns no error, so the turn continues.
func TestASuccessfulSummaryKeepsTheTurnGoing(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 0)
	runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		return "a summary", nil
	})
	seedAnchoredPressure(t, runner, opened, 455_118)
	turn := int64(1)

	if err := runner.compactUnderPressure(context.Background(), opened, &turn); err != nil {
		t.Fatalf("a successful compaction returned %v", err)
	}
}

// The summarizer must not inherit the conversation's reasoning effort.
//
// A summary is a structured transcription, not the work the person is doing, and the
// reference implementation leaves the field unset. Forwarding `high` spent the whole
// output budget on reasoning and returned empty content: 612 identical failures.
func TestTheSummaryRequestDoesNotForwardReasoningEffort(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 0)
	route := modelconfig.Route{
		Selection: modelconfig.Selection{
			Provider:        "llm-proxy-commandcode",
			Model:           "deepseek/deepseek-v4.1-flash-from-dsh",
			ReasoningEffort: "high",
		},
	}

	req := runner.summaryRequest(opened, route, nil)
	if req.ReasoningEffort != "" {
		t.Fatalf("ReasoningEffort = %q, want it unset", req.ReasoningEffort)
	}
	// The rest of the envelope still describes a compaction call on the same route.
	if req.Model != route.Model {
		t.Fatalf("Model = %q, want %q", req.Model, route.Model)
	}
	if req.Purpose != llm.PurposeCompaction {
		t.Fatalf("Purpose = %q, want compaction", req.Purpose)
	}
	if req.MaxTokens != compactionSummaryMaxTokens {
		t.Fatalf("MaxTokens = %d, want %d", req.MaxTokens, compactionSummaryMaxTokens)
	}
}

func TestCompactUnderPressureReportsOneFailedSummary(t *testing.T) {
	truncated := summaryAnswer("an incomplete checkpoint")
	truncated[len(truncated)-2] = `{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}`
	for _, tc := range []struct {
		name   string
		code   string
		events []string
	}{
		{"empty response", "EMPTY_RESPONSE", []string{
			`{"type":"message_start","message":{"model":"m"}}`,
			`{"type":"message_stop"}`,
		}},
		{"truncated summary", "MAX_TOKENS", truncated},
		{"non-shrinking summary", "summary is not smaller", summaryAnswer(strings.Repeat("x", 50_000))},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			runner, opened := compactionFixture(t, http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				calls.Add(1)
				if req.Header.Get("x-deepseek-harness-compact") != "1" {
					t.Error("sent the conversation request after compaction failed")
				}
				var request struct{ Tools []json.RawMessage }
				if err := json.NewDecoder(req.Body).Decode(&request); err != nil {
					t.Errorf("decode summary request: %v", err)
				}
				if len(request.Tools) != 1 {
					t.Errorf("summary included %d tools, want the recorded schema", len(request.Tools))
				}
				writeSSE(w, tc.events)
			}))
			if _, err := opened.Append(session.EventRequestHeader, map[string]any{
				"header": map[string]any{
					"config": map[string]any{"provider": "p", "model": "m"},
					"tools":  []llm.ToolDef{{Name: "read", Parameters: map[string]any{"type": "object"}}},
				},
			}); err != nil {
				t.Fatal(err)
			}
			err := runRetryTurn(t, runner, opened)
			if err == nil || err.Error() != "COMPACTION_FAILED" {
				t.Fatalf("turn error = %v, want COMPACTION_FAILED", err)
			}
			if calls.Load() != 1 {
				t.Fatalf("HTTP requests = %d, want one summary request", calls.Load())
			}
			var turnEnds, compactionEnds int
			for _, event := range opened.Events() {
				switch event.Type {
				case session.EventTurnEnd:
					turnEnds++
					if !strings.Contains(string(event.Data), tc.code) {
						t.Errorf("turn/end did not include the summary failure %s: %s", tc.code, event.Data)
					}
				case session.EventCompactionEnd:
					compactionEnds++
					if !strings.Contains(string(event.Data), tc.code) {
						t.Errorf("compaction/end did not record the summary failure %s: %s", tc.code, event.Data)
					}
				case session.EventCompactionSummary:
					t.Fatal("committed a checkpoint from a failed summary")
				}
			}
			if turnEnds != 1 || compactionEnds != 1 {
				t.Fatalf("turn/end = %d, compaction/end = %d; want one each", turnEnds, compactionEnds)
			}
			inbox, err := runner.inboxState(opened)
			if err != nil || len(inbox.NextTurn) != 1 {
				t.Fatalf("the opening prompt did not return to the inbox: %+v, %v", inbox, err)
			}
		})
	}
}

func TestCompactUnderPressureStopsAfterOneInsufficientCheckpoint(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 0)
	seedAnchoredPressure(t, runner, opened, 800_000)
	calls := 0
	runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		calls++
		return "summary", nil
	})
	turn := int64(1)
	err := runner.compactUnderPressure(t.Context(), opened, &turn)
	if !errors.Is(err, ErrCompactionSummary) || !strings.Contains(err.Error(), "still above threshold") {
		t.Fatalf("compaction returned %v, want an above-threshold error", err)
	}
	if calls != 1 || len(checkpoints(t, opened)) != 1 {
		t.Fatalf("want one summary call and one committed checkpoint, got %d calls", calls)
	}
}

func TestCompactReportsUnsummarizablePrefixWithoutRequestingModel(t *testing.T) {
	var calls atomic.Int32
	runner, opened := compactionFixture(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		writeSSE(w, summaryAnswer("unexpected summary"))
	}))
	oldest := opened.Surface()[0]
	if _, err := opened.Append(session.EventMessageEdit, map[string]any{
		"edits": []map[string]any{{"seq": oldest.Seq, "text": strings.Repeat("a", 60_000)}},
	}); err != nil {
		t.Fatal(err)
	}
	compacted, err := runner.CompactCommand(opened.ID(), "too-large")
	if compacted || !errors.Is(err, ErrCompactionSummary) || !strings.Contains(err.Error(), "summary input budget for a 12000-token window") {
		t.Fatalf("compact = %v, %v, want the summary input budget error", compacted, err)
	}
	if calls.Load() != 0 || len(checkpoints(t, opened)) != 0 {
		t.Fatalf("unsendable prefix caused %d HTTP requests or a checkpoint", calls.Load())
	}
}
