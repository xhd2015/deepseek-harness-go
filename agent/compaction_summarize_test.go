package agent

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestSummarizerFailureKeepsHistoryAndRecordsTheAttempt is DSH's behaviour for a
// summary the model could not write: the fold does not happen, every message
// stays in place, and the attempt is in the log with its reason.
func TestSummarizerFailureKeepsHistoryAndRecordsTheAttempt(t *testing.T) {
	store := newTestStore(t)
	runner := New(Config{
		Catalog: budgetCatalog(), Provider: "big", Model: "big-model", Store: store,
		Compaction: &CompactionConfig{ContextWindowTokens: 200000},
	})
	runner.SetSummarizer(func(ctx context.Context, opened *session.Session, span session.SeqRange) (string, error) {
		return "", errors.New("summarizer exploded")
	})
	opened := newTestSession(t, store)
	for i := 0; i < 20; i++ {
		if _, err := opened.Append(session.EventUserMessage, map[string]any{
			"content": []map[string]any{{"type": "text", "text": strings.Repeat("x", 2000)}},
		}); err != nil {
			t.Fatal(err)
		}
	}
	before := len(opened.Events())
	budget := &session.CompactionBudget{ContextWindowTokens: 100000, RetainTokens: 500, ThresholdTokens: 80000, WindowSource: "test"}
	compacted, err := runner.compactSurface(context.Background(), opened, budget, nil, "")
	if err == nil || !errors.Is(err, ErrCompactionSummary) {
		t.Fatalf("a summarizer failure must surface as ErrCompactionSummary, got %v", err)
	}
	if compacted {
		t.Fatal("a failed summarizer must not report a compaction")
	}
	var start, end int
	for _, event := range opened.Events()[before:] {
		switch event.Type {
		case session.EventCompactionSummary:
			t.Fatalf("a failed attempt must not write a summary: %s", event.Data)
		case session.EventUserMessage:
			t.Fatalf("a failed attempt must not replace the span: %s", event.Data)
		case session.EventCompactionStart:
			start++
		case session.EventCompactionEnd:
			end++
			if !strings.Contains(string(event.Data), "summarizer exploded") {
				t.Fatalf("compaction/end must name the failure: %s", event.Data)
			}
		}
	}
	if start != 1 || end != 1 {
		t.Fatalf("a failed attempt must record start+end, got start=%d end=%d", start, end)
	}
}

// replayFixture is a session whose surface is exactly the given user messages.
// It returns the runner, the session, and a span covering all of them.
func replayFixture(t *testing.T, texts ...string) (*Runner, *session.Session, session.SeqRange) {
	t.Helper()
	store := newTestStore(t)
	runner := New(Config{Store: store})
	opened := newTestSession(t, store)
	span := session.SeqRange{}
	for i, text := range texts {
		event, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
			"role": "user", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": text}},
		})
		if err != nil {
			t.Fatalf("append user message: %v", err)
		}
		if i == 0 {
			span.Start = event.Seq
		}
		span.End = event.Seq
	}
	return runner, opened, span
}

// replayTexts is the message contents one replay sent, system head excluded.
func replayTexts(replayed []llm.Message) []string {
	texts := make([]string, 0, len(replayed))
	for _, message := range replayed {
		if message.Role == "system" {
			continue
		}
		texts = append(texts, message.Content)
	}
	return texts
}

// TestSpanReplayCoversTheWholeSpanOnABigWindow is the regression this exists for:
// a 575k-token span on a 1M-window model was replayed as its last 120k characters,
// so every human turn in it -- including the request that started the work -- never
// reached the summarizer, and the checkpoint it wrote said the ask was lost.
func TestSpanReplayCoversTheWholeSpanOnABigWindow(t *testing.T) {
	ask := "ASK: why does the app keep showing this dialog? " + strings.Repeat("a", 1000)
	runner, opened, span := replayFixture(t, ask, strings.Repeat("b", 800_000), strings.Repeat("c", 800_000), strings.Repeat("d", 800_000))
	replayed, truncated, chars := runner.spanReplay(opened, span, 1_000_000)
	if truncated {
		t.Fatalf("a 1M window replayed only %d of the span's characters", chars)
	}
	texts := replayTexts(replayed)
	if len(texts) != 4 {
		t.Fatalf("replayed %d messages, want all 4", len(texts))
	}
	if !strings.Contains(texts[0], "ASK: why does the app keep showing this dialog?") {
		t.Fatalf("the request is missing from the replay: %q", texts[0][:80])
	}
}

// TestSpanReplayKeepsBothEndsWhenTheWindowIsSmall pins the rule for a span the
// route cannot hold: the head survives because the ask lives there, the newest
// messages survive because the retained tail continues from them, and the gap says
// so instead of reading as continuity.
func TestSpanReplayKeepsBothEndsWhenTheWindowIsSmall(t *testing.T) {
	ask := "ASK: find the source of the popup"
	runner, opened, span := replayFixture(t, ask, strings.Repeat("b", 800_000), strings.Repeat("c", 800_000), "NEWEST: the popup is triggered by the poller")
	replayed, truncated, _ := runner.spanReplay(opened, span, 32_000)
	if !truncated {
		t.Fatal("a 32k window replayed a 1.6MB span whole")
	}
	texts := replayTexts(replayed)
	if !strings.Contains(texts[0], ask) {
		t.Fatalf("the request was cut from the head: %q", texts[0][:60])
	}
	if last := texts[len(texts)-1]; !strings.Contains(last, "NEWEST") {
		t.Fatalf("the newest message was cut: %q", last[:60])
	}
	var gap bool
	for _, text := range texts {
		if strings.Contains(text, "omitted here") {
			gap = true
		}
	}
	if !gap {
		t.Fatal("a cut replay must say that the middle was omitted")
	}
}

// TestSpanReplayIsTheRequestPrefix is the cache contract, and the reason this file
// stopped rendering the span itself.
//
// The summary call is only cheap when its prompt is the last request's prefix: the
// provider caches that prefix, so any difference -- a tool result flattened into a
// user message, a dropped tool call, a missing image, an unapplied edit -- makes
// the whole prompt cold. Replaying `buildHistory` is what keeps the two identical;
// a second projection is what dropped tool calls and images from every checkpoint.
func TestSpanReplayIsTheRequestPrefix(t *testing.T) {
	store := newTestStore(t)
	runner := New(Config{Store: store})
	opened := newTestSession(t, store)
	appendUser := func(text string) session.Event {
		t.Helper()
		event, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
			"role": "user", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": text}},
		})
		if err != nil {
			t.Fatalf("append user: %v", err)
		}
		return event
	}
	first := appendUser("find the popup")
	call, err := opened.AppendSurface(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"id": session.NewID(), "role": "assistant",
			"content": []any{
				map[string]any{"type": "text", "text": "checking the poller"},
				map[string]any{"type": "tool-call", "callId": "call-1", "name": "bash", "arguments": `{"cmd":"ps"}`},
			},
		},
	})
	if err != nil {
		t.Fatalf("append assistant: %v", err)
	}
	result, err := opened.AppendSurface(session.EventToolResult, map[string]any{
		"message": map[string]any{
			"id": session.NewID(), "role": "tool", "toolCallId": "call-1",
			"content": []any{map[string]any{"type": "text", "text": "1234 ai-critic"}},
		},
	})
	if err != nil {
		t.Fatalf("append tool result: %v", err)
	}
	appendUser("now check the log")
	span := session.SeqRange{Start: first.Seq, End: result.Seq}

	request := runner.history(opened)
	replayed, _, _ := runner.spanReplay(opened, span, 1_000_000)
	if len(replayed) != len(request)-1 {
		// The span ends at the tool result, so the request's last user message is
		// the one message the replay must not carry.
		t.Fatalf("replayed %d messages, want the request's prefix of %d", len(replayed), len(request)-1)
	}
	for index := range replayed {
		left, right := request[index], replayed[index]
		if left.Role != right.Role {
			t.Fatalf("message %d role = %q, want %q", index, right.Role, left.Role)
		}
		if left.Content != right.Content {
			t.Fatalf("message %d content differs:\n request %q\n replay  %q", index, left.Content, right.Content)
		}
		if left.ToolCallID != right.ToolCallID {
			t.Fatalf("message %d toolCallId = %q, want %q", index, right.ToolCallID, left.ToolCallID)
		}
		if len(left.Blocks) != len(right.Blocks) {
			t.Fatalf("message %d blocks = %d, want %d", index, len(right.Blocks), len(left.Blocks))
		}
	}
	// And the tool result kept its own role: it is a `tool` message in the request,
	// so it has to be one here.
	var tool int
	for _, message := range replayed {
		if message.Role == "tool" {
			tool++
		}
	}
	if tool != 1 {
		t.Fatalf("replayed %d tool messages, want the one the span held", tool)
	}
	_ = call
}

// TestLastRequestToolsIsTheSchemaThatWasSent keeps the replay's tools tied to the
// durable record of what the last request actually carried.
func TestLastRequestToolsIsTheSchemaThatSent(t *testing.T) {
	store := newTestStore(t)
	runner := New(Config{Store: store})
	opened := newTestSession(t, store)
	if _, err := opened.Append(session.EventRequestHeader, map[string]any{
		"reason": "initial",
		"header": map[string]any{
			"config": map[string]any{"provider": "p", "model": "m"},
			"tools": []any{
				map[string]any{"name": "bash", "description": "run a command", "parameters": map[string]any{"type": "object"}},
			},
		},
	}); err != nil {
		t.Fatalf("append header: %v", err)
	}
	tools := runner.lastRequestTools(opened)
	if len(tools) != 1 || tools[0].Name != "bash" {
		t.Fatalf("tools = %+v, want the schema the request sent", tools)
	}
}

// TestSummaryReplayCharsFollowsTheRouteWindow keeps the budget tied to the model
// that will answer: a bigger window is a bigger read, not a fixed cap.
func TestSummaryReplayCharsFollowsTheRouteWindow(t *testing.T) {
	if got, want := summaryReplayChars(0), compactionSummaryInputChars; got != want {
		t.Fatalf("unknown window = %d, want the fallback %d", got, want)
	}
	small, big := summaryReplayChars(32_000), summaryReplayChars(1_000_000)
	if small >= big {
		t.Fatalf("budgets do not follow the window: 32k -> %d, 1M -> %d", small, big)
	}
	if small < 32_000*charsPerToken/2 {
		t.Fatalf("a 32k window may send at least half of itself: %d", small)
	}
}

// TestHistorySendsTheWholeSurface pins the removed message cap.
//
// `Config.HistoryLimit` used to drop the oldest messages from every request, and it
// dropped exactly the ones a compaction exists to keep: the ask and the constraints
// it carried. The surface is the request now -- system head plus every surface node,
// in order -- so the summarizer's prefix and the request cannot disagree about what
// the conversation is.
func TestHistorySendsTheWholeSurface(t *testing.T) {
	store := newTestStore(t)
	runner := New(Config{Store: store})
	opened := newTestSession(t, store)
	nodes := 0
	for i := 0; i < 40; i++ {
		if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
			"role": "user", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": "message " + string(rune('a'+i%26))}},
		}); err != nil {
			t.Fatalf("append: %v", err)
		}
		nodes++
	}
	messages := runner.history(opened)
	if len(messages) != nodes+1 {
		t.Fatalf("request carried %d messages, want the system head plus all %d surface nodes", len(messages), nodes)
	}
	if messages[0].Role != "system" {
		t.Fatalf("first message role = %q, want the system head", messages[0].Role)
	}
}

// A tool result replaced later in the log retains its position in a replayed span.
func TestSpanReplayKeepsLateToolResultReplacement(t *testing.T) {
	store := newTestStore(t)
	opened := newTestSession(t, store)
	runner := New(Config{Store: store})
	appendSurface := func(kind string, data any) session.Event {
		t.Helper()
		e, err := opened.AppendSurface(kind, data)
		if err != nil {
			t.Fatal(err)
		}
		return e
	}
	const callID = "call-fixture"
	call := appendSurface(session.EventAssistantMessage, map[string]any{"message": map[string]any{
		"role": "assistant", "content": []map[string]any{{"type": "tool-call", "id": callID, "name": "read", "arguments": "{}"}},
	}})
	resultMessage := func(text string) map[string]any {
		return map[string]any{"message": map[string]any{"role": "tool", "toolCallId": callID, "content": []map[string]any{{"type": "text", "text": text}}}}
	}
	result := appendSurface(session.EventToolResult, resultMessage("original"))
	end := appendSurface(session.EventUserMessage, map[string]any{"role": "user", "content": []map[string]any{{"type": "text", "text": "span end"}}})
	raw, err := session.EncodeData(resultMessage("retained tool result"))
	if err != nil {
		t.Fatal(err)
	}
	replacements, err := opened.AppendEvents([]session.Event{{Type: session.EventToolResult, Data: raw, SurfaceOp: &session.SurfaceOp{Replace: true, StartSeq: result.Seq, EndSeq: result.Seq}}})
	if err != nil {
		t.Fatal(err)
	}
	if replacements[0].Seq <= end.Seq {
		t.Fatal("fixture must append the replacement after the span endpoint")
	}
	messages, _, _ := runner.spanReplay(opened, session.SeqRange{Start: call.Seq, End: end.Seq}, 1000000)
	if len(messages) != 4 {
		t.Fatalf("got %d messages; want system, assistant, replacement result, user", len(messages))
	}
	got := messages[2]
	if got.Role != "tool" || got.ToolCallID != callID || got.Content != "retained tool result" {
		t.Fatalf("replay message 2 = %+v", got)
	}
}
