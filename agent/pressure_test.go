package agent

import (
	"context"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestPressurePrefersBilledUsage is the divergence this change closes: the
// heuristic undercounts a real provider by a fifth to a third, so a session can
// sit below the threshold while the next prompt is already refused.
func TestPressurePrefersBilledUsage(t *testing.T) {
	fake := &fakeModel{answer: "ok"}
	runner, opened := newTestAgent(t, fake)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hi"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	estimated := runner.requestFrameTokens(opened)
	if estimated <= 0 {
		t.Fatalf("estimate = %d", estimated)
	}
	// The provider says this request was far larger than the heuristic believes.
	// Twice the heuristic: the provider counted tokens the estimator cannot see.
	billed := estimated*2 + 1
	if _, err := opened.Append(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{"role": "assistant", "content": []any{
			map[string]any{"type": "text", "text": "ok"},
		}},
		"usage": map[string]any{"inputTokens": billed},
	}); err != nil {
		t.Fatal(err)
	}
	pressure, source, anchor := runner.pressureTokens(opened)
	_ = anchor
	if pressure < billed || source != "usage" {
		t.Fatalf("pressure = %d (%s), want the billed %d", pressure, source, billed)
	}
}

// TestPressureFallsBackToTheEstimate: before any request has answered there is
// no provider number to trust, and the heuristic is the only lower bound left.
func TestPressureFallsBackToTheEstimate(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	if _, err := opened.Append(session.EventUserMessage, map[string]any{
		"role": "user", "id": "m1",
		"content": []any{map[string]any{"type": "text", "text": "hello"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatal(err)
	}
	pressure, source, anchor := runner.pressureTokens(opened)
	if source != "estimated" || pressure != runner.requestFrameTokens(opened) || anchor != 0 {
		t.Fatalf("pressure = %d (%s), want the estimate", pressure, source)
	}
}

// TestBilledUsageSumsTheFourBuckets mirrors DSH's usageTokens: the adapter's
// input, cache read, cache write and output are disjoint, so all four count.
func TestBilledUsageSumsTheFourBuckets(t *testing.T) {
	fake := &fakeModel{answer: "ok"}
	runner, opened := newTestAgent(t, fake)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hi"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)
	if _, err := opened.Append(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{"role": "assistant", "content": []any{}},
		"usage": map[string]any{
			"inputTokens": 1000, "outputTokens": 10,
			"cacheReadTokens": 300, "cacheWriteTokens": 20,
		},
	}); err != nil {
		t.Fatal(err)
	}
	tokens, seq, ok := billedUsage(opened.Events())
	if !ok || tokens != 1330 || seq == 0 {
		t.Fatalf("billed = %d at seq %d (ok=%v), want 1330", tokens, seq, ok)
	}
}

// TestPressureAddsWhatArrivedAfterTheAnchor is the difference between DSH's
// anchor+delta and taking the larger of the two numbers: content that arrives
// after the answered request must raise the pressure even while the heuristic is
// still below the billed baseline.
func TestPressureAddsWhatArrivedAfterTheAnchor(t *testing.T) {
	fake := &fakeModel{answer: "ok"}
	runner, opened := newTestAgent(t, fake)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "first"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	// The request the provider is about to answer: the frame records what the
	// heuristic priced it at, and its usage is the anchored baseline.
	surface, system, tools := runner.requestFrameBreakdown(opened)
	anchorEstimate := surface + system + tools
	if _, err := opened.Append(session.EventRequestFrame, map[string]any{
		"model": "fake-model", "provider": "fake-provider",
		"surface": surface, "system": system, "tools": tools,
	}); err != nil {
		t.Fatal(err)
	}
	billed := anchorEstimate + 1_000_000
	if _, err := opened.Append(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{"role": "assistant", "content": []any{
			map[string]any{"type": "text", "text": "ok"},
		}},
		"usage": map[string]any{"inputTokens": billed},
	}); err != nil {
		t.Fatal(err)
	}

	before, source, anchor := runner.pressureTokens(opened)
	if source != "usage" {
		t.Fatalf("source = %q, want usage", source)
	}
	if anchor == 0 {
		t.Fatal("the reading named no anchor")
	}
	// The anchor's estimate includes the answer that request produced: the billed
	// usage paid for it, so it must not be counted twice in the delta.
	anchorEvent, ok := eventAtSeq(opened.Events(), anchor)
	if !ok {
		t.Fatalf("anchor seq %d not found", anchor)
	}
	fullAnchorEstimate := anchorEstimate + eventTokens(anchorEvent)
	if est := runner.requestFrameTokens(opened); before != billed+(est-fullAnchorEstimate) {
		t.Fatalf("pressure = %d, want billed + delta = %d", before, billed+(est-fullAnchorEstimate))
	}

	// 80,000 characters arrive (20,000 tokens plus this block's framing).
	if _, err := opened.Append(session.EventUserMessage, map[string]any{
		"role": "user", "id": "m2",
		"content": []any{map[string]any{"type": "text", "text": strings.Repeat("a", 80_000)}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatal(err)
	}
	after, _, _ := runner.pressureTokens(opened)
	if after != before+20_008 {
		t.Fatalf("pressure after the new content = %d, want %d (a max would have stayed at %d)",
			after, before+20_008, before)
	}
}
