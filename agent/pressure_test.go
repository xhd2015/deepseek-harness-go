package agent

import (
	"context"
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
	pressure, source := runner.pressureTokens(opened)
	if pressure != billed || source != "usage" {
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
	pressure, source := runner.pressureTokens(opened)
	if source != "estimated" || pressure != runner.requestFrameTokens(opened) {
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
