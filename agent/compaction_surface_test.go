package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestCompactionShadowedSeqsAreSurfaceNodes pins DSH's replacement payload
// (compaction-basic/src/region.ts: shadowedSeqs is the surface-node slice): the
// numeric span between the endpoints also holds step/start, request/header and
// tool calls, and none of those belong in the list.
func TestCompactionShadowedSeqsAreSurfaceNodes(t *testing.T) {
	runner, opened := thresholdFixture(t, 8_000, 0)
	runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		return "a summary", nil
	})
	// A transcript that looks like a real one: bookkeeping rows between the
	// surface nodes the range covers.
	for i := 0; i < 8; i++ {
		if _, err := opened.Append(session.EventStepStart, map[string]any{"turn": 1, "step": i + 1}); err != nil {
			t.Fatal(err)
		}
		if _, err := opened.Append(session.EventRequestHeader, map[string]any{"header": map[string]any{}}); err != nil {
			t.Fatal(err)
		}
		if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
			"role": "user", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": strings.Repeat("x", 2_000)}},
			"source":  map[string]any{"kind": "user"},
		}); err != nil {
			t.Fatal(err)
		}
		if _, err := opened.Append(session.EventToolCall, map[string]any{"callId": "c", "name": "bash", "arguments": "{}"}); err != nil {
			t.Fatal(err)
		}
		if _, err := opened.AppendSurface(session.EventToolResult, map[string]any{
			"message": map[string]any{
				"role": "tool", "toolCallId": "c",
				"content": []any{map[string]any{"type": "text", "text": strings.Repeat("y", 1_000)}},
			},
			"turn": 1, "step": i + 1,
		}); err != nil {
			t.Fatal(err)
		}
	}
	budget := runner.compactionBudget(opened)
	if budget == nil {
		t.Fatal("no budget")
	}
	if _, err := runner.compactSurface(context.Background(), opened, budget, nil, ""); err != nil {
		t.Fatalf("compactSurface: %v", err)
	}
	bySeq := map[int64]session.Event{}
	for _, event := range opened.Events() {
		bySeq[event.Seq] = event
	}
	found := false
	for _, event := range opened.Events() {
		if event.Type != session.EventCompactionSummary {
			continue
		}
		found = true
		var stored struct {
			ShadowedSeqs []int64 `json:"shadowedSeqs"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			t.Fatal(err)
		}
		if len(stored.ShadowedSeqs) == 0 {
			t.Fatal("no shadowed seqs")
		}
		for _, seq := range stored.ShadowedSeqs {
			node, ok := bySeq[seq]
			if !ok {
				t.Fatalf("shadowed seq %d is not an event", seq)
			}
			if !session.SurfaceType(node.Type) {
				t.Fatalf("shadowed seq %d is a %s, not a surface node", seq, node.Type)
			}
		}
	}
	if !found {
		t.Fatal("no compaction/summary row")
	}
}
