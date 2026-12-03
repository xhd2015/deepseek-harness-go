package agent

import (
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestCheckpointOnlyPriceRecognizesACheckpointSpan: a span that is only the
// checkpoint a previous compaction landed has a price, and any real message in it
// disqualifies the span.
func TestCheckpointOnlyPrice(t *testing.T) {
	checkpoint, err := session.EncodeData(map[string]any{
		"role": "user", "id": "c1",
		"content": []any{map[string]any{"type": "text", "text": strings.Repeat("x", 4_000)}},
		"source":  map[string]any{"kind": "compact-checkpoint", "compactionId": "k1"},
	})
	if err != nil {
		t.Fatal(err)
	}
	message, err := session.EncodeData(map[string]any{
		"role": "user", "id": "m1",
		"content": []any{map[string]any{"type": "text", "text": "hello"}},
		"source":  map[string]any{"kind": "user"},
	})
	if err != nil {
		t.Fatal(err)
	}
	events := []session.Event{
		{Seq: 1, Type: session.EventUserMessage, Data: checkpoint},
		{Seq: 2, Type: session.EventUserMessage, Data: message},
	}
	price, only := checkpointOnlyPrice(events, session.SeqRange{Start: 1, End: 1})
	if !only || price <= 0 {
		t.Fatalf("price = %d, only = %v", price, only)
	}
	if _, only := checkpointOnlyPrice(events, session.SeqRange{Start: 1, End: 2}); only {
		t.Fatal("a span holding a real message is not checkpoint-only")
	}
}

// TestCheckpointOnlyRefusal: re-summarizing the previous summary keeps the same
// tokens, so the pass is refused with the reason instead of spending a model call
// and reporting success.
func TestCheckpointOnlyRefusal(t *testing.T) {
	checkpoint, err := session.EncodeData(map[string]any{
		"role": "user", "id": "c1",
		"content": []any{map[string]any{"type": "text", "text": strings.Repeat("x", 4_000)}},
		"source":  map[string]any{"kind": "compact-checkpoint", "compactionId": "k1"},
	})
	if err != nil {
		t.Fatal(err)
	}
	events := []session.Event{{Seq: 1, Type: session.EventUserMessage, Data: checkpoint}}
	budget := &session.CompactionBudget{ThresholdTokens: 3_000}
	err = checkpointOnlyRefusal(events, session.SeqRange{Start: 1, End: 1}, budget, 9_000)
	if err == nil || !strings.Contains(err.Error(), "prior checkpoint") {
		t.Fatalf("err = %v, want the checkpoint-only refusal", err)
	}
	// When the checkpoint is worth more than the excess, it can still close it.
	if err := checkpointOnlyRefusal(events, session.SeqRange{Start: 1, End: 1}, budget, 3_100); err != nil {
		t.Fatalf("a checkpoint larger than the excess was refused: %v", err)
	}
}
