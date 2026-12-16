package agent

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// appendToolResult appends one tool result with the given text.
func appendToolResult(t *testing.T, opened *session.Session, text string) session.Event {
	t.Helper()
	event, err := opened.AppendSurface(session.EventToolResult, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"id": session.NewID(), "role": "tool", "toolCallId": "call-1",
			"content": []any{map[string]any{"type": "text", "text": text}},
		},
	})
	if err != nil {
		t.Fatalf("append tool result: %v", err)
	}
	return event
}

// TestPruneCutsTheMiddleOfAnOversizedResult is the shape the real log has: a
// `compaction/prune` shadow price immediately followed by a replacement.
func TestPruneCutsTheMiddleOfAnOversizedResult(t *testing.T) {
	runner := New(Config{Provider: "p", Model: "m"})
	opened := newOpenSession(t, t.TempDir())
	head := strings.Repeat("A", pruneHeadChars)
	middle := strings.Repeat("B", pruneThresholdChars)
	tail := strings.Repeat("C", pruneTailChars)
	original := appendToolResult(t, opened, head+middle+tail)

	result, err := runner.PruneSession(opened)
	if err != nil {
		t.Fatalf("prune: %v", err)
	}
	if result.Pruned != 1 {
		t.Fatalf("pruned = %d", result.Pruned)
	}
	if result.CharsRemoved <= 0 {
		t.Fatalf("chars removed = %d", result.CharsRemoved)
	}

	// The pricing event comes first, and it prices exactly the node replaced.
	events := opened.Events()
	var pruneSeq, replaceSeq int64
	for _, event := range events {
		switch event.Type {
		case session.EventCompactionPrune:
			pruneSeq = event.Seq
			var payload struct {
				ShadowedRange      session.SeqRange `json:"shadowedRange"`
				ShadowedSeqs       []int64          `json:"shadowedSeqs"`
				ShadowedTokenCount int64            `json:"shadowedTokenCount"`
			}
			if err := json.Unmarshal(event.Data, &payload); err != nil {
				t.Fatalf("decode prune: %v", err)
			}
			if payload.ShadowedRange.Start != original.Seq || payload.ShadowedRange.End != original.Seq {
				t.Fatalf("shadowed range = %+v, want seq %d", payload.ShadowedRange, original.Seq)
			}
			if len(payload.ShadowedSeqs) != 1 || payload.ShadowedSeqs[0] != original.Seq {
				t.Fatalf("shadowed seqs = %v", payload.ShadowedSeqs)
			}
			if payload.ShadowedTokenCount <= 0 {
				t.Fatalf("token count = %d", payload.ShadowedTokenCount)
			}
		case session.EventToolResult:
			if event.SurfaceOp != nil && event.SurfaceOp.IsReplace() {
				replaceSeq = event.Seq
			}
		}
	}
	if pruneSeq == 0 || replaceSeq == 0 {
		t.Fatalf("prune=%d replace=%d, want both", pruneSeq, replaceSeq)
	}
	if replaceSeq != pruneSeq+1 {
		t.Fatalf("the replacement is at %d, want right after the price at %d", replaceSeq, pruneSeq)
	}

	// The replaced node leaves the surface, and the replacement keeps both ends.
	surface := opened.Surface()
	for _, event := range surface {
		if event.Seq == original.Seq {
			t.Fatal("the original result is still on the surface")
		}
	}
	var kept string
	for _, event := range surface {
		if event.Type != session.EventToolResult {
			continue
		}
		var payload struct {
			Message struct {
				Content []struct {
					Text string `json:"text"`
				} `json:"content"`
			} `json:"message"`
		}
		if json.Unmarshal(event.Data, &payload) == nil && len(payload.Message.Content) > 0 {
			kept = payload.Message.Content[0].Text
		}
	}
	want := head + pruneMarker + tail
	if kept != want {
		t.Fatalf("replacement length = %d, want %d with the configured head and tail", len(kept), len(want))
	}
	if result.CharsRemoved != len(head+middle+tail)-len(want) {
		t.Fatalf("removed %d chars, want %d", result.CharsRemoved, len(head+middle+tail)-len(want))
	}
	again, err := runner.PruneSession(opened)
	if err != nil {
		t.Fatal(err)
	}
	if again != (PruneResult{}) || len(opened.Events()) != len(events) {
		t.Fatalf("second prune wrote a replacement: %+v", again)
	}
}

func TestPruneShortensAnOversizedPriorReplacement(t *testing.T) {
	policy := (PruneConfig{}).withDefaults()
	head := strings.Repeat("头", policy.HeadChars)
	tail := strings.Repeat("尾", policy.TailChars)
	image := map[string]any{"type": "image", "attachment": "fixture"}
	blocks := []any{
		map[string]any{"type": "text", "text": head + pruneMarker},
		image,
		map[string]any{"type": "text", "text": strings.Repeat("x", policy.HeadChars-policy.TailChars) + tail},
	}

	pruned, removed, err := pruneBlocksWith(blocks, policy)
	if err != nil || removed != policy.HeadChars-policy.TailChars {
		t.Fatalf("removed %d chars, error = %v", removed, err)
	}
	if !reflect.DeepEqual(pruned, []any{
		map[string]any{"type": "text", "text": head + pruneMarker},
		image,
		map[string]any{"type": "text", "text": tail},
	}) {
		t.Fatal("pruning changed the block order or retained the wrong text")
	}
	again, removed, err := pruneBlocksWith(pruned, policy)
	if err != nil || again != nil || removed != 0 {
		t.Fatalf("second prune should do nothing, removed %d chars, error = %v", removed, err)
	}
}

// TestPruneLeavesSmallResultsAlone avoids spending writes on nothing.
func TestPruneLeavesSmallResultsAlone(t *testing.T) {
	runner := New(Config{Provider: "p", Model: "m"})
	opened := newOpenSession(t, t.TempDir())
	appendToolResult(t, opened, "a short result")
	result, err := runner.PruneSession(opened)
	if err != nil {
		t.Fatalf("prune: %v", err)
	}
	if result.Pruned != 0 {
		t.Fatalf("pruned = %d, want none", result.Pruned)
	}
	for _, event := range opened.Events() {
		if event.Type == session.EventCompactionPrune {
			t.Fatal("a small result was priced for pruning")
		}
	}
}

func TestPruneRejectsAReplacementThatWouldExceedTheThreshold(t *testing.T) {
	runner := New(Config{Prune: PruneConfig{ThresholdChars: 100, HeadChars: 60, TailChars: 40}})
	opened := newOpenSession(t, t.TempDir())
	appendToolResult(t, opened, strings.Repeat("X", 200))
	before := len(opened.Events())
	if _, err := runner.PruneSession(opened); err == nil || !strings.Contains(err.Error(), "prune threshold") {
		t.Fatalf("prune error = %v, want an invalid budget error", err)
	}
	if len(opened.Events()) != before {
		t.Fatal("invalid pruning policy wrote to the session")
	}
}

// TestPrunePolicyIsConfigurable keeps the defaults but lets a caller move one
// number: DSH's pruner takes thresholdChars/headChars/tailChars as configuration,
// and its defaults are the ones this backend already used.
func TestPrunePolicyIsConfigurable(t *testing.T) {
	if got := (PruneConfig{}).withDefaults(); got.ThresholdChars != pruneThresholdChars ||
		got.HeadChars != pruneHeadChars || got.TailChars != pruneTailChars {
		t.Fatalf("defaults = %+v, want %d/%d/%d", got, pruneThresholdChars, pruneHeadChars, pruneTailChars)
	}
	// A result between the default threshold and a lowered one is cut only by the
	// configured policy.
	text := strings.Repeat("a", 2000)
	blocks := []any{map[string]any{"type": "text", "text": text}}
	if _, removed, err := pruneBlocksWith(blocks, PruneConfig{}.withDefaults()); err != nil || removed != 0 {
		t.Fatalf("default policy removed %d chars from %d, error = %v", removed, len(text), err)
	}
	if _, removed, err := pruneBlocksWith(blocks, PruneConfig{ThresholdChars: 1000, HeadChars: 400, TailChars: 400}); err != nil || removed == 0 {
		t.Fatalf("lowered threshold removed %d chars, error = %v", removed, err)
	}
}
