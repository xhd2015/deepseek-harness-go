package session

import (
	"encoding/json"
	"strings"
	"testing"
)

// TestCompactWritesTheFourEvents is the shape the page and every reader rely on.
func TestCompactWritesTheFourEvents(t *testing.T) {
	opened := newProjectionSession(t)
	for i := 0; i < 10; i++ {
		if _, err := opened.AppendSurface(EventUserMessage, map[string]any{
			"role": "user", "id": NewID(),
			"content": []any{map[string]any{"type": "text", "text": "message"}},
		}); err != nil {
			t.Fatalf("append: %v", err)
		}
	}
	events := opened.Events()
	span := SeqRange{Start: events[0].Seq, End: events[4].Seq}

	if err := opened.Compact(CompactionInput{
		CompactionID:       "compaction-1",
		Summary:            "the first five messages said hello",
		Range:              span,
		ShadowedTokenCount: 42,
		Provider:           "fake-provider",
		Model:              "fake-model",
	}); err != nil {
		t.Fatalf("compact: %v", err)
	}

	kinds := []string{}
	for _, event := range opened.Events() {
		switch event.Type {
		case EventCompactionStart, EventCompactionSummary, EventCompactionEnd:
			kinds = append(kinds, event.Type)
		}
	}
	if got := len(kinds); got != 3 {
		t.Fatalf("kinds = %v, want the start/summary/end triple", kinds)
	}
	if kinds[0] != EventCompactionStart || kinds[1] != EventCompactionSummary || kinds[2] != EventCompactionEnd {
		t.Fatalf("order = %v", kinds)
	}

	// The replacement is the event right after the summary: a reader prices it
	// from that adjacency.
	var sawReplace bool
	for _, event := range opened.Events() {
		if event.SurfaceOp != nil && event.SurfaceOp.IsReplace() {
			sawReplace = true
			if event.SurfaceOp.StartSeq != span.Start || event.SurfaceOp.EndSeq != span.End {
				t.Fatalf("replace span = %+v, want %+v", event.SurfaceOp, span)
			}
		}
	}
	if !sawReplace {
		t.Fatal("no surface replace was written")
	}

	// The surface shrinks: the replaced span is gone, the summary stands in.
	surface := opened.Surface()
	for _, event := range surface {
		if event.Seq >= span.Start && event.Seq <= span.End {
			t.Fatalf("replaced seq %d is still on the surface", event.Seq)
		}
	}
	folded := FoldCompaction(opened.Events())
	for seq := span.Start; seq <= span.End; seq++ {
		if !folded.CompactedSeqs[seq] {
			t.Fatalf("seq %d is not marked compacted", seq)
		}
	}
	if folded.Started {
		t.Fatal("the compaction was left open")
	}
}

// TestCompactRejectsEmptySummary keeps a compaction from erasing history without
// saying what replaced it.
func TestCompactRejectsEmptySummary(t *testing.T) {
	opened := newProjectionSession(t)
	if err := opened.Compact(CompactionInput{CompactionID: "x", Summary: "  ", Range: SeqRange{0, 1}}); err == nil {
		t.Fatal("an empty summary was accepted")
	}
}

// TestPruneIsModelFree proves a prune writes its own pricing event and a replace.
func TestPruneIsModelFree(t *testing.T) {
	opened := newProjectionSession(t)
	for i := 0; i < 3; i++ {
		if _, err := opened.AppendSurface(EventToolResult, map[string]any{
			"turn": 1, "step": 1,
			"message": map[string]any{"id": NewID(), "role": "tool", "toolCallId": "c", "content": []any{}},
		}); err != nil {
			t.Fatalf("append: %v", err)
		}
	}
	events := opened.Events()
	span := SeqRange{Start: events[0].Seq, End: events[1].Seq}
	if err := opened.CompactPrune(span, nil, 10, "(pruned)"); err != nil {
		t.Fatalf("prune: %v", err)
	}
	state := FoldCompaction(opened.Events())
	if !state.CompactedSeqs[span.Start] || !state.CompactedSeqs[span.End] {
		t.Fatalf("prune did not mark its span: %+v", state)
	}
}

// TestCompactionSummaryRecordsThePressure pins the diagnostic field: an automatic
// compaction states the number that admitted it, which estimator produced it, and
// the request it was anchored on.
func TestCompactionSummaryRecordsThePressure(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	opened, err := store.Create(dir, "std-no-subagent")
	if err != nil {
		t.Fatal(err)
	}
	defer opened.Close()
	if _, err := opened.Append(EventUserMessage, map[string]any{
		"role": "user", "id": "m1",
		"content": []any{map[string]any{"type": "text", "text": "hi"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := opened.Compact(CompactionInput{
		CompactionID: "c1",
		Summary:      "sum",
		Range:        SeqRange{Start: 1, End: 1},
		Pressure:     &CompactionPressure{Tokens: 491_828, Source: "usage", AnchorSeq: 7},
		Provider:     "p", Model: "m",
	}); err != nil {
		t.Fatal(err)
	}
	for _, event := range opened.Events() {
		if event.Type != EventCompactionSummary {
			continue
		}
		var stored struct {
			Pressure struct {
				Tokens    int64  `json:"tokens"`
				Source    string `json:"source"`
				AnchorSeq int64  `json:"anchorSeq"`
			} `json:"pressure"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			t.Fatal(err)
		}
		if stored.Pressure.Tokens != 491_828 || stored.Pressure.Source != "usage" || stored.Pressure.AnchorSeq != 7 {
			t.Fatalf("pressure = %+v", stored.Pressure)
		}
		return
	}
	t.Fatal("no compaction/summary row")
}

// TestCompactionSummaryRecordsWhatTheSummarizerRead makes the checkpoint's own
// coverage a durable fact. A summary that cannot name the request is either a
// summarizer bug or a replay that was cut, and only the log can tell which.
func TestCompactionSummaryRecordsWhatTheSummarizerRead(t *testing.T) {
	opened := newProjectionSession(t)
	for i := 0; i < 4; i++ {
		if _, err := opened.AppendSurface(EventUserMessage, map[string]any{
			"role": "user", "id": NewID(),
			"content": []any{map[string]any{"type": "text", "text": "message"}},
		}); err != nil {
			t.Fatal(err)
		}
	}
	events := opened.Events()
	if err := opened.Compact(CompactionInput{
		CompactionID:       "c-input",
		Summary:            "sum",
		Range:              SeqRange{Start: events[0].Seq, End: events[3].Seq},
		ShadowedTokenCount: 10,
		Provider:           "p", Model: "m",
		InputChars:     240_000,
		InputTruncated: true,
	}); err != nil {
		t.Fatal(err)
	}
	for _, event := range opened.Events() {
		if event.Type != EventCompactionSummary {
			continue
		}
		var stored struct {
			InputChars     int  `json:"inputChars"`
			InputTruncated bool `json:"inputTruncated"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			t.Fatal(err)
		}
		if stored.InputChars != 240_000 || !stored.InputTruncated {
			t.Fatalf("replay facts = %+v", stored)
		}
		return
	}
	t.Fatal("no compaction/summary row")
}

// TestCompactRefusesAnAlreadyShadowedRange: the range is chosen from a surface,
// and the write must refuse if that surface changed under it. Replacing a node a
// previous compaction shadowed would lose the summary standing in for it.
func TestCompactRefusesAnAlreadyShadowedRange(t *testing.T) {
	opened := newProjectionSession(t)
	for i := 0; i < 6; i++ {
		if _, err := opened.AppendSurface(EventUserMessage, map[string]any{
			"role": "user", "id": NewID(),
			"content": []any{map[string]any{"type": "text", "text": "msg"}},
			"source":  map[string]any{"kind": "user"},
		}); err != nil {
			t.Fatal(err)
		}
	}
	if err := opened.Compact(CompactionInput{
		CompactionID: "c1", Summary: "first", Range: SeqRange{Start: 0, End: 2},
	}); err != nil {
		t.Fatal(err)
	}
	// A caller that names a node an earlier compaction shadowed is claiming a
	// surface node that no longer exists: refuse instead of double-shadowing.
	err := opened.Compact(CompactionInput{
		CompactionID: "c2", Summary: "second", Range: SeqRange{Start: 1, End: 3},
		ShadowedSeqs: []int64{1, 2, 3},
	})
	if err == nil || !strings.Contains(err.Error(), "already shadowed") {
		t.Fatalf("error = %v, want a shadowed-range refusal", err)
	}
	// A range that merely contains a pruned node is ordinary: the replacement
	// stands for the nodes still on the surface.
	if err := opened.Compact(CompactionInput{
		CompactionID: "c3", Summary: "third", Range: SeqRange{Start: 1, End: 4},
	}); err != nil {
		t.Fatalf("compact over a pruned range: %v", err)
	}
}

// TestCompactOverAPrunedRange: a prune inside the range is not a reason to refuse
// the compaction. The replacement stands for the nodes still on the surface, and
// the seq a prune already shadowed keeps its own replacement.
func TestCompactOverAPrunedRange(t *testing.T) {
	opened := newProjectionSession(t)
	for i := 0; i < 6; i++ {
		if _, err := opened.AppendSurface(EventUserMessage, map[string]any{
			"role": "user", "id": NewID(),
			"content": []any{map[string]any{"type": "text", "text": "msg"}},
			"source":  map[string]any{"kind": "user"},
		}); err != nil {
			t.Fatal(err)
		}
	}
	// A prune inside the range the compaction will replace.
	if err := opened.CompactPrune(SeqRange{Start: 1, End: 1}, []int64{1}, 42, "(pruned)"); err != nil {
		t.Fatal(err)
	}
	if err := opened.Compact(CompactionInput{
		CompactionID: "c1", Summary: "sum", Range: SeqRange{Start: 0, End: 3},
	}); err != nil {
		t.Fatalf("compact over a pruned range: %v", err)
	}
	for _, event := range opened.Events() {
		if event.Type != EventCompactionSummary {
			continue
		}
		var stored struct {
			ShadowedSeqs []int64 `json:"shadowedSeqs"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			t.Fatal(err)
		}
		for _, seq := range stored.ShadowedSeqs {
			if seq == 1 {
				t.Fatalf("shadowed seqs include the pruned node 1: %v", stored.ShadowedSeqs)
			}
		}
		return
	}
	t.Fatal("no compaction/summary row")
}
