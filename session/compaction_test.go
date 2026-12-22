package session

import (
	"encoding/json"
	"errors"
	"slices"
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
	event, err := opened.AppendSurface(EventUserMessage, map[string]any{
		"role": "user", "id": "m1",
		"content": []any{map[string]any{"type": "text", "text": "hi"}},
		"source":  map[string]any{"kind": "user"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := opened.Compact(CompactionInput{
		CompactionID: "c1",
		Summary:      "sum",
		Range:        SeqRange{Start: event.Seq, End: event.Seq},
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
	// The checkpoint occupies the first slot even though its log seq is newer
	// than the retained messages that follow it.
	checkpoint := opened.Surface()[0]
	if err := opened.Compact(CompactionInput{
		CompactionID: "c3", Summary: "third", Range: SeqRange{Start: checkpoint.Seq, End: 4},
	}); err != nil {
		t.Fatalf("compact the checkpoint and subsequent messages: %v", err)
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
	want := []int64{0, opened.Surface()[1].Seq, 2, 3}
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
		if !slices.Equal(stored.ShadowedSeqs, want) {
			t.Fatalf("shadowed seqs = %v, want %v", stored.ShadowedSeqs, want)
		}
		return
	}
	t.Fatal("no compaction/summary row")
}

// TestCompactNamesTheCommandOnEveryEvent pins DSH's `sourceCommandId` on all four
// places a manual `/compact` writes it (compaction/src/types.ts,
// compaction/src/checkpoint.ts). A reader that holds the command row knows only
// the command's identity: a fold that names it on the summary alone leaves the
// checkpoint looking automatic, so one command draws two rows and the second of
// them has no summary to open.
func TestCompactNamesTheCommandOnEveryEvent(t *testing.T) {
	opened := newProjectionSession(t)
	for i := 0; i < 4; i++ {
		if _, err := opened.AppendSurface(EventUserMessage, map[string]any{
			"role": "user", "id": NewID(),
			"content": []any{map[string]any{"type": "text", "text": "message"}},
		}); err != nil {
			t.Fatalf("append: %v", err)
		}
	}
	events := opened.Events()
	span := SeqRange{Start: events[0].Seq, End: events[2].Seq}
	if err := opened.Compact(CompactionInput{
		CompactionID:       "compaction-cmd",
		Summary:            "the first messages said hello",
		Range:              span,
		ShadowedTokenCount: 10,
		Provider:           "p",
		Model:              "m",
		SourceCommandID:    "command-7",
	}); err != nil {
		t.Fatalf("compact: %v", err)
	}
	seen := map[string]string{}
	for _, event := range opened.Events() {
		var payload map[string]any
		if err := json.Unmarshal(event.Data, &payload); err != nil {
			t.Fatalf("decode %s: %v", event.Type, err)
		}
		switch event.Type {
		case EventCompactionStart, EventCompactionSummary, EventCompactionEnd:
			if got, _ := payload["sourceCommandId"].(string); got != "command-7" {
				t.Fatalf("%s sourceCommandId = %q, want the command", event.Type, got)
			}
			seen[event.Type] = "yes"
		case EventUserMessage:
			source, _ := payload["source"].(map[string]any)
			if source["kind"] != "compact-checkpoint" {
				continue
			}
			if got, _ := source["sourceCommandId"].(string); got != "command-7" {
				t.Fatalf("checkpoint sourceCommandId = %q, want the command", got)
			}
			seen["checkpoint"] = "yes"
		}
	}
	if len(seen) != 4 {
		t.Fatalf("events carrying the command = %v, want start, summary, end and checkpoint", seen)
	}
}

// TestFailCompactionClosesTheBracket: an attempt opened by BeginCompaction that
// produced no summary is one end carrying the reason, and nothing more. DSH
// writes compaction/start before summarizing and closes it with compaction/end
// carrying the error (compaction-basic/src/region.ts), which is what lets a
// reader answer "why is there no summary" instead of "there is none".
func TestFailCompactionClosesTheBracket(t *testing.T) {
	opened := newProjectionSession(t)
	for i := 0; i < 4; i++ {
		if _, err := opened.AppendSurface(EventUserMessage, map[string]any{
			"role": "user", "id": NewID(),
			"content": []any{map[string]any{"type": "text", "text": "message"}},
		}); err != nil {
			t.Fatalf("append: %v", err)
		}
	}
	before := len(opened.Events())
	if err := opened.BeginCompaction(CompactionInput{
		CompactionID:    "compaction-failed",
		SourceCommandID: "command-9",
	}); err != nil {
		t.Fatalf("begin compaction: %v", err)
	}
	if err := opened.FailCompaction(CompactionFailureInput{
		CompactionID:    "compaction-failed",
		SourceCommandID: "command-9",
		Error:           "summarizer call failed on p/m: invalid_encrypted_content",
	}); err != nil {
		t.Fatalf("fail compaction: %v", err)
	}
	after := opened.Events()[before:]
	if len(after) != 2 {
		t.Fatalf("a failed attempt wrote %d events, want just start and end", len(after))
	}
	if after[0].Type != EventCompactionStart || after[1].Type != EventCompactionEnd {
		t.Fatalf("events = %s, %s", after[0].Type, after[1].Type)
	}
	var end struct {
		CompactionID    string `json:"compactionId"`
		SourceCommandID string `json:"sourceCommandId"`
		Error           string `json:"error"`
	}
	if err := json.Unmarshal(after[1].Data, &end); err != nil {
		t.Fatalf("decode end: %v", err)
	}
	if end.Error == "" || !strings.Contains(end.Error, "invalid_encrypted_content") {
		t.Fatalf("end error = %q, want the summarizer's reason", end.Error)
	}
	if end.SourceCommandID != "command-9" {
		t.Fatalf("end sourceCommandId = %q", end.SourceCommandID)
	}
	// The history is untouched: nothing was replaced, nothing was shadowed.
	state := FoldCompaction(opened.Events())
	if len(state.CompactedSeqs) != 0 {
		t.Fatalf("a failed attempt shadowed %d seqs", len(state.CompactedSeqs))
	}
	if state.Started {
		t.Fatal("a failed attempt left the compaction open")
	}
	for _, event := range after {
		if event.SurfaceOp != nil {
			t.Fatalf("a failed attempt wrote a surface op: %s", event.Type)
		}
	}
}

// TestFailCompactionRequiresAReason keeps an unexplained failure out of the log:
// the error is the only thing that makes the recorded attempt useful.
func TestFailCompactionRequiresAReason(t *testing.T) {
	opened := newProjectionSession(t)
	if err := opened.FailCompaction(CompactionFailureInput{CompactionID: "x"}); err == nil {
		t.Fatal("a failure with no error was accepted")
	}
	if err := opened.FailCompaction(CompactionFailureInput{Error: "boom"}); err == nil {
		t.Fatal("a failure with no compaction id was accepted")
	}
}

// TestBeginCompactionWritesStartBeforeSummary pins the durable lock: start is
// appended before a summarizer can run, and a second begin is refused while the
// first bracket is open.
func TestBeginCompactionWritesStartBeforeSummary(t *testing.T) {
	opened := newProjectionSession(t)
	if err := opened.BeginCompaction(CompactionInput{CompactionID: "c-early"}); err != nil {
		t.Fatalf("begin: %v", err)
	}
	if state := FoldCompaction(opened.Events()); !state.Started || len(state.CompactedSeqs) != 0 {
		t.Fatalf("state after begin = %+v", state)
	}
	if err := opened.BeginCompaction(CompactionInput{CompactionID: "c-second"}); !errors.Is(err, ErrCompactionActive) {
		t.Fatalf("second begin = %v, want ErrCompactionActive", err)
	}
	if err := opened.FailCompaction(CompactionFailureInput{CompactionID: "c-early", Error: "cancelled"}); err != nil {
		t.Fatalf("fail: %v", err)
	}
	if state := FoldCompaction(opened.Events()); state.Started {
		t.Fatal("a closed bracket still read as started")
	}
}
