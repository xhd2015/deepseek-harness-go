package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// replaceOp is the surfaceOp a checkpoint carries, as a reader resolves it.
type replaceOp struct {
	Op       string `json:"op"`
	StartSeq int64  `json:"startSeq"`
	EndSeq   int64  `json:"endSeq"`
}

// checkpoints returns the surfaceOp of every compaction checkpoint in the log.
func checkpoints(t *testing.T, opened *session.Session) []replaceOp {
	t.Helper()
	var ops []replaceOp
	for _, event := range opened.Events() {
		if event.Type != session.EventUserMessage || event.SurfaceOp == nil || !event.SurfaceOp.IsReplace() {
			continue
		}
		ops = append(ops, replaceOp{Op: "replace", StartSeq: event.SurfaceOp.StartSeq, EndSeq: event.SurfaceOp.EndSeq})
	}
	return ops
}

// checkpointSeqOf returns the seq of the checkpoint whose op starts the range.
func checkpointSeqOf(t *testing.T, opened *session.Session, startSeq int64) int64 {
	t.Helper()
	for _, event := range opened.Events() {
		if event.Type == session.EventUserMessage && event.SurfaceOp != nil &&
			event.SurfaceOp.IsReplace() && event.SurfaceOp.StartSeq == startSeq {
			return event.Seq
		}
	}
	t.Fatalf("no checkpoint replaces from seq %d", startSeq)
	return 0
}

// surfaceSeqsBefore is the node list a reader holds just before the replacement
// at `before` applies — exactly what it resolves startSeq and endSeq against.
func surfaceSeqsBefore(t *testing.T, opened *session.Session, before int64) map[int64]bool {
	t.Helper()
	seqs := map[int64]bool{}
	for _, event := range opened.Events() {
		if event.Seq >= before {
			break
		}
		if session.SurfaceType(event.Type) {
			seqs[event.Seq] = true
		}
	}
	return seqs
}

// TestCompactionRangeBoundsAreSurfaceNodes: a replacement is resolved by looking
// its endpoints up in the folded surface, so both have to be nodes there.
//
// A fresh log starts with rows that are not surface nodes — model/selection at
// seq 0, permission/preset, sandbox/mode, approval/policy — and a range that
// began at seq 0 made the reader throw on the lookup: the replacement never
// landed, the transcript kept every old message, and no "Compacted …" card was
// drawn even though the events were in the log and served by the page API.
func TestCompactionRangeBoundsAreSurfaceNodes(t *testing.T) {
	runner, opened := thresholdFixture(t, 100_000, 0)
	runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		return "a summary", nil
	})
	if _, err := opened.Append(session.EventModelSelection, map[string]any{
		"provider": "p", "model": "m",
	}); err != nil {
		t.Fatal(err)
	}
	for _, typ := range []string{session.EventPermissionPreset, session.EventSandboxMode, session.EventApprovalPolicy} {
		if _, err := opened.Append(typ, map[string]any{}); err != nil {
			t.Fatal(err)
		}
	}
	// The bookkeeping rows above are the shape a real log starts with; the first
	// message that follows is the first surface node.
	for i := 0; i < 16; i++ {
		if _, err := opened.Append(session.EventStepStart, map[string]any{"turn": 1, "step": i + 1}); err != nil {
			t.Fatal(err)
		}
		if _, err := opened.Append(session.EventRequestHeader, map[string]any{"header": map[string]any{}}); err != nil {
			t.Fatal(err)
		}
		if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
			"role": "user", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": strings.Repeat("x", 8_000)}},
			"source":  map[string]any{"kind": "user"},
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
	ops := checkpoints(t, opened)
	if len(ops) != 1 {
		t.Fatalf("checkpoints = %d, want 1", len(ops))
	}
	before := checkpointSeqOf(t, opened, ops[0].StartSeq)
	nodes := surfaceSeqsBefore(t, opened, before)
	if !nodes[ops[0].StartSeq] {
		t.Fatalf("startSeq %d is not a surface node", ops[0].StartSeq)
	}
	if !nodes[ops[0].EndSeq] {
		t.Fatalf("endSeq %d is not a surface node", ops[0].EndSeq)
	}
}

// TestSecondCompactionStartsAtThePreviousCheckpoint: the range is chosen from the
// surface, so it begins at the node the previous compaction kept — never at seq 0,
// which would fold history that was already replaced and give a reader an interval
// it cannot resolve.
func TestSecondCompactionStartsAtThePreviousCheckpoint(t *testing.T) {
	runner, opened := thresholdFixture(t, 100_000, 0)
	runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		return "a summary", nil
	})
	if _, err := opened.Append(session.EventModelSelection, map[string]any{"provider": "p", "model": "m"}); err != nil {
		t.Fatal(err)
	}
	seed := func(n int) {
		for i := 0; i < n; i++ {
			if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
				"role": "user", "id": session.NewID(),
				"content": []any{map[string]any{"type": "text", "text": strings.Repeat("x", 8_000)}},
				"source":  map[string]any{"kind": "user"},
			}); err != nil {
				t.Fatal(err)
			}
		}
	}
	seed(16)
	budget := runner.compactionBudget(opened)
	if budget == nil {
		t.Fatal("no budget")
	}
	if _, err := runner.compactSurface(context.Background(), opened, budget, nil, ""); err != nil {
		t.Fatalf("first compaction: %v", err)
	}
	first := checkpoints(t, opened)
	if len(first) != 1 {
		t.Fatalf("checkpoints after the first pass = %d", len(first))
	}
	// The session keeps working after a compaction; a second pass then covers the
	// kept tail and the checkpoint itself.
	seed(16)
	if _, err := runner.compactSurface(context.Background(), opened, budget, nil, ""); err != nil {
		t.Fatalf("second compaction: %v", err)
	}
	ops := checkpoints(t, opened)
	if len(ops) != 2 {
		t.Fatalf("checkpoints = %d, want 2", len(ops))
	}
	second := ops[1]
	if second.StartSeq <= first[0].EndSeq {
		t.Fatalf("second startSeq = %d, want it past the first range (end %d)", second.StartSeq, first[0].EndSeq)
	}
	checkpointSeq := checkpointSeqOf(t, opened, first[0].StartSeq)
	if second.StartSeq != checkpointSeq {
		t.Fatalf("second startSeq = %d, want the checkpoint at %d", second.StartSeq, checkpointSeq)
	}
	var stored struct {
		ShadowedSeqs []int64 `json:"shadowedSeqs"`
	}
	for _, event := range opened.Events() {
		if event.Type != session.EventCompactionSummary {
			continue
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			t.Fatal(err)
		}
	}
	nodes := surfaceSeqsBefore(t, opened, checkpointSeqOf(t, opened, second.StartSeq))
	if !nodes[second.StartSeq] || !nodes[second.EndSeq] {
		t.Fatalf("second range %d..%d is not on the surface", second.StartSeq, second.EndSeq)
	}
}
