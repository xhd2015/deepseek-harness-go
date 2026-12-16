package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// seedAnchoredPressure fills a session with a surface the heuristic prices at
// roughly `surfaceTokens`, records the request frame the provider answered, and
// bills it far above that frame the way a provider counts tokens the estimator
// cannot see (images, a different tokenizer).
//
// The result is the reading that admitted a compaction: a billed baseline much
// larger than the surface price, so every post-compaction number comes from the
// baseline plus the heuristic's delta.
func seedAnchoredPressure(t *testing.T, runner *Runner, opened *session.Session, billed int64) *session.CompactionBudget {
	t.Helper()
	// 40 x 20,000 characters: ~200,000 estimated tokens, enough that folding all
	// but the 80,000-token retained tail moves the pressure visibly.
	for i := 0; i < 40; i++ {
		if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
			"role": "user", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": strings.Repeat("x", 20_000)}},
			"source":  map[string]any{"kind": "user"},
		}); err != nil {
			t.Fatal(err)
		}
	}
	surface, system, tools := runner.requestFrameBreakdown(opened)
	if surface < 150_000 {
		t.Fatalf("surface estimate = %d, want a few hundred thousand", surface)
	}
	if _, err := opened.Append(session.EventRequestFrame, map[string]any{
		"model": "m", "provider": "p",
		"surface": surface, "system": system, "tools": tools,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{"role": "assistant", "content": []any{
			map[string]any{"type": "text", "text": "ok"},
		}},
		"usage": map[string]any{"inputTokens": billed},
	}); err != nil {
		t.Fatal(err)
	}
	budget := runner.compactionBudget(opened)
	if budget == nil {
		t.Fatal("no compaction budget")
	}
	return budget
}

// TestPressureDropsAfterACompaction pins the reading a pass leaves behind.
//
// The provider's billed number is the price of a request that already happened:
// after a compaction it is the only thing the meter still knows, and the
// heuristic's negative delta is the only evidence that the surface shrank. A
// meter that floors that delta reports the pre-compaction pressure forever, so
// the retry loop spends a second pass on a range that is already folded and then
// logs "still above threshold" while the next request is a fraction of the
// window.
func TestPressureDropsAfterACompaction(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 0)
	budget := seedAnchoredPressure(t, runner, opened, 455_118)

	if budget.ThresholdTokens != 400_000 {
		t.Fatalf("threshold = %d", budget.ThresholdTokens)
	}
	before, source, _ := runner.pressureTokens(opened)
	if source != "usage" || before < budget.ThresholdTokens {
		t.Fatalf("pressure before = %d (%s), want the billed baseline over %d", before, source, budget.ThresholdTokens)
	}
	if _, pressed := runner.shouldCompact(opened); !pressed {
		t.Fatal("the fixture is not over the threshold")
	}

	if _, err := runner.compactSurface(context.Background(), opened, budget, nil, ""); err != nil {
		t.Fatalf("compactSurface: %v", err)
	}

	after, source, anchor := runner.pressureTokens(opened)
	if source != "usage" || anchor == 0 {
		t.Fatalf("pressure after = %d (%s), want the same billed anchor", after, source)
	}
	if after >= budget.ThresholdTokens {
		t.Fatalf("pressure after the compaction = %d, still over %d: the delta was discarded",
			after, budget.ThresholdTokens)
	}
	if _, pressed := runner.shouldCompact(opened); pressed {
		t.Fatalf("pressure after the compaction still reads %d", after)
	}
}

// TestCompactionRunsOnePassWhenOnePassSuffices: the retry exists for a pass that
// could not close the excess. When one pass does close it, the next reading has
// to show that, or the retry re-compacts a session that already fits.
func TestCompactionRunsOnePassWhenOnePassSuffices(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 0)
	seedAnchoredPressure(t, runner, opened, 455_118)
	turn := int64(1)

	runner.compactUnderPressure(context.Background(), opened, &turn)

	starts := 0
	for _, event := range opened.Events() {
		if event.Type == session.EventCompactionStart {
			starts++
		}
	}
	if starts != 1 {
		t.Fatalf("compaction/start rows = %d, want 1", starts)
	}
	if _, pressed := runner.shouldCompact(opened); pressed {
		t.Fatal("the session still reads as over the threshold after one pass")
	}
}

// TestCompactionLandsInsideTheTurn pins the position of a turn-starting
// compaction: after turn/start and after the message that opened the turn.
//
// DSH appends turn/start before its step loop and compacts at pre-step, so every
// compaction row belongs to a turn. Writing them before turn/start put them
// between turns, and a transcript grouped by turn dropped the "Compacted …"
// card on every reload even though the events were in the log.
func TestCompactionLandsInsideTheTurn(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	// A Compaction config has to exist for automatic pressure to be measured at
	// all; the window itself comes from the runner's default catalog.
	runner.SetCompactionWindow(100_000)
	runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		return "summary", nil
	})
	// 30 x 16,000 characters is ~120,000 estimated tokens: over the 128k default
	// catalog's 102,400 trigger, and enough that folding leaves a retained tail.
	for i := 0; i < 30; i++ {
		if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
			"role": "user", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": strings.Repeat("x", 16_000)}},
			"source":  map[string]any{"kind": "user"},
		}); err != nil {
			t.Fatal(err)
		}
	}
	if _, pressed := runner.shouldCompact(opened); !pressed {
		t.Fatal("the fixture is not over the threshold")
	}
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hi"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	turnStart, prompt, compaction, stepStart := -1, -1, -1, -1
	for index, event := range opened.Events() {
		switch event.Type {
		case session.EventTurnStart:
			if turnStart == -1 {
				turnStart = index
			}
		case session.EventUserMessage:
			// The checkpoint is a user message too; the opening prompt is the one
			// the person sent.
			var stored struct {
				Source struct {
					Kind string `json:"kind"`
				} `json:"source"`
			}
			_ = json.Unmarshal(event.Data, &stored)
			if turnStart >= 0 && prompt == -1 && stored.Source.Kind == "user" {
				prompt = index
			}
		case session.EventCompactionStart:
			if compaction == -1 {
				compaction = index
			}
		case session.EventStepStart:
			if turnStart >= 0 && stepStart == -1 {
				stepStart = index
			}
		}
	}
	if compaction == -1 {
		t.Fatal("no compaction/start row")
	}
	if turnStart == -1 || prompt == -1 || stepStart == -1 {
		t.Fatalf("turn/start %d, prompt %d, step/start %d", turnStart, prompt, stepStart)
	}
	// DSH opens the turn, compacts at pre-step, opens the step, and only then
	// commits the claimed input (agent.ts: 575 turn/start, 586 preStep, 602
	// step/start, 708 decision.messages). A checkpoint between turn/start and
	// step/start is a turn-level node, which is what the transcript renders.
	if !(turnStart < compaction && compaction < stepStart && stepStart < prompt) {
		t.Fatalf("turn/start %d, compaction %d, step/start %d, prompt %d: the checkpoint must precede the step",
			turnStart, compaction, stepStart, prompt)
	}
}
