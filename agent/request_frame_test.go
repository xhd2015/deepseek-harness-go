package agent

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

func requestFrames(t *testing.T, opened *session.Session) []struct {
	Surface int64 `json:"surface"`
	System  int64 `json:"system"`
	Tools   int64 `json:"tools"`
} {
	t.Helper()
	var out []struct {
		Surface int64 `json:"surface"`
		System  int64 `json:"system"`
		Tools   int64 `json:"tools"`
	}
	for _, event := range opened.Events() {
		if event.Type != session.EventRequestFrame {
			continue
		}
		var stored struct {
			Surface int64 `json:"surface"`
			System  int64 `json:"system"`
			Tools   int64 `json:"tools"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			t.Fatalf("request/frame payload: %v", err)
		}
		out = append(out, stored)
	}
	return out
}

// TestRequestFramePricesEachPartSeparately pins the three numbers one by one, so a
// part that silently absorbs another is caught. The sum test alone cannot: the parts
// are additive by construction.
//
// The frame is written before the step's answer exists, so the exact comparison is made
// by pricing a request at the moment it is built, not after the turn.
func TestRequestFramePricesEachPartSeparately(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"content": []map[string]any{{"type": "text", "text": "hello there"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := runner.logRequestFrame(opened, modelconfig.Route{Selection: modelconfig.Selection{Provider: "p", Model: "m"}}); err != nil {
		t.Fatal(err)
	}
	frames := requestFrames(t, opened)
	if len(frames) != 1 {
		t.Fatalf("request/frame rows = %d, want 1", len(frames))
	}
	frame := frames[0]

	// system is the rendered prompt this request sends, priced by the same estimator.
	wantSystem := estimateTokens(runner.systemPromptFor(opened))
	if frame.System != wantSystem || frame.System <= 0 {
		t.Fatalf("system = %d, want %d (the rendered prompt)", frame.System, wantSystem)
	}
	// tools is the schema envelope the request carries.
	wantTools := int64(0)
	if encoded, err := json.Marshal(runner.tools.toolsFor(presetIDOf(opened))); err == nil {
		wantTools = estimateTokens(string(encoded))
	}
	if frame.Tools != wantTools {
		t.Fatalf("tools = %d, want %d (the schema envelope)", frame.Tools, wantTools)
	}
	// surface is the conversation, priced by the same measure compaction uses.
	if wantSurface := runner.surfaceTokens(opened); frame.Surface != wantSurface || frame.Surface <= 0 {
		t.Fatalf("surface = %d, want %d", frame.Surface, wantSurface)
	}
	// And the three are the frame this request costs.
	if sum, want := frame.Surface+frame.System+frame.Tools, runner.requestFrameTokens(opened); sum != want {
		t.Fatalf("parts sum to %d, frame is %d", sum, want)
	}
	// A part that absorbed another would keep the sum right while the split was wrong,
	// so the split is also checked for being a real split.
	if frame.System >= frame.Surface+frame.System+frame.Tools {
		t.Fatal("the system part swallowed the frame")
	}
}

// TestRequestFramePricesOldSessionsWithoutSystemRows: a session written before system
// rows existed still sends a prompt, so its system part must not be zero -- that cost
// would otherwise be reported as conversation.
func TestRequestFramePricesOldSessionsWithoutSystemRows(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	// An old session: a user message and nothing else.
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"content": []map[string]any{{"type": "text", "text": "old session"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatal(err)
	}
	if got := systemMessageCount(opened.Events()); got != 0 {
		t.Fatalf("fixture already has %d system rows", got)
	}
	if err := runner.logRequestFrame(opened, modelconfig.Route{Selection: modelconfig.Selection{Provider: "p", Model: "m"}}); err != nil {
		t.Fatal(err)
	}
	frames := requestFrames(t, opened)
	if len(frames) != 1 {
		t.Fatalf("frames = %d", len(frames))
	}
	if frames[0].System <= 0 {
		t.Fatal("a session without system rows reported a zero system part")
	}
}

// TestRequestFrameStableAcrossTurns: a second request changes the conversation, not the
// prompt or the schema.
func TestRequestFrameStableAcrossTurns(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runTurn(t, runner, opened, strings.Repeat("first ", 200))
	runTurn(t, runner, opened, "second")
	frames := requestFrames(t, opened)
	if len(frames) != 2 {
		t.Fatalf("frames = %d, want 2", len(frames))
	}
	if frames[1].System != frames[0].System {
		t.Fatalf("system changed between turns: %d -> %d", frames[0].System, frames[1].System)
	}
	if frames[1].Tools != frames[0].Tools {
		t.Fatalf("tools changed between turns: %d -> %d", frames[0].Tools, frames[1].Tools)
	}
	if frames[1].Surface <= frames[0].Surface {
		t.Fatalf("surface did not grow: %d -> %d", frames[0].Surface, frames[1].Surface)
	}
}

// TestRequestFrameBreakdownIsReadOnly: the entry a reader uses for a log without a
// recorded frame must not write one. A frame that was never sent must not be recorded
// as if it had been.
func TestRequestFrameBreakdownIsReadOnly(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"content": []map[string]any{{"type": "text", "text": "historical"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatal(err)
	}
	before := len(opened.Events())
	surface, system, tools := runner.RequestFrameBreakdown(opened)
	if surface <= 0 || system <= 0 || tools <= 0 {
		t.Fatalf("breakdown = %d/%d/%d, want three positive parts", surface, system, tools)
	}
	if got := len(opened.Events()); got != before {
		t.Fatalf("the read-only breakdown wrote %d events", got-before)
	}
	if frames := requestFrames(t, opened); len(frames) != 0 {
		t.Fatalf("the breakdown recorded %d request/frame rows", len(frames))
	}
}
