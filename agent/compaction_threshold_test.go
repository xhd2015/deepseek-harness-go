package agent

import (
	"context"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// thresholdFixture builds a runner whose catalog declares one model with the given
// capacity and output cap, plus a session routed to it.
func thresholdFixture(t *testing.T, window, maxTokens int) (*Runner, *session.Session) {
	t.Helper()
	catalog := &modelconfig.Catalog{
		Default: modelconfig.Selection{Provider: "p", Model: "m"},
		Providers: []modelconfig.Provider{{
			ID:       "p",
			Name:     "p",
			Protocol: "anthropic-messages",
			Models: []modelconfig.Model{{
				ID: "m", Name: "m", ContextWindow: window, MaxTokens: maxTokens,
			}},
		}},
	}
	store := newTestStore(t)
	runner := New(Config{
		Catalog:              catalog,
		Compaction:           &CompactionConfig{},
		Store:                store,
		DisableTitleProvider: true,
	})
	// A compaction with no summarizer is a failure now, not a notice, so the
	// fixture installs one the way the host does. A fixed text keeps these tests
	// about the budget rather than about a model's wording.
	runner.SetSummarizer(func(context.Context, *session.Session, session.SeqRange) (string, error) {
		return "stub summary", nil
	})
	opened := newTestSession(t, store)
	return runner, opened
}

// TestCompactionThresholdReservesTheAnswerAndHeadroom pins DSH's three-part
// budget (compaction-basic/src/config.ts:174-201) on non-trivial numbers: a 128k
// output reservation leaves a 372k message budget, and the 65,536-token headroom
// puts the trigger at 306,464 — not the 400,000 a bare ratio would give.
func TestCompactionThresholdReservesTheAnswerAndHeadroom(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 128_000)
	budget := runner.compactionBudget(opened)
	if budget == nil {
		t.Fatal("no budget")
	}
	if budget.ContextWindowTokens != 500_000 || budget.ReservedCompletionTokens != 128_000 {
		t.Fatalf("window/reserved = %d/%d", budget.ContextWindowTokens, budget.ReservedCompletionTokens)
	}
	if budget.HeadroomTokens != 65_536 || budget.ThresholdRatio != 0.8 {
		t.Fatalf("headroom/ratio = %d/%v", budget.HeadroomTokens, budget.ThresholdRatio)
	}
	if budget.ThresholdTokens != 306_464 {
		t.Fatalf("threshold = %d, want 306,464", budget.ThresholdTokens)
	}
	// Retention scales the message budget, not the window.
	if budget.RetainTokens != 59_520 {
		t.Fatalf("retain = %d, want 59,520", budget.RetainTokens)
	}
}

// TestCompactionThresholdWithoutAReservation: a route that declares no output cap
// reserves nothing, and the ratio binds instead of the pressure budget.
func TestCompactionThresholdWithoutAReservation(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 0)
	budget := runner.compactionBudget(opened)
	if budget == nil {
		t.Fatal("no budget")
	}
	if budget.ReservedCompletionTokens != 0 {
		t.Fatalf("reserved = %d, want 0", budget.ReservedCompletionTokens)
	}
	// 500,000 - 65,536 = 434,464 is above the ratio, so the ratio binds.
	if budget.ThresholdTokens != 400_000 {
		t.Fatalf("threshold = %d, want 400,000", budget.ThresholdTokens)
	}
	if budget.RetainTokens != 80_000 {
		t.Fatalf("retain = %d, want 80,000", budget.RetainTokens)
	}
}
