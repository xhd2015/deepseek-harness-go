package agent

import (
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestCompactionAbsoluteThresholdCapsTheBudget: an absolute cap smaller than
// the ratio budget becomes the trigger, and the retained tail scales from it so
// it can never sit above the line that fires.
func TestCompactionAbsoluteThresholdCapsTheBudget(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 128_000)
	runner.SetCompactionRules(CompactionRules{Percent: 0.8, AbsoluteTokens: 60_000})
	budget := runner.compactionBudget(opened)
	if budget == nil {
		t.Fatal("no budget")
	}
	if budget.ThresholdTokens != 60_000 {
		t.Fatalf("threshold = %d, want 60,000", budget.ThresholdTokens)
	}
	if budget.ThresholdSource != session.ThresholdSourceAbsolute {
		t.Fatalf("threshold source = %q, want %q", budget.ThresholdSource, session.ThresholdSourceAbsolute)
	}
	if budget.AbsoluteThresholdTokens != 60_000 || budget.ThresholdRatio != 0.8 {
		t.Fatalf("absolute/ratio = %d/%v", budget.AbsoluteThresholdTokens, budget.ThresholdRatio)
	}
	if want := int64(60_000 * compactionRetainRatio); budget.RetainTokens != want {
		t.Fatalf("retain = %d, want %d (scaled from the absolute threshold)", budget.RetainTokens, want)
	}
	raw, err := json.Marshal(budget)
	if err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{`"thresholdSource":"absolute"`, `"absoluteThresholdTokens":60000`} {
		if !strings.Contains(string(raw), field) {
			t.Fatalf("compaction/start budget %s lacks %s", raw, field)
		}
	}
}

// TestCompactionAbsoluteThresholdLeavesTheRatioAlone: an absolute cap above the
// ratio budget must not raise the trigger or change the ratio budget numbers.
func TestCompactionAbsoluteThresholdAboveTheRatioBudget(t *testing.T) {
	runner, opened := thresholdFixture(t, 500_000, 128_000)
	runner.SetCompactionRules(CompactionRules{Percent: 0.8, AbsoluteTokens: 1_000_000})
	budget := runner.compactionBudget(opened)
	if budget == nil {
		t.Fatal("no budget")
	}
	if budget.ThresholdTokens != 306_464 {
		t.Fatalf("threshold = %d, want 306,464", budget.ThresholdTokens)
	}
	if budget.ThresholdSource != session.ThresholdSourceRatio {
		t.Fatalf("threshold source = %q, want %q", budget.ThresholdSource, session.ThresholdSourceRatio)
	}
	if budget.RetainTokens != 59_520 {
		t.Fatalf("retain = %d, want 59,520", budget.RetainTokens)
	}
}

// TestCompactionAbsoluteThresholdOnALargeWindow: with a 1M window the default
// retained tail (160k) would exceed a 60k absolute threshold; the tail scales
// from the absolute trigger instead.
func TestCompactionAbsoluteThresholdOnALargeWindow(t *testing.T) {
	runner, opened := thresholdFixture(t, 1_000_000, 0)
	runner.SetCompactionRules(CompactionRules{Percent: 0.8, AbsoluteTokens: 60_000})
	budget := runner.compactionBudget(opened)
	if budget == nil {
		t.Fatal("no budget")
	}
	if budget.ThresholdTokens != 60_000 {
		t.Fatalf("threshold = %d, want 60,000", budget.ThresholdTokens)
	}
	if budget.RetainTokens >= budget.ThresholdTokens {
		t.Fatalf("retain %d is not below the absolute threshold %d", budget.RetainTokens, budget.ThresholdTokens)
	}
	if want := int64(60_000 * compactionRetainRatio); budget.RetainTokens != want {
		t.Fatalf("retain = %d, want %d", budget.RetainTokens, want)
	}
}

func TestCompactionRulesRoundTripAndValidation(t *testing.T) {
	runner, _ := thresholdFixture(t, 100_000, 0)
	if got := runner.CompactionRules(); got != (CompactionRules{}) {
		t.Fatalf("initial rules = %+v, want zero", got)
	}
	want := CompactionRules{Percent: 0.5, AbsoluteTokens: 20_000}
	runner.SetCompactionRules(want)
	if got := runner.CompactionRules(); got != want {
		t.Fatalf("rules = %+v, want %+v", got, want)
	}
	runner.SetCompactionRules(CompactionRules{})
	if got := runner.CompactionRules(); got != (CompactionRules{}) {
		t.Fatalf("cleared rules = %+v, want zero", got)
	}
	for _, rules := range []CompactionRules{
		{},
		{Percent: 0.8},
		{AbsoluteTokens: 60_000},
	} {
		if err := ValidateCompactionRules(rules); err != nil {
			t.Fatalf("rules %+v refused: %v", rules, err)
		}
	}
	for _, rules := range []CompactionRules{
		{Percent: -0.1},
		{Percent: 1},
		{Percent: 1.5},
		{Percent: math.NaN()},
		{Percent: math.Inf(1)},
		{AbsoluteTokens: -1},
	} {
		if err := ValidateCompactionRules(rules); err == nil {
			t.Fatalf("rules %+v accepted", rules)
		}
	}
}

// Clearing the rules through the endpoint must not resurrect the configuration
// the runner was constructed with.
func TestCompactionRulesClearReturnsToDefaults(t *testing.T) {
	catalog := &modelconfig.Catalog{
		Default: modelconfig.Selection{Provider: "p", Model: "m"},
		Providers: []modelconfig.Provider{{
			ID: "p", Name: "p", Protocol: "anthropic-messages",
			Models: []modelconfig.Model{{ID: "m", Name: "m", ContextWindow: 500_000, MaxTokens: 128_000}},
		}},
	}
	store := newTestStore(t)
	runner := New(Config{
		Catalog:              catalog,
		Compaction:           &CompactionConfig{ThresholdRatio: 0.5, AbsoluteThresholdTokens: 60_000},
		Store:                store,
		DisableTitleProvider: true,
	})
	opened := newTestSession(t, store)
	if got := runner.compactionBudget(opened); got == nil || got.ThresholdTokens != 60_000 {
		t.Fatalf("seeded budget = %+v", got)
	}
	runner.SetCompactionRules(CompactionRules{})
	budget := runner.compactionBudget(opened)
	if budget == nil {
		t.Fatal("no budget after clear")
	}
	if budget.ThresholdSource != session.ThresholdSourceRatio || budget.AbsoluteThresholdTokens != 0 {
		t.Fatalf("cleared budget = %+v", budget)
	}
	// 500k * default 0.8 = 400,000, capped by message budget 372,000 - 65,536 = 306,464.
	if budget.ThresholdTokens != 306_464 {
		t.Fatalf("threshold after clear = %d, want 306,464", budget.ThresholdTokens)
	}
}
