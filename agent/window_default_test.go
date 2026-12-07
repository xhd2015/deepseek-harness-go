package agent

import (
	"testing"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestUndeclaredWindowUsesRouteDefault pins the fix for the window leak that made
// four turns compact four times: a model that declares no capacity is sized by
// DSH's route default, never by whichever model the catalog happens to make
// default.
//
// The catalog below reproduces the failing shape exactly — a default model that
// asked for 30,000 beside an undeclared one. Borrowing the default model's number
// gave the undeclared route a 24,000-token trigger, so the session compacted at
// the capacity of a model it was not using.
func TestUndeclaredWindowUsesRouteDefault(t *testing.T) {
	catalog := &modelconfig.Catalog{
		Default:              modelconfig.Selection{Provider: "p", Model: "small"},
		DefaultContextWindow: modelconfig.DefaultLiveContextWindow,
		Providers: []modelconfig.Provider{{
			ID: "p",
			Models: []modelconfig.Model{
				{ID: "small", ContextWindow: 30000},
				{ID: "undeclared"},
			},
		}},
	}
	store := newTestStore(t)
	runner := New(Config{
		Catalog: catalog, Provider: "p", Model: "small", Store: store,
		// The boot fallback carries the default model's own window. It must not be
		// what an undeclared route is measured against.
		Compaction: &CompactionConfig{ContextWindowTokens: 30000},
	})
	opened := newTestSession(t, store)
	if _, err := opened.Append(session.EventModelSelection, session.ModelSelection{Provider: "p", Model: "undeclared"}); err != nil {
		t.Fatalf("append selection: %v", err)
	}
	budget := runner.compactionBudget(opened)
	if budget == nil {
		t.Fatal("compactionBudget = nil, want a budget for an undeclared route")
	}
	if budget.ContextWindowTokens != modelconfig.DefaultLiveContextWindow {
		t.Fatalf("window = %d, want %d", budget.ContextWindowTokens, modelconfig.DefaultLiveContextWindow)
	}
	if budget.WindowSource == "catalog default" {
		t.Fatalf("windowSource = %q, want a source that names the route default", budget.WindowSource)
	}
	if budget.ThresholdTokens <= 24000 {
		t.Fatalf("threshold = %d, want more than the 24,000 the borrowed window produced", budget.ThresholdTokens)
	}
}

// TestInheritedMaxTokensDoesNotReserve pins the other half: a cap inherited from a
// route default sizes the model but is not a request default, so it must not
// shrink the message budget. DSH reserves only a cap the deployment configured.
func TestInheritedMaxTokensDoesNotReserve(t *testing.T) {
	catalog := &modelconfig.Catalog{
		Default:              modelconfig.Selection{Provider: "p", Model: "declared"},
		DefaultContextWindow: modelconfig.DefaultLiveContextWindow,
		DefaultMaxTokens:     modelconfig.DefaultLiveMaxTokens,
		Providers: []modelconfig.Provider{{
			ID: "p",
			Models: []modelconfig.Model{
				// Declares a cap: reserved.
				{ID: "declared", ContextWindow: 1000000, MaxTokens: 64000},
				// Declares neither: both inherited.
				{ID: "undeclared"},
			},
		}},
	}
	store := newTestStore(t)
	runner := New(Config{Catalog: catalog, Provider: "p", Model: "declared", Store: store,
		Compaction: &CompactionConfig{}})

	declared := newTestSession(t, store)
	if _, err := declared.Append(session.EventModelSelection, session.ModelSelection{Provider: "p", Model: "declared"}); err != nil {
		t.Fatalf("append selection: %v", err)
	}
	if got := runner.compactionBudget(declared); got == nil || got.ReservedCompletionTokens != 64000 {
		t.Fatalf("declared route reserved = %v, want 64000", got)
	}

	undeclared := newTestSession(t, store)
	if _, err := undeclared.Append(session.EventModelSelection, session.ModelSelection{Provider: "p", Model: "undeclared"}); err != nil {
		t.Fatalf("append selection: %v", err)
	}
	budget := runner.compactionBudget(undeclared)
	if budget == nil {
		t.Fatal("compactionBudget = nil for the undeclared route")
	}
	if budget.ContextWindowTokens != modelconfig.DefaultLiveContextWindow {
		t.Fatalf("window = %d, want %d", budget.ContextWindowTokens, modelconfig.DefaultLiveContextWindow)
	}
	if budget.ReservedCompletionTokens != 0 {
		t.Fatalf("reserved = %d, want 0: an inherited cap is a sizing fact, not a request default",
			budget.ReservedCompletionTokens)
	}
}
