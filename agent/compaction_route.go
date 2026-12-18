package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// SummaryRoute is the route a compaction runs on.
//
// It is resolved once and then used for every part of the compaction: the
// summarization call, the window and retain budget the span is chosen against,
// and the provider/model recorded on compaction/summary. Letting each part
// resolve its own model is what once made a compaction measure one model's
// window and call another model: after a switch away from a failing model, the
// budget followed the new selection while the summary kept calling the model
// that last answered (the one that was failing), so the session could never
// recover.
type SummaryRoute struct {
	Selection modelconfig.Selection
	Route     modelconfig.Route
	// Source names why this route was chosen: "suggested model", "session
	// model", "answered model", "catalog default" or "configured".
	Source string
}

// SummarizeRouteCall is the route-aware summarizer hook. Unlike SummarizeCall, it
// is told which route the compaction resolved, so an installed summarizer can
// honor a caller's model suggestion and the session's last selection.
type SummarizeRouteCall func(ctx context.Context, opened *session.Session, span session.SeqRange, route SummaryRoute) (SummaryCall, error)

// Where a compaction's route came from. The words are recorded in the budget's
// WindowSource, so a later "why did it compact at that window" answer names the
// selection that produced it.
const (
	summaryRouteSuggested      = "suggested model"
	summaryRouteSession        = "session model"
	summaryRouteAnswered       = "answered model"
	summaryRouteCatalogDefault = "catalog default"
	summaryRouteConfigured     = "configured"
)

// normalizeCompactionSuggestion validates an optional model suggestion. A nil
// pointer, or one with both provider and model empty, means "no suggestion"; half
// a route is refused instead of silently ignored.
func normalizeCompactionSuggestion(suggestion *modelconfig.Selection) (*modelconfig.Selection, error) {
	if suggestion == nil {
		return nil, nil
	}
	out := modelconfig.Selection{
		Provider:        strings.TrimSpace(suggestion.Provider),
		Model:           strings.TrimSpace(suggestion.Model),
		ReasoningEffort: strings.TrimSpace(suggestion.ReasoningEffort),
	}
	if out.Provider == "" && out.Model == "" {
		return nil, nil
	}
	if out.Provider == "" || out.Model == "" {
		return nil, fmt.Errorf("a compaction model suggestion needs both provider and model")
	}
	return &out, nil
}

// compactionChoice resolves which route a compaction should use, none of which
// needs a provider client: the budget is resolved outside of any request, and a
// runner whose catalog declares a window can measure a session before any client
// is wired.
//
// The order is deliberate:
//
//   - the caller's suggestion for this manual compaction;
//   - the session's last selected model (model/selection), which is the route
//     its next turn will actually run on;
//   - the route that last answered the session, for logs that predate
//     model/selection;
//   - the catalog default, then the legacy single-route configuration.
func (r *Runner) compactionChoice(opened *session.Session, suggestion *modelconfig.Selection) (SummaryRoute, error) {
	normalized, err := normalizeCompactionSuggestion(suggestion)
	if err != nil {
		return SummaryRoute{}, err
	}
	catalog := r.Catalog()
	if normalized != nil && catalog != nil {
		if route, resolveErr := catalog.Resolve(*normalized); resolveErr == nil {
			return SummaryRoute{Selection: *normalized, Route: route, Source: summaryRouteSuggested}, nil
		} else {
			r.logf("session %s: compaction model suggestion %s/%s: %v; falling back",
				compactionSessionID(opened), normalized.Provider, normalized.Model, resolveErr)
		}
	}
	if opened != nil {
		if choice, ok := r.lastSelectedCompactionRoute(opened, catalog); ok {
			return choice, nil
		}
		if choice, ok := r.answeredCompactionRoute(opened, catalog); ok {
			return choice, nil
		}
	}
	if catalog != nil {
		fallback := catalog.Default
		if route, resolveErr := catalog.Resolve(fallback); resolveErr == nil {
			return SummaryRoute{Selection: fallback, Route: route, Source: summaryRouteCatalogDefault}, nil
		}
	}
	// Legacy single-route configurations: the configured window is still the only
	// capacity there is. The summary call resolves its client later and reports a
	// missing one the same way it always did.
	return SummaryRoute{
		Selection: modelconfig.Selection{Provider: r.Provider(), Model: r.Model(), ReasoningEffort: r.cfg.ReasoningEffort},
		Source:    summaryRouteConfigured,
	}, nil
}

// lastSelectedCompactionRoute is the newest model/selection this catalog can
// serve. An entry the catalog no longer knows is skipped instead of failing the
// compaction: the older selection it replaced may still be routable.
func (r *Runner) lastSelectedCompactionRoute(opened *session.Session, catalog *modelconfig.Catalog) (SummaryRoute, bool) {
	if catalog == nil {
		return SummaryRoute{}, false
	}
	events := opened.Events(session.EventModelSelection)
	for i := len(events) - 1; i >= 0; i-- {
		event := events[i]
		if event.Type != session.EventModelSelection {
			continue
		}
		var stored session.ModelSelection
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		candidate := modelconfig.Selection{
			Provider:        strings.TrimSpace(stored.Provider),
			Model:           strings.TrimSpace(stored.Model),
			ReasoningEffort: strings.TrimSpace(stored.ReasoningEffort),
		}
		if candidate.Provider == "" || candidate.Model == "" {
			continue
		}
		route, err := catalog.Resolve(candidate)
		if err != nil {
			continue
		}
		return SummaryRoute{Selection: candidate, Route: route, Source: summaryRouteSession}, true
	}
	return SummaryRoute{}, false
}

// answeredCompactionRoute is the route of the newest assistant answer this
// catalog can serve: the legacy fallback for a session that never recorded a
// model/selection event.
func (r *Runner) answeredCompactionRoute(opened *session.Session, catalog *modelconfig.Catalog) (SummaryRoute, bool) {
	if catalog == nil {
		return SummaryRoute{}, false
	}
	var found SummaryRoute
	_, ok, err := opened.FindEvent(context.Background(), session.EventAssistantMessage, -1, func(event session.Event) bool {
		var stored struct {
			Message struct {
				Source struct {
					Provider string `json:"provider"`
					Model    string `json:"model"`
				} `json:"source"`
			} `json:"message"`
		}
		if json.Unmarshal(event.Data, &stored) != nil || stored.Message.Source.Provider == "" || stored.Message.Source.Model == "" {
			return false
		}
		candidate := modelconfig.Selection{
			Provider: strings.TrimSpace(stored.Message.Source.Provider),
			Model:    strings.TrimSpace(stored.Message.Source.Model),
		}
		route, resolveErr := catalog.Resolve(candidate)
		if resolveErr != nil {
			return false
		}
		found = SummaryRoute{Selection: candidate, Route: route, Source: summaryRouteAnswered}
		return true
	})
	if err != nil || !ok {
		return SummaryRoute{}, false
	}
	return found, true
}

func compactionSessionID(opened *session.Session) string {
	if opened == nil {
		return ""
	}
	return opened.ID()
}

// compactionWindowSource names where the chosen route's window came from.
func compactionWindowSource(route SummaryRoute) string {
	routeName := route.Route.Provider + "/" + route.Route.Model
	if routeName == "/" {
		routeName = route.Selection.Provider + "/" + route.Selection.Model
	}
	inherited := route.Route.ContextWindowInherited
	switch route.Source {
	case summaryRouteSuggested, summaryRouteSession, summaryRouteAnswered:
		if inherited {
			return "route default, " + route.Source + " " + routeName
		}
		return route.Source + " " + routeName
	default:
		if inherited {
			return "route default, catalog default"
		}
		return "catalog default"
	}
}

// maxTokensForRoute is the output reservation a resolved route declares. Only a
// declared cap reserves room; an inherited default is not a request default.
func maxTokensForRoute(route modelconfig.Route) int64 {
	if route.MaxTokensInherited {
		return 0
	}
	return int64(route.MaxTokens)
}
