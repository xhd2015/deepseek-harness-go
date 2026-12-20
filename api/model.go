package api

import (
	"encoding/json"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// modelCatalog answers models/catalog with every route dsh-go can serve.
// The web client uses it to label and populate the composer model picker, so
// it must answer rather than report "unimplemented".
func (s *Service) modelCatalog(json.RawMessage) (any, error) {
	catalog := s.catalog()
	groups := make([]map[string]any, 0, len(catalog.Providers))
	for _, provider := range catalog.Providers {
		models := make([]map[string]any, 0, len(provider.Models))
		for _, model := range provider.Models {
			entry := map[string]any{
				"id":   model.ID,
				"name": model.Name,
			}
			// The wire each model is called on. A provider may serve more than one,
			// so a picker that wants to say "Anthropic-shaped" or "Responses" reads
			// it here rather than assuming the group's.
			if protocol := modelProtocol(provider, model); protocol != "" {
				entry["protocol"] = protocol
			}
			if model.Description != "" {
				entry["description"] = model.Description
			}
			if len(model.Efforts) > 0 {
				efforts := make([]map[string]any, 0, len(model.Efforts))
				for _, effort := range model.Efforts {
					option := map[string]any{"id": effort.ID, "name": effort.Name}
					if effort.Description != "" {
						option["description"] = effort.Description
					}
					efforts = append(efforts, option)
				}
				reasoning := map[string]any{"efforts": efforts}
				if model.DefaultEffort != "" {
					reasoning["defaultEffort"] = model.DefaultEffort
				}
				entry["reasoning"] = reasoning
			}
			models = append(models, entry)
		}
		groups = append(groups, map[string]any{
			"id":     provider.ID,
			"name":   provider.Name,
			"models": models,
		})
	}
	providers := make([]string, 0, len(catalog.Providers))
	for _, provider := range catalog.Providers {
		providers = append(providers, provider.ID)
	}
	failures := catalog.Failures
	if failures == nil {
		failures = []modelconfig.Failure{}
	}
	return map[string]any{
		"default":           sessionSelection(catalog.Default),
		"routableProviders": providers,
		"groups":            groups,
		"failures":          failures,
	}, nil
}

// modelProtocol names the wire one model is called on: its own declaration, then
// the group's default.
//
// The catalog keeps this resolution in modelconfig (`effectiveProtocol`); this
// copy exists because the picker needs the answer for a model whose route-level
// default it already knows, and reaching back into the catalog for every entry
// would repeat the lookup per model. It says the same thing, and the test that
// pins one pins both.
func modelProtocol(provider modelconfig.Provider, model modelconfig.Model) string {
	if protocol := strings.TrimSpace(model.Protocol); protocol != "" {
		return protocol
	}
	return strings.TrimSpace(provider.Protocol)
}

// selectModel answers session/selectModel. The choice is recorded as a Session
// event so it survives reloads and drives the next turn.
func (s *Service) selectModel(args json.RawMessage) (any, error) {
	var request struct {
		SessionID       string `json:"sessionId"`
		Provider        string `json:"provider"`
		Model           string `json:"model"`
		ReasoningEffort string `json:"reasoningEffort"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	opened, err := s.openSession(request.SessionID)
	if err != nil {
		return nil, err
	}
	catalog := s.catalog()
	selection := currentSelection(opened, catalog.Default)
	switching := (request.Provider != "" && request.Provider != selection.Provider) ||
		(request.Model != "" && request.Model != selection.Model)
	if request.Provider != "" {
		selection.Provider = request.Provider
	}
	if request.Model != "" {
		selection.Model = request.Model
	}
	if request.ReasoningEffort != "" {
		selection.ReasoningEffort = request.ReasoningEffort
	} else if switching {
		selection.ReasoningEffort = ""
	}
	route, err := catalog.Resolve(selection)
	if err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	selected := route.Selection
	if _, err := opened.Append(session.EventModelSelection, session.ModelSelection{
		Provider:        selected.Provider,
		Model:           selected.Model,
		ReasoningEffort: selected.ReasoningEffort,
	}); err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	return map[string]any{"selected": sessionSelection(selected)}, nil
}

// defaultSelection is the model route every Session starts on.
func (s *Service) defaultSelection() session.ModelSelection {
	return sessionSelection(s.catalog().Default)
}

// catalog is the route catalog this service answers from.
//
// It reads the runner's current snapshot first, because a runtime listing
// replaces whole providers after boot: a service that kept the pointer it was
// built with would keep describing routes the gateway no longer serves and keep
// hiding the ones it started serving.
func (s *Service) catalog() *modelconfig.Catalog {
	if s.cfg.Runner != nil {
		if current := s.cfg.Runner.Catalog(); current != nil {
			return current
		}
	}
	if s.cfg.Catalog != nil {
		return s.cfg.Catalog
	}
	if s.cfg.Runner == nil {
		return modelconfig.Single("deepseek", "deepseek-chat", "")
	}
	return modelconfig.Single(
		s.cfg.Runner.Provider(),
		s.cfg.Runner.Model(),
		s.cfg.Runner.ReasoningEffort(),
	)
}

func sessionSelection(selection modelconfig.Selection) session.ModelSelection {
	return session.ModelSelection{
		Provider:        selection.Provider,
		Model:           selection.Model,
		ReasoningEffort: selection.ReasoningEffort,
	}
}

func currentSelection(sess *session.Session, fallback modelconfig.Selection) modelconfig.Selection {
	var (
		selection modelconfig.Selection
		seq       int64 = -1
	)
	for _, event := range sess.Events(session.EventModelSelection) {
		if event.Type != session.EventModelSelection || event.Seq <= seq {
			continue
		}
		var stored session.ModelSelection
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			continue
		}
		selection = modelconfig.Selection{
			Provider:        stored.Provider,
			Model:           stored.Model,
			ReasoningEffort: stored.ReasoningEffort,
		}
		seq = event.Seq
	}
	if seq < 0 {
		return fallback
	}
	return selection
}
