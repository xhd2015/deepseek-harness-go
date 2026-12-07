package api

import (
	"encoding/json"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/mux"
)

// CodeModelsUnavailable is DSH's refusal when a provider has no model that
// could become the deployment default (api/settings-controller/src/models.ts:
// `models/provider-models-unavailable`). The namespace is part of the contract:
// a client switches on the code, not on the sentence.
const CodeModelsUnavailable = "models/provider-models-unavailable"

// initializeDefaultModel answers models/initializeDefaultModel.
//
// DSH saves the first account model as the deployment default after login, and
// returns without touching anything whenever a provider API key is configured
// (api/settings-controller/src/models.ts: initializeDefaultModel). dsh-go has no
// account sign-in: its default comes from the models file, which is that
// "already configured" branch, so the call is a no-op as long as the configured
// default resolves. When it does not -- the saved route names a provider or
// model the deployment dropped -- the first routable model becomes the default,
// the same repair DSH performs for a default its account no longer lists.
func (s *Service) initializeDefaultModel(json.RawMessage) (any, error) {
	catalog := s.catalog()
	if catalog == nil {
		return nil, fail(CodeInternal, "no model catalog is configured")
	}
	if _, err := catalog.Resolve(catalog.Default); err == nil {
		return nil, nil
	}
	for _, provider := range catalog.Providers {
		for _, model := range provider.Models {
			route, err := catalog.Resolve(modelconfig.Selection{Provider: provider.ID, Model: model.ID})
			if err != nil {
				continue
			}
			if s.cfg.SaveDefaultModel != nil {
				if err := s.cfg.SaveDefaultModel(route.Selection); err != nil {
					return nil, fail(CodeInternal, err.Error())
				}
			}
			if s.cfg.SetDefaultModel != nil {
				s.cfg.SetDefaultModel(route.Selection)
			}
			// DSH rebuilds its catalog from the saved selection, so the next
			// models/catalog answers the repaired default. This process holds the
			// catalog it was started with, so the repair has to land on it too.
			catalog.Default = route.Selection
			return nil, nil
		}
	}
	return nil, &mux.Failure{
		Code:    CodeModelsUnavailable,
		Message: "no model is available to become the deployment default",
		Details: map[string]any{},
	}
}
