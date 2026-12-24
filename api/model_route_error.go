package api

import (
	"errors"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/mux"
)

// Machine reasons a route refusal carries in the failure details. They are the
// runner's own vocabulary: an adapter classifies by code and details, never by
// the sentence.
const (
	ModelRouteReasonNoSelection = "NO_MODEL_SELECTION"
	ModelRouteReasonNoCatalog   = "NO_MODEL_CATALOG"
)

// modelRouteFailure wraps one route-resolution failure in the wire shape the
// daemon answers with: the shared gateway/bad-request code, the message for a
// reader, and the machine reason plus the route that was asked for in details.
func modelRouteFailure(err error, selection modelconfig.Selection) *mux.Failure {
	details := map[string]any{}
	var failure *llm.Failure
	switch {
	case errors.As(err, &failure) && failure != nil && failure.Code != "":
		details["reason"] = failure.Code
	case errors.Is(err, modelconfig.ErrNoModelSelection):
		details["reason"] = ModelRouteReasonNoSelection
	case errors.Is(err, modelconfig.ErrNoModelCatalog):
		details["reason"] = ModelRouteReasonNoCatalog
	}
	if provider := strings.TrimSpace(selection.Provider); provider != "" {
		details["provider"] = provider
	}
	if model := strings.TrimSpace(selection.Model); model != "" {
		details["model"] = model
	}
	if effort := strings.TrimSpace(selection.ReasoningEffort); effort != "" {
		details["reasoningEffort"] = effort
	}
	return &mux.Failure{Code: CodeBadRequest, Message: err.Error(), Details: details}
}
