package api

import "testing"

// A model route refusal carries the machine reason and the asked-for route in
// the wire failure details, so an adapter classifies it without reading the
// sentence (a reason is one of dsh-go's own codes).
func TestModelRouteRefusalCarriesDetails(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)

	unknownModel := f.invoke(t, "session/selectModel", map[string]any{
		"request": map[string]any{"sessionId": opened.ID(), "provider": "fake-provider", "model": "nope"},
	}).mustFail(t, CodeBadRequest)
	if got := unknownModel.Details["reason"]; got != "UNKNOWN_MODEL" {
		t.Fatalf("reason = %v, want UNKNOWN_MODEL", got)
	}
	if unknownModel.Details["provider"] != "fake-provider" || unknownModel.Details["model"] != "nope" {
		t.Fatalf("details = %+v", unknownModel.Details)
	}

	unknownProvider := f.invoke(t, "session/selectModel", map[string]any{
		"request": map[string]any{"sessionId": opened.ID(), "provider": "gone", "model": "nope"},
	}).mustFail(t, CodeBadRequest)
	if got := unknownProvider.Details["reason"]; got != "NO_ADAPTER" {
		t.Fatalf("reason = %v, want NO_ADAPTER", got)
	}
	if unknownProvider.Details["provider"] != "gone" {
		t.Fatalf("details = %+v", unknownProvider.Details)
	}

	create := f.invoke(t, "session/create", map[string]any{
		"request": map[string]any{
			"cwd":            f.root,
			"modelSelection": map[string]any{"provider": "gone", "model": "x"},
		},
	}).mustFail(t, CodeBadRequest)
	if got := create.Details["reason"]; got != "NO_ADAPTER" {
		t.Fatalf("reason = %v, want NO_ADAPTER", got)
	}

	def := f.invoke(t, "models/selectDefaultModel", map[string]any{
		"request": map[string]any{"provider": "fake-provider", "model": "nope"},
	}).mustFail(t, CodeBadRequest)
	if got := def.Details["reason"]; got != "UNKNOWN_MODEL" {
		t.Fatalf("reason = %v, want UNKNOWN_MODEL", got)
	}
}
