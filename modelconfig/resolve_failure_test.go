package modelconfig

import (
	"errors"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
)

// Route failures carry DSH's LLM_FAILURE_CODES instead of a plain error that the
// turn would flatten to UNKNOWN (packages/llm/llm/src/error.ts).
func TestResolveFailuresCarryDSHCodes(t *testing.T) {
	catalog, err := LoadPatch(writePatch(t, patchFixture))
	if err != nil {
		t.Fatalf("load patch: %v", err)
	}

	cases := []struct {
		name    string
		select_ Selection
		code    string
		message string
	}{
		{
			name:    "unknown provider",
			select_: Selection{Provider: "other", Model: "grok-4.7"},
			code:    llm.CodeNoAdapter,
			message: `no adapter registered for provider "other"`,
		},
		{
			name:    "unknown model",
			select_: Selection{Provider: "llm-proxy-grok", Model: "grok-9"},
			code:    llm.CodeUnknownModel,
			message: `provider "llm-proxy-grok" has no configured model "grok-9"`,
		},
		{
			name:    "unsupported reasoning effort",
			select_: Selection{Provider: "llm-proxy-grok", Model: "grok-4.7", ReasoningEffort: "max"},
			code:    llm.CodeUnsupportedReasoningEffort,
			message: `provider "llm-proxy-grok" model "grok-4.7" does not support reasoning effort "max"`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := catalog.Resolve(tc.select_)
			var failure *llm.Failure
			if !errors.As(err, &failure) {
				t.Fatalf("error = %v, want a *llm.Failure", err)
			}
			if failure.Code != tc.code {
				t.Fatalf("code = %q, want %q", failure.Code, tc.code)
			}
			if failure.Message != tc.message {
				t.Fatalf("message = %q, want %q", failure.Message, tc.message)
			}
		})
	}
}

func TestResolveWithNoDefaultNamesNoSelection(t *testing.T) {
	_, err := (&Catalog{}).Resolve(Selection{})
	if !errors.Is(err, ErrNoModelSelection) {
		t.Fatalf("error = %v, want ErrNoModelSelection", err)
	}
	if !strings.Contains(err.Error(), "no provider/model selection") {
		t.Fatalf("error = %q, want the no-selection sentence", err)
	}
	var nilCatalog *Catalog
	if _, err := nilCatalog.Resolve(Selection{}); !errors.Is(err, ErrNoModelCatalog) {
		t.Fatalf("nil catalog error = %v, want ErrNoModelCatalog", err)
	}
}
