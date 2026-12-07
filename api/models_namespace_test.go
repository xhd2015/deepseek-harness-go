package api

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
)

// TestModelsNamespaceAnswersTheAlpha3Names proves the bridge this release
// depends on: DSH 0.2.3-alpha.4 moved the catalog to `models/*`
// (docs/upgrade-guide/v0.2.3-alpha.3/models-remote/guide.md), while the embedded
// frontend is still the alpha.3 capture that calls `session/*`. Both names must
// answer the same document or one of the two clients breaks.
func TestModelsNamespaceAnswersTheAlpha3Names(t *testing.T) {
	f := newFixture(t)
	pairs := [][2]string{
		{"models/catalog", "session/modelCatalog"},
		{"models/refreshModelCatalog", "session/refreshModelCatalog"},
	}
	for _, pair := range pairs {
		canonical := decodeAny(t, f.invoke(t, pair[0], map[string]any{}).mustSucceed(t))
		bridge := decodeAny(t, f.invoke(t, pair[1], map[string]any{}).mustSucceed(t))
		if !reflect.DeepEqual(canonical, bridge) {
			t.Fatalf("%s and %s answered different catalogs", pair[0], pair[1])
		}
	}
}

// TestSelectDefaultModelAnswersBothNames covers the third moved method: the
// alpha.3 settings page saves the deployment default under the old name.
func TestSelectDefaultModelAnswersBothNames(t *testing.T) {
	f := newFixture(t)
	for _, method := range []string{"models/selectDefaultModel", "session/selectDefaultModel"} {
		value := f.invoke(t, method, map[string]any{
			"request": map[string]any{"provider": "fake-provider", "model": "fake-model"},
		}).mustSucceed(t)
		var selected struct {
			Selected struct {
				Provider string `json:"provider"`
				Model    string `json:"model"`
			} `json:"selected"`
		}
		decode(t, value, &selected)
		if selected.Selected.Provider != "fake-provider" || selected.Selected.Model != "fake-model" {
			t.Fatalf("%s selected = %+v", method, selected.Selected)
		}
	}
}

// TestInitializeDefaultModelKeepsARoutableDefault: DSH returns untouched when a
// provider API key is configured, which for dsh-go is every deployment whose
// models file resolves. The call must be harmless and repeatable.
func TestInitializeDefaultModelKeepsARoutableDefault(t *testing.T) {
	f := newFixture(t)
	before := decodeAny(t, f.invoke(t, "models/catalog", map[string]any{}).mustSucceed(t))
	for attempt := 0; attempt < 2; attempt++ {
		f.invoke(t, "models/initializeDefaultModel", map[string]any{}).mustSucceed(t)
	}
	after := decodeAny(t, f.invoke(t, "models/catalog", map[string]any{}).mustSucceed(t))
	if !reflect.DeepEqual(before, after) {
		t.Fatal("initializeDefaultModel changed a catalog whose default already resolves")
	}
}

// TestInitializeDefaultModelRepairsAnUnresolvableDefault: the one case where the
// call has work to do. DSH saves the first available model when the stored
// default names something the deployment no longer serves; dsh-go must not leave
// the operator with a default that cannot route.
func TestInitializeDefaultModelRepairsAnUnresolvableDefault(t *testing.T) {
	f := newFixture(t)
	working := modelconfig.Single("fake-provider", "fake-model", "")
	broken := *working
	broken.Default = modelconfig.Selection{Provider: "gone-provider", Model: "gone-model"}
	f.service.cfg.Catalog = &broken

	f.invoke(t, "models/initializeDefaultModel", map[string]any{}).mustSucceed(t)

	var catalog struct {
		Default struct {
			Provider string `json:"provider"`
			Model    string `json:"model"`
		} `json:"default"`
	}
	decode(t, f.invoke(t, "models/catalog", map[string]any{}).mustSucceed(t), &catalog)
	if catalog.Default.Provider != "fake-provider" || catalog.Default.Model != "fake-model" {
		t.Fatalf("default = %+v, want the first routable model", catalog.Default)
	}
}

// decodeAny reads a value the way a client would, so two answers compare by
// content rather than by key order.
func decodeAny(t *testing.T, raw json.RawMessage) any {
	t.Helper()
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		t.Fatalf("decode: %v", err)
	}
	return value
}
