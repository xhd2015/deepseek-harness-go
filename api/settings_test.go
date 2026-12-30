package api

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/mux"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// settingsDescribe reads settings/describe the way the page does.
func settingsDescribe(t *testing.T, f *fixture) settingsDescribeReply {
	t.Helper()
	var reply settingsDescribeReply
	decode(t, f.invoke(t, "settings/describe", map[string]any{}).mustSucceed(t), &reply)
	return reply
}

// permissionNamespace picks the one namespace this backend owns out of a
// describe answer.
func permissionNamespace(t *testing.T, reply settingsDescribeReply) settingsNamespaceView {
	t.Helper()
	for _, view := range reply.Namespaces {
		if view.NS == settingsNamespacePermission {
			return view
		}
	}
	t.Fatalf("describe carries no %q namespace: %+v", settingsNamespacePermission, reply.Namespaces)
	return settingsNamespaceView{}
}

// invokeService drives one unary call against a Service the fixture did not
// build, so a restarted backend can be asked the same question.
func invokeService(t *testing.T, svc *Service, endpoint string, args any) result {
	t.Helper()
	payload, err := json.Marshal(map[string]any{
		"args": map[string]any{
			"endpoint": endpoint,
			"payload":  map[string]any{"args": args},
		},
	})
	if err != nil {
		t.Fatalf("marshal %s args: %v", endpoint, err)
	}
	stream, err := svc.Open(context.Background(), EndpointInvoke, payload, nil)
	if err != nil {
		var failure *mux.Failure
		if !asFailure(err, &failure) {
			t.Fatalf("%s: %v", endpoint, err)
		}
		return result{Error: failure}
	}
	values := drain(t, stream)
	if len(values) != 1 {
		t.Fatalf("%s emitted %d values, want 1: %s", endpoint, len(values), values)
	}
	var decoded result
	if err := json.Unmarshal(values[0], &decoded); err != nil {
		t.Fatalf("%s: decode %s: %v", endpoint, values[0], err)
	}
	return decoded
}

// TestSettingsDescribeAnswersPermissionNamespace is the shape the permission
// row reads: writable, one namespace, its resolved value and the revision a
// write has to name.
func TestSettingsDescribeAnswersPermissionNamespace(t *testing.T) {
	f := newFixture(t)
	reply := settingsDescribe(t, f)
	if !reply.Writable {
		t.Fatal("describe is not writable")
	}
	if len(reply.Namespaces) != 1 {
		t.Fatalf("namespaces = %+v, want only the permission one", reply.Namespaces)
	}
	view := permissionNamespace(t, reply)
	if view.NS != settingsNamespacePermission {
		t.Fatalf("ns = %q", view.NS)
	}
	if view.Value[settingsFieldDefaultPreset] != session.PresetWorkspaceWrite {
		t.Fatalf("value = %+v, want the composed default", view.Value)
	}
	if view.Base[settingsFieldDefaultPreset] != session.PresetWorkspaceWrite {
		t.Fatalf("base = %+v", view.Base)
	}
	if view.User != nil {
		t.Fatalf("user = %+v, want no override yet", view.User)
	}
	if view.Revision != 0 {
		t.Fatalf("revision = %d, want 0", view.Revision)
	}
	if view.Applies != "live" || view.AutoGenerate {
		t.Fatalf("applies/autoGenerate = %q/%v", view.Applies, view.AutoGenerate)
	}
}

// TestSettingsMutateSetsDefaultAndCatalogReportsIt is the one write the page
// makes: the stored default and the catalog's defaultPreset move together.
func TestSettingsMutateSetsDefaultAndCatalogReportsIt(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	value := f.invoke(t, "settings/mutate", map[string]any{
		"ns":  settingsNamespacePermission,
		"ops": []map[string]any{{"op": "set", "path": []string{settingsFieldDefaultPreset}, "value": "read-only"}},
	}).mustSucceed(t)
	var view settingsNamespaceView
	decode(t, value, &view)
	if view.Value[settingsFieldDefaultPreset] != "read-only" {
		t.Fatalf("value = %+v", view.Value)
	}
	if view.User[settingsFieldDefaultPreset] != "read-only" {
		t.Fatalf("user = %+v", view.User)
	}
	if view.Revision != 1 {
		t.Fatalf("revision = %d, want 1", view.Revision)
	}

	var catalog struct {
		DefaultPreset  string `json:"defaultPreset"`
		DefaultOptions []struct {
			Value       string `json:"value"`
			Name        string `json:"name"`
			Description string `json:"description"`
		} `json:"defaultOptions"`
	}
	decode(t, f.invoke(t, "permissionPresets/catalog", map[string]any{
		"sessionId": opened.ID(),
	}).mustSucceed(t), &catalog)
	if catalog.DefaultPreset != "read-only" {
		t.Fatalf("catalog.defaultPreset = %q, want the stored default", catalog.DefaultPreset)
	}
	// The settings row maps its choices out of defaultOptions; a bare list of
	// names would leave the row with no label for any choice.
	if len(catalog.DefaultOptions) != len(session.PermissionPresets()) {
		t.Fatalf("defaultOptions = %+v", catalog.DefaultOptions)
	}
	for _, option := range catalog.DefaultOptions {
		if option.Value == "" || option.Name == "" || option.Description == "" {
			t.Fatalf("defaultOptions entry is incomplete: %+v", option)
		}
	}
}

// TestNewSessionAfterMutateStartsAtNewDefault is the point of the setting: the
// next session records the gear the default names, all three records.
func TestNewSessionAfterMutateStartsAtNewDefault(t *testing.T) {
	f := newFixture(t)
	f.service.cfg.SetDefaultPermission = f.runner.SetDefaultPermissionPreset
	f.invoke(t, "settings/mutate", map[string]any{
		"ns":  settingsNamespacePermission,
		"ops": []map[string]any{{"op": "set", "path": []string{settingsFieldDefaultPreset}, "value": "read-only"}},
	}).mustSucceed(t)

	opened := f.createSession(t)
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(),
			"content":   []map[string]any{{"type": "text", "text": "hello"}},
		},
	}).mustSucceed(t)

	state := session.FoldPermission(opened.Events())
	if state.Preset != "read-only" || state.Sandbox != session.SandboxReadOnly || state.Approval != session.ApprovalAsk {
		t.Fatalf("new session permission = %+v, want the stored default", state)
	}
}

// TestExistingSessionKeepsItsPermission: a default change decides the next
// session, never one that already recorded its gear.
func TestExistingSessionKeepsItsPermission(t *testing.T) {
	f := newFixture(t)
	f.service.cfg.SetDefaultPermission = f.runner.SetDefaultPermissionPreset

	before := f.createSession(t)
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": before.ID(),
			"content":   []map[string]any{{"type": "text", "text": "first"}},
		},
	}).mustSucceed(t)
	if got := session.FoldPermission(before.Events()).Preset; got != session.PresetWorkspaceWrite {
		t.Fatalf("first session preset = %q", got)
	}

	f.invoke(t, "settings/mutate", map[string]any{
		"ns":  settingsNamespacePermission,
		"ops": []map[string]any{{"op": "set", "path": []string{settingsFieldDefaultPreset}, "value": "danger-full-access"}},
	}).mustSucceed(t)

	after := f.createSession(t)
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": after.ID(),
			"content":   []map[string]any{{"type": "text", "text": "second"}},
		},
	}).mustSucceed(t)
	if got := session.FoldPermission(after.Events()); got.Preset != session.PresetDangerFull || got.Approval != session.ApprovalNever {
		t.Fatalf("second session permission = %+v, want danger-full-access", got)
	}
	// The earlier session keeps the gear it recorded, even across a reopen.
	reopened, err := f.store.Open(before.ID())
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	if got := session.FoldPermission(reopened.Events()); got.Preset != session.PresetWorkspaceWrite || got.Sandbox != session.SandboxWorkspaceWrite {
		t.Fatalf("earlier session permission = %+v, want workspace-write", got)
	}
}

// TestSettingsMutateRefusesStaleRevision: a write names the revision it read,
// so an editor showing an outdated value cannot overwrite a newer one.
func TestSettingsMutateRefusesStaleRevision(t *testing.T) {
	f := newFixture(t)
	set := func(preset string, expected *int) result {
		args := map[string]any{
			"ns":  settingsNamespacePermission,
			"ops": []map[string]any{{"op": "set", "path": []string{settingsFieldDefaultPreset}, "value": preset}},
		}
		if expected != nil {
			args["expectedRevision"] = *expected
		}
		return f.invoke(t, "settings/mutate", args)
	}
	zero := 0
	set("read-only", &zero).mustSucceed(t)

	// The page still holds revision 0: its write must be refused and change nothing.
	failure := set("danger-full-access", &zero).mustFail(t, CodeSettingsConflict)
	if failure.Details["actual"] != float64(1) || failure.Details["expected"] != float64(0) {
		t.Fatalf("conflict details = %+v", failure.Details)
	}
	if got := permissionNamespace(t, settingsDescribe(t, f)).Value[settingsFieldDefaultPreset]; got != "read-only" {
		t.Fatalf("value after refused write = %v", got)
	}
	// Reading again gives the revision the next write names.
	one := 1
	set("danger-full-access", &one).mustSucceed(t)
	view := permissionNamespace(t, settingsDescribe(t, f))
	if view.Value[settingsFieldDefaultPreset] != "danger-full-access" || view.Revision != 2 {
		t.Fatalf("view = %+v", view)
	}
}

// TestSettingsWriteRefusals keeps every malformed or unoffered input out of the
// document: a name the runner cannot start a session in is not a default.
func TestSettingsWriteRefusals(t *testing.T) {
	f := newFixture(t)
	before := permissionNamespace(t, settingsDescribe(t, f))

	f.invoke(t, "settings/mutate", map[string]any{
		"ns":  settingsNamespacePermission,
		"ops": []map[string]any{{"op": "set", "path": []string{settingsFieldDefaultPreset}, "value": "writable-everywhere"}},
	}).mustFail(t, CodeSettingsRejected)
	f.invoke(t, "settings/mutate", map[string]any{
		"ns":  "llm-deepseek",
		"ops": []map[string]any{{"op": "set", "path": []string{settingsFieldDefaultPreset}, "value": "read-only"}},
	}).mustFail(t, CodeSettingsRejected)
	f.invoke(t, "settings/mutate", map[string]any{
		"ops": []map[string]any{{"op": "set", "path": []string{settingsFieldDefaultPreset}, "value": "read-only"}},
	}).mustFail(t, CodeBadRequest)
	f.invoke(t, "settings/mutate", map[string]any{
		"ns":  settingsNamespacePermission,
		"ops": []map[string]any{{"op": "set", "path": []string{"presets", "read-only", "sandbox"}, "value": "read-only"}},
	}).mustFail(t, CodeSettingsRejected)
	f.invoke(t, "settings/mutate", map[string]any{
		"ns":  settingsNamespacePermission,
		"ops": []map[string]any{{"op": "merge", "path": []string{settingsFieldDefaultPreset}}},
	}).mustFail(t, CodeSettingsRejected)
	f.invoke(t, "settings/update", map[string]any{
		"ns":    settingsNamespacePermission,
		"patch": map[string]any{"sandbox": "read-only"},
	}).mustFail(t, CodeSettingsRejected)

	after := permissionNamespace(t, settingsDescribe(t, f))
	if after.Value[settingsFieldDefaultPreset] != before.Value[settingsFieldDefaultPreset] || after.Revision != before.Revision {
		t.Fatalf("refusals changed the document: %+v -> %+v", before, after)
	}
	if got := f.runner.DefaultPermission(); got.Preset != session.PresetWorkspaceWrite {
		t.Fatalf("runner default = %+v, want the composed default", got)
	}
}

// TestSettingsUnsetAndReplaceReturnToTheComposedDefault: the user layer is a
// real layer — removing it puts the shipped default back.
func TestSettingsUnsetAndReplaceReturnToTheComposedDefault(t *testing.T) {
	f := newFixture(t)
	f.service.cfg.SetDefaultPermission = f.runner.SetDefaultPermissionPreset
	setReadOnly := map[string]any{
		"ns":  settingsNamespacePermission,
		"ops": []map[string]any{{"op": "set", "path": []string{settingsFieldDefaultPreset}, "value": "read-only"}},
	}
	f.invoke(t, "settings/mutate", setReadOnly).mustSucceed(t)
	if got := f.runner.DefaultPermission(); got.Preset != "read-only" {
		t.Fatalf("runner default = %+v", got)
	}

	// unset removes the override; the composed default is in force again.
	f.invoke(t, "settings/mutate", map[string]any{
		"ns":  settingsNamespacePermission,
		"ops": []map[string]any{{"op": "unset", "path": []string{settingsFieldDefaultPreset}}},
	}).mustSucceed(t)
	view := permissionNamespace(t, settingsDescribe(t, f))
	if view.Value[settingsFieldDefaultPreset] != session.PresetWorkspaceWrite || view.User != nil {
		t.Fatalf("after unset: %+v", view)
	}
	if got := f.runner.DefaultPermission(); got.Preset != session.PresetWorkspaceWrite {
		t.Fatalf("runner default after unset = %+v", got)
	}

	// update merges: a patch that does not name the field keeps it.
	f.invoke(t, "settings/update", map[string]any{
		"ns":    settingsNamespacePermission,
		"patch": map[string]any{settingsFieldDefaultPreset: "danger-full-access"},
	}).mustSucceed(t)
	view = permissionNamespace(t, settingsDescribe(t, f))
	if view.Value[settingsFieldDefaultPreset] != "danger-full-access" {
		t.Fatalf("after update: %+v", view)
	}
	f.invoke(t, "settings/update", map[string]any{
		"ns":    settingsNamespacePermission,
		"patch": map[string]any{},
	}).mustSucceed(t)
	view = permissionNamespace(t, settingsDescribe(t, f))
	if view.Value[settingsFieldDefaultPreset] != "danger-full-access" {
		t.Fatalf("empty update dropped the value: %+v", view)
	}

	// replace is wholesale: an omitted field drops the override.
	f.invoke(t, "settings/replace", map[string]any{
		"ns":      settingsNamespacePermission,
		"section": map[string]any{},
	}).mustSucceed(t)
	view = permissionNamespace(t, settingsDescribe(t, f))
	if view.Value[settingsFieldDefaultPreset] != session.PresetWorkspaceWrite || view.User != nil {
		t.Fatalf("after empty replace: %+v", view)
	}
}

// TestSettingsPersistBeforeApplying mirrors the other deployment options: the
// file is written before the running default changes, so a failed write leaves
// both agreeing on the previous value.
func TestSettingsPersistBeforeApplying(t *testing.T) {
	f := newFixture(t)
	dir := t.TempDir()
	f.service.cfg.SaveSettings = func(next Settings) error { return SaveSettings(dir, next) }
	f.service.cfg.SetDefaultPermission = f.runner.SetDefaultPermissionPreset

	f.invoke(t, "settings/mutate", map[string]any{
		"ns":  settingsNamespacePermission,
		"ops": []map[string]any{{"op": "set", "path": []string{settingsFieldDefaultPreset}, "value": "read-only"}},
	}).mustSucceed(t)
	loaded, err := LoadSettings(dir)
	if err != nil {
		t.Fatalf("LoadSettings: %v", err)
	}
	if loaded.PermissionDefaultPreset != "read-only" || loaded.Revision != 1 {
		t.Fatalf("stored settings = %+v", loaded)
	}

	f.service.cfg.SaveSettings = func(Settings) error { return errors.New("disk full") }
	f.invoke(t, "settings/mutate", map[string]any{
		"ns":  settingsNamespacePermission,
		"ops": []map[string]any{{"op": "set", "path": []string{settingsFieldDefaultPreset}, "value": "danger-full-access"}},
	}).mustFail(t, CodeInternal)
	if got := f.runner.DefaultPermission(); got.Preset != "read-only" {
		t.Fatalf("failed save changed the runner default: %+v", got)
	}
	if got := permissionNamespace(t, settingsDescribe(t, f)).Value[settingsFieldDefaultPreset]; got != "read-only" {
		t.Fatalf("failed save changed the view: %v", got)
	}
}

// TestSettingsSurviveRestart: a new process over the same data directory
// answers the stored value, the revision and the user layer.
func TestSettingsSurviveRestart(t *testing.T) {
	dir := t.TempDir()
	if err := SaveSettings(dir, Settings{PermissionDefaultPreset: "read-only", Revision: 3}); err != nil {
		t.Fatalf("SaveSettings: %v", err)
	}
	loaded, err := LoadSettings(dir)
	if err != nil {
		t.Fatalf("LoadSettings: %v", err)
	}
	restarted := New(Config{Settings: &loaded})
	var reply settingsDescribeReply
	decode(t, invokeService(t, restarted, "settings/describe", map[string]any{}).mustSucceed(t), &reply)
	view := permissionNamespace(t, reply)
	if view.Value[settingsFieldDefaultPreset] != "read-only" || view.Revision != 3 {
		t.Fatalf("restarted view = %+v", view)
	}
	if view.User[settingsFieldDefaultPreset] != "read-only" {
		t.Fatalf("restarted user = %+v", view.User)
	}
}

// TestSettingsCorruptFileFailsBoot: a document this build cannot honour is an
// error, never a silent reset to another gear.
func TestSettingsCorruptFileFailsBoot(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, settingsFileName)
	cases := map[string]string{
		"broken json":       `{`,
		"unknown version":   `{"version":9}`,
		"unknown preset":    `{"version":1,"namespaces":{"permission":{"defaultPreset":"writable-everywhere"}}}`,
		"negative revision": `{"version":1,"namespaces":{"permission":{"defaultPreset":"read-only","revision":-1}}}`,
	}
	for name, body := range cases {
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadSettings(dir); err == nil {
			t.Fatalf("%s: LoadSettings accepted %s", name, body)
		}
	}
	// A missing file is a fresh deployment, not an error.
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	empty, err := LoadSettings(dir)
	if err != nil || empty != (Settings{}) {
		t.Fatalf("missing file = %+v, %v", empty, err)
	}
}
