package api

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/xhd2015/deepseek-harness-go/mux"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// Settings are the deployment options a page edits through DSH's settings/*
// Remote namespace, instead of a runner-specific method of our own. One
// namespace exists here: `permission`, holding the preset a new session starts
// in. Both the namespace and the field keep DSH's own names
// (`packages/interaction/permission-presets/src/index.ts`), because the page
// that edits them is DSH's.
//
// The value belongs to the deployment, never to a session: a later change
// decides only what the next session starts in. A session that recorded its
// gear keeps it.
const (
	settingsFileName = "settings.json"
	settingsVersion  = 1

	// settingsNamespacePermission is the profile entry id of DSH's permission
	// presets plugin, which is also the settings namespace it owns.
	settingsNamespacePermission = "permission"
	// settingsFieldDefaultPreset is the one volatile field of that entry.
	settingsFieldDefaultPreset = "defaultPreset"
)

// Settings is the durable settings document of one data directory.
type Settings struct {
	// PermissionDefaultPreset is the preset a new session starts in. Empty
	// means the composed default (session.DefaultPermission()) stays in force.
	PermissionDefaultPreset string
	// Revision is the permission namespace's revision this value was read at.
	// A write names the revision it read, so an editor that read an older
	// document is refused instead of overwriting a concurrent change.
	Revision int
}

type settingsFile struct {
	Version    int                        `json:"version"`
	Namespaces map[string]json.RawMessage `json:"namespaces,omitempty"`
}

type permissionSettingsFile struct {
	DefaultPreset string `json:"defaultPreset,omitempty"`
	Revision      int    `json:"revision,omitempty"`
}

// LoadSettings reads the settings document for one data directory.
//
// A missing file is a fresh deployment, not an error: no namespace carries a
// user override. A corrupt file, an unknown version, or a preset the runner
// does not offer is an error rather than a silent fallback, because a default
// that cannot be read must not quietly become a different one.
func LoadSettings(dataDir string) (Settings, error) {
	if strings.TrimSpace(dataDir) == "" {
		return Settings{}, nil
	}
	path := filepath.Join(dataDir, settingsFileName)
	body, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return Settings{}, nil
		}
		return Settings{}, fmt.Errorf("read %s: %w", settingsFileName, err)
	}
	var file settingsFile
	if err := json.Unmarshal(body, &file); err != nil {
		return Settings{}, fmt.Errorf("parse %s: %w", settingsFileName, err)
	}
	if file.Version != 0 && file.Version != settingsVersion {
		return Settings{}, fmt.Errorf("%s: unsupported version %d", settingsFileName, file.Version)
	}
	raw, ok := file.Namespaces[settingsNamespacePermission]
	if !ok {
		return Settings{}, nil
	}
	var section permissionSettingsFile
	if err := json.Unmarshal(raw, &section); err != nil {
		return Settings{}, fmt.Errorf("parse %s: namespace %s: %w", settingsFileName, settingsNamespacePermission, err)
	}
	if section.Revision < 0 {
		return Settings{}, fmt.Errorf("%s: namespace %s: revision must not be negative: %d",
			settingsFileName, settingsNamespacePermission, section.Revision)
	}
	preset := strings.TrimSpace(section.DefaultPreset)
	if preset != "" {
		if _, ok := session.PresetNamed(preset); !ok {
			return Settings{}, fmt.Errorf("%s: namespace %s: unknown default preset %q (%s)",
				settingsFileName, settingsNamespacePermission, preset, permissionPresetNames())
		}
	}
	return Settings{PermissionDefaultPreset: preset, Revision: section.Revision}, nil
}

// SaveSettings writes the settings document for one data directory
// atomically: a reader never sees a half-written file, and a failed write
// leaves the previous value in force. An empty data directory has no
// durability; the caller's copy still applies in memory.
func SaveSettings(dataDir string, settings Settings) error {
	if strings.TrimSpace(dataDir) == "" {
		return nil
	}
	preset := strings.TrimSpace(settings.PermissionDefaultPreset)
	if preset != "" {
		if _, ok := session.PresetNamed(preset); !ok {
			return fmt.Errorf("%s: namespace %s: unknown default preset %q (%s)",
				settingsFileName, settingsNamespacePermission, preset, permissionPresetNames())
		}
	}
	section, err := json.Marshal(permissionSettingsFile{DefaultPreset: preset, Revision: settings.Revision})
	if err != nil {
		return fmt.Errorf("encode %s: %w", settingsFileName, err)
	}
	body, err := json.Marshal(settingsFile{
		Version:    settingsVersion,
		Namespaces: map[string]json.RawMessage{settingsNamespacePermission: section},
	})
	if err != nil {
		return fmt.Errorf("encode %s: %w", settingsFileName, err)
	}
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return fmt.Errorf("write %s: %w", settingsFileName, err)
	}
	path := filepath.Join(dataDir, settingsFileName)
	temp := path + ".tmp"
	if err := os.WriteFile(temp, append(body, '\n'), 0o644); err != nil {
		return fmt.Errorf("write %s: %w", settingsFileName, err)
	}
	if err := os.Rename(temp, path); err != nil {
		return fmt.Errorf("replace %s: %w", settingsFileName, err)
	}
	return nil
}

// permissionPresetNames lists the presets the runner offers, for a refusal
// sentence that says what was allowed instead of only what was wrong.
func permissionPresetNames() string {
	names := make([]string, 0, len(session.PermissionPresets()))
	for _, preset := range session.PermissionPresets() {
		names = append(names, preset.Name)
	}
	return "expected one of: " + strings.Join(names, ", ")
}

// CodeSettingsConflict is DSH's refusal for a write that named a revision the
// document has moved past; CodeSettingsRejected is its refusal for a value the
// namespace will not take. A client switches on them, so they are contract.
const (
	CodeSettingsConflict = "settings/conflict"
	CodeSettingsRejected = "settings/rejected"
)

// settingsStore is this process's copy of the permission namespace. One writer
// means a successful write cannot leave the file and the running default
// disagreeing: the file is written first and the copy follows.
type settingsStore struct {
	mu       sync.Mutex
	preset   string
	revision int
}

func (s *settingsStore) current() (preset string, revision int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.preset, s.revision
}

func (s *settingsStore) set(preset string, revision int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.preset = preset
	s.revision = revision
}

// settingsDescribeReply is DSH's SettingsDescribeValue.
type settingsDescribeReply struct {
	Writable    bool                    `json:"writable"`
	HasDocument bool                    `json:"hasDocument"`
	Namespaces  []settingsNamespaceView `json:"namespaces"`
}

// settingsNamespaceView is DSH's SettingsNamespaceView, carrying the fields the
// permission row reads (value.defaultPreset, revision) beside the ones a page
// uses to decide whether to render it at all.
type settingsNamespaceView struct {
	AutoGenerate bool           `json:"autoGenerate"`
	NS           string         `json:"ns"`
	Schema       map[string]any `json:"schema"`
	Value        map[string]any `json:"value"`
	Base         map[string]any `json:"base"`
	User         map[string]any `json:"user,omitempty"`
	Applies      string         `json:"applies"`
	Secrets      []any          `json:"secrets"`
	Revision     int            `json:"revision"`
}

type settingsPathOp struct {
	Op    string          `json:"op"`
	Path  []string        `json:"path"`
	Value json.RawMessage `json:"value"`
}

// settingsDescribe answers settings/describe: every namespace this backend
// lets a page edit. The permission namespace is the only one.
func (s *Service) settingsDescribe(args json.RawMessage) (any, error) {
	var request struct{}
	if err := decodeArgs(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	return settingsDescribeReply{
		Writable:    true,
		HasDocument: s.cfg.SaveSettings != nil,
		Namespaces:  []settingsNamespaceView{s.permissionSettingsView()},
	}, nil
}

// settingsMutate answers settings/mutate: path-addressed edits to one
// namespace's stored user section, resolved against the section as stored.
func (s *Service) settingsMutate(args json.RawMessage) (any, error) {
	var request struct {
		NS               string           `json:"ns"`
		Ops              []settingsPathOp `json:"ops"`
		ExpectedRevision *int             `json:"expectedRevision"`
	}
	if err := decodeArgs(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if err := s.requirePermissionNamespace(request.NS); err != nil {
		return nil, err
	}
	preset := s.permissionSettingsPreset()
	for _, op := range request.Ops {
		next, err := applySettingsOp(preset, op)
		if err != nil {
			return nil, err
		}
		preset = next
	}
	return s.commitPermissionSettings(preset, request.ExpectedRevision)
}

// settingsUpdate answers settings/update: a patch merged into one namespace's
// stored user section. A field the patch does not name keeps its value.
func (s *Service) settingsUpdate(args json.RawMessage) (any, error) {
	var request struct {
		NS               string                     `json:"ns"`
		Patch            map[string]json.RawMessage `json:"patch"`
		ExpectedRevision *int                       `json:"expectedRevision"`
	}
	if err := decodeArgs(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if err := s.requirePermissionNamespace(request.NS); err != nil {
		return nil, err
	}
	preset, err := permissionSettingsSection(request.Patch, s.permissionSettingsPreset())
	if err != nil {
		return nil, err
	}
	return s.commitPermissionSettings(preset, request.ExpectedRevision)
}

// settingsReplace answers settings/replace: one namespace's stored user
// section replaced wholesale. A field the section omits is no longer a user
// override.
func (s *Service) settingsReplace(args json.RawMessage) (any, error) {
	var request struct {
		NS               string                     `json:"ns"`
		Section          map[string]json.RawMessage `json:"section"`
		ExpectedRevision *int                       `json:"expectedRevision"`
	}
	if err := decodeArgs(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if err := s.requirePermissionNamespace(request.NS); err != nil {
		return nil, err
	}
	preset, err := permissionSettingsSection(request.Section, "")
	if err != nil {
		return nil, err
	}
	return s.commitPermissionSettings(preset, request.ExpectedRevision)
}

// requirePermissionNamespace refuses a namespace this backend does not own. A
// missing name is a malformed request; an unknown name is the settings
// service's refusal, which is the pair DSH's own controller answers.
func (s *Service) requirePermissionNamespace(ns string) error {
	if strings.TrimSpace(ns) == "" {
		return fail(CodeBadRequest, "settings namespace is required")
	}
	if ns != settingsNamespacePermission {
		return &mux.Failure{
			Code:    CodeSettingsRejected,
			Message: fmt.Sprintf("unknown settings namespace %q", ns),
			Details: map[string]any{"ns": ns},
		}
	}
	return nil
}

// applySettingsOp resolves one path-addressed edit against the stored section.
// Only the one field this namespace owns exists, so any other path is refused
// rather than written somewhere no reader looks.
func applySettingsOp(preset string, op settingsPathOp) (string, error) {
	if !sameSettingsPath(op.Path) {
		return "", &mux.Failure{
			Code:    CodeSettingsRejected,
			Message: fmt.Sprintf("unsupported settings path %v in namespace %s", op.Path, settingsNamespacePermission),
			Details: map[string]any{"ns": settingsNamespacePermission},
		}
	}
	switch op.Op {
	case "set":
		value, err := permissionPresetOf(op.Value)
		if err != nil {
			return "", err
		}
		return value, nil
	case "unset":
		return "", nil
	default:
		return "", &mux.Failure{
			Code:    CodeSettingsRejected,
			Message: fmt.Sprintf("unsupported settings op %q", op.Op),
			Details: map[string]any{"ns": settingsNamespacePermission},
		}
	}
}

// permissionSettingsSection reads a whole section (replace) or a patch
// (update). `keep` is the preset a field the patch omits keeps; a replacement
// passes an empty one so an omitted field drops its override.
func permissionSettingsSection(fields map[string]json.RawMessage, keep string) (string, error) {
	preset := keep
	for name, raw := range fields {
		if name != settingsFieldDefaultPreset {
			return "", &mux.Failure{
				Code:    CodeSettingsRejected,
				Message: fmt.Sprintf("unknown field %q in namespace %s", name, settingsNamespacePermission),
				Details: map[string]any{"ns": settingsNamespacePermission},
			}
		}
		value, err := permissionPresetOf(raw)
		if err != nil {
			return "", err
		}
		preset = value
	}
	return preset, nil
}

// permissionPresetOf validates one written value. Only a preset the runner
// offers may become the default: a name it does not know would start the next
// session in a gear no page can label.
func permissionPresetOf(raw json.RawMessage) (string, error) {
	var value string
	if len(raw) > 0 {
		if err := json.Unmarshal(raw, &value); err != nil {
			return "", &mux.Failure{
				Code:    CodeSettingsRejected,
				Message: fmt.Sprintf("namespace %s: %s must be a string", settingsNamespacePermission, settingsFieldDefaultPreset),
				Details: map[string]any{"ns": settingsNamespacePermission},
			}
		}
	}
	value = strings.TrimSpace(value)
	if _, ok := session.PresetNamed(value); !ok {
		return "", &mux.Failure{
			Code:    CodeSettingsRejected,
			Message: fmt.Sprintf("namespace %s: unknown default preset %q (%s)", settingsNamespacePermission, value, permissionPresetNames()),
			Details: map[string]any{"ns": settingsNamespacePermission},
		}
	}
	return value, nil
}

// commitPermissionSettings checks the revision, persists, then applies. The
// file is written before the running default changes, so a failed write leaves
// the two agreeing on the previous value.
func (s *Service) commitPermissionSettings(preset string, expected *int) (any, error) {
	_, revision := s.settings.current()
	if expected != nil && *expected != revision {
		return nil, &mux.Failure{
			Code:    CodeSettingsConflict,
			Message: fmt.Sprintf("settings namespace %s moved from revision %d to %d; re-read and apply again", settingsNamespacePermission, *expected, revision),
			Details: map[string]any{"ns": settingsNamespacePermission, "expected": *expected, "actual": revision},
		}
	}
	next := Settings{PermissionDefaultPreset: preset, Revision: revision + 1}
	if s.cfg.SaveSettings != nil {
		if err := s.cfg.SaveSettings(next); err != nil {
			return nil, fail(CodeInternal, err.Error())
		}
	}
	s.settings.set(preset, next.Revision)
	// The runner's own default follows the write: the next session that records
	// its gear seeds from it, while every session that already did keeps its own.
	if s.cfg.SetDefaultPermission != nil {
		s.cfg.SetDefaultPermission(preset)
	}
	return s.permissionSettingsView(), nil
}

// permissionSettingsView answers the permission namespace the way DSH's
// settings form describes it: the resolved value beside the user layer that
// overrides the base, at the revision the write must name.
func (s *Service) permissionSettingsView() settingsNamespaceView {
	preset, revision := s.settings.current()
	view := settingsNamespaceView{
		AutoGenerate: false,
		NS:           settingsNamespacePermission,
		// The permission row renders its own picker, so no page is generated
		// from this schema. It is a description, not a form.
		Schema:  map[string]any{"type": "object"},
		Value:   map[string]any{settingsFieldDefaultPreset: s.defaultPermissionPreset()},
		Base:    map[string]any{settingsFieldDefaultPreset: session.DefaultPermission().Preset},
		Applies: "live",
		Secrets: []any{},
		// Every view reads the revision the document is at, so the copy that
		// travels back with a write is the one the next write compares against.
		Revision: revision,
	}
	if preset != "" {
		view.User = map[string]any{settingsFieldDefaultPreset: preset}
	}
	return view
}

// permissionSettingsPreset is the user's stored default, empty when the
// composed default is in force.
func (s *Service) permissionSettingsPreset() string {
	preset, _ := s.settings.current()
	return preset
}

// defaultPermissionPreset is the preset a new session starts in: the stored
// one when there is one, otherwise the composed default.
func (s *Service) defaultPermissionPreset() string {
	if preset := s.permissionSettingsPreset(); preset != "" {
		return preset
	}
	return session.DefaultPermission().Preset
}

// defaultPermission is defaultPermissionPreset as the three knobs a session
// records. A stored name that the runner no longer offers (an older document,
// a removed preset) falls back to the composed default instead of starting a
// session in a gear no preset describes.
func (s *Service) defaultPermission() session.PermissionState {
	if preset := s.permissionSettingsPreset(); preset != "" {
		if spec, ok := session.PresetNamed(preset); ok {
			return session.PermissionState{
				Preset:   spec.Name,
				Sandbox:  spec.Sandbox,
				Approval: spec.Approval,
			}
		}
	}
	return session.DefaultPermission()
}

// sameSettingsPath reports whether an edit addresses the one field this
// namespace owns.
func sameSettingsPath(path []string) bool {
	return len(path) == 1 && path[0] == settingsFieldDefaultPreset
}
