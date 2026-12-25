package session

import "github.com/xhd2015/agent-pro/agent/dsh/sessionformat"

// The DSH permission vocabulary and fold (the three knobs, the preset table and
// the fold rule) live in the shared DSH session format core
// (agent-pro/agent/dsh/sessionformat). These aliases and delegates keep this
// package's API unchanged.

const (
	SandboxReadOnly       = sessionformat.SandboxReadOnly
	SandboxWorkspaceWrite = sessionformat.SandboxWorkspaceWrite
	SandboxDangerFull     = sessionformat.SandboxDangerFull
)

const (
	ApprovalAsk   = sessionformat.ApprovalAsk
	ApprovalNever = sessionformat.ApprovalNever
)

const (
	PresetReadOnly       = sessionformat.PresetReadOnly
	PresetWorkspaceWrite = sessionformat.PresetWorkspaceWrite
	PresetDangerFull     = sessionformat.PresetDangerFull
	PresetCustom         = sessionformat.PresetCustom
)

// PermissionState is the folded view of one session's permission knobs.
type PermissionState = sessionformat.PermissionState

// PresetSpec is one row of the preset table.
type PresetSpec = sessionformat.PresetSpec

// DefaultPermission is where a new session starts.
func DefaultPermission() PermissionState { return sessionformat.DefaultPermission() }

// PermissionPresets is the preset table, matching DSH's default configuration.
func PermissionPresets() []PresetSpec { return sessionformat.PermissionPresets() }

// PresetNamed resolves one preset, reporting whether it exists.
func PresetNamed(name string) (PresetSpec, bool) { return sessionformat.PresetNamed(name) }

// DerivePreset names the preset whose knobs match, or "custom" when none does.
func DerivePreset(sandbox, approval string) string {
	return sessionformat.DerivePreset(sandbox, approval)
}

// FoldPermission replays the three permission events.
func FoldPermission(events []Event) PermissionState { return sessionformat.FoldPermission(events) }

// AllowsSandbox reports whether a call may run under the session's sandbox mode.
func AllowsSandbox(requested, effective string) bool {
	return sessionformat.AllowsSandbox(requested, effective)
}
