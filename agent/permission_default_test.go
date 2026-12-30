package agent

import (
	"context"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestDefaultPermissionFollowsTheStoredPreset: the deployment default is a
// preset's whole bundle, and a name this build does not offer falls back to
// the composed default instead of starting sessions in an unlabelled gear.
func TestDefaultPermissionFollowsTheStoredPreset(t *testing.T) {
	fake := &fakeModel{answer: "hi"}
	runner, _ := newTestAgent(t, fake)

	if got := runner.DefaultPermission(); got != session.DefaultPermission() {
		t.Fatalf("initial default = %+v, want the composed default", got)
	}
	runner.SetDefaultPermissionPreset("read-only")
	got := runner.DefaultPermission()
	if got.Preset != "read-only" || got.Sandbox != session.SandboxReadOnly || got.Approval != session.ApprovalAsk {
		t.Fatalf("stored default = %+v, want read-only's bundle", got)
	}
	// An unknown name and an empty one both leave the composed default in force:
	// a stale settings document must not invent a gear.
	runner.SetDefaultPermissionPreset("writable-everywhere")
	if got := runner.DefaultPermission(); got != session.DefaultPermission() {
		t.Fatalf("unknown preset default = %+v", got)
	}
	runner.SetDefaultPermissionPreset("danger-full-access")
	runner.SetDefaultPermissionPreset("")
	if got := runner.DefaultPermission(); got != session.DefaultPermission() {
		t.Fatalf("cleared default = %+v", got)
	}
}

// TestNewSessionSeedsTheStoredDefault is the setting's whole effect: the next
// session records the gear the stored default names.
func TestNewSessionSeedsTheStoredDefault(t *testing.T) {
	fake := &fakeModel{answer: "hi"}
	runner, opened := newTestAgent(t, fake)
	runner.SetDefaultPermissionPreset("read-only")

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hello"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	state := session.FoldPermission(opened.Events())
	if state.Preset != "read-only" || state.Sandbox != session.SandboxReadOnly || state.Approval != session.ApprovalAsk {
		t.Fatalf("new session permission = %+v, want the stored default", state)
	}
}

// TestRecordedSessionIgnoresTheNewDefault: once a session recorded its gear, a
// later default change decides only the sessions after it.
func TestRecordedSessionIgnoresTheNewDefault(t *testing.T) {
	fake := &fakeModel{answer: "hi"}
	runner, opened := newTestAgent(t, fake)

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "first"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	runner.SetDefaultPermissionPreset("danger-full-access")
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "second"}}, RPCID: "rpc-2",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	state := session.FoldPermission(opened.Events())
	if state.Preset != session.PresetWorkspaceWrite || state.Sandbox != session.SandboxWorkspaceWrite {
		t.Fatalf("recorded session permission = %+v, want workspace-write", state)
	}
}

// TestPartiallyRecordedSessionFillsFromItsOwnPreset: a session that recorded a
// named preset but not its knobs gets the missing facts from that preset, not
// from the deployment default a later write installed.
func TestPartiallyRecordedSessionFillsFromItsOwnPreset(t *testing.T) {
	fake := &fakeModel{answer: "hi"}
	runner, opened := newTestAgent(t, fake)
	if _, err := opened.Append(session.EventPermissionPreset, map[string]any{"preset": "read-only"}); err != nil {
		t.Fatalf("Append: %v", err)
	}
	runner.SetDefaultPermissionPreset("danger-full-access")

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hello"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	state := session.FoldPermission(opened.Events())
	if state.Preset != "read-only" || state.Sandbox != session.SandboxReadOnly || state.Approval != session.ApprovalAsk {
		t.Fatalf("partially recorded session = %+v, want read-only's bundle", state)
	}
	seen := map[string]bool{}
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventSandboxMode, session.EventApprovalPolicy:
			seen[event.Type] = true
		}
	}
	for _, typ := range []string{session.EventSandboxMode, session.EventApprovalPolicy} {
		if !seen[typ] {
			t.Fatalf("%s was not recorded for the partial session", typ)
		}
	}
}
