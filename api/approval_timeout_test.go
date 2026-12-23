package api

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
)

type approvalTimeoutResponse struct {
	ApprovalTimeoutMs int64  `json:"approvalTimeoutMs"`
	Source            string `json:"source"`
}

func TestApprovalTimeoutEndpointReadsAndSets(t *testing.T) {
	f := newFixture(t)
	// The shipped answer is no window: waiting indefinitely is the default.
	var reply approvalTimeoutResponse
	decode(t, f.invoke(t, "approval/timeout", map[string]any{
		"request": map[string]any{},
	}).mustSucceed(t), &reply)
	if reply.ApprovalTimeoutMs != 0 || reply.Source != "default" {
		t.Fatalf("default reply = %+v, want 0 from default", reply)
	}
	set := f.invoke(t, "approval/timeout/set", map[string]any{
		"request": map[string]any{"approvalTimeoutMs": 60000},
	}).mustSucceed(t)
	decode(t, set, &reply)
	if reply.ApprovalTimeoutMs != 60000 || reply.Source != "default" {
		t.Fatalf("set reply = %+v", reply)
	}
	if got := f.runner.ApprovalTimeout(); got.Default != time.Minute {
		t.Fatalf("runner default window = %s, want 1m", got.Default)
	}
	decode(t, f.invoke(t, "approval/timeout", map[string]any{
		"request": map[string]any{},
	}).mustSucceed(t), &reply)
	if reply.ApprovalTimeoutMs != 60000 {
		t.Fatalf("read after set = %+v", reply)
	}
	// A named session writes only its own override and reads it back as such.
	sessionSet := f.invoke(t, "approval/timeout/set", map[string]any{
		"request": map[string]any{"sessionId": "session-a", "approvalTimeoutMs": 1500},
	}).mustSucceed(t)
	decode(t, sessionSet, &reply)
	if reply.ApprovalTimeoutMs != 1500 || reply.Source != "session" {
		t.Fatalf("session set reply = %+v", reply)
	}
	decode(t, f.invoke(t, "approval/timeout", map[string]any{
		"request": map[string]any{"sessionId": "session-a"},
	}).mustSucceed(t), &reply)
	if reply.ApprovalTimeoutMs != 1500 || reply.Source != "session" {
		t.Fatalf("session read = %+v", reply)
	}
	// A session with no override follows the default again.
	decode(t, f.invoke(t, "approval/timeout", map[string]any{
		"request": map[string]any{"sessionId": "session-b"},
	}).mustSucceed(t), &reply)
	if reply.ApprovalTimeoutMs != 60000 || reply.Source != "default" {
		t.Fatalf("session without override = %+v", reply)
	}
	// A clear drops the session override so the session follows the default again.
	f.invoke(t, "approval/timeout/set", map[string]any{
		"request": map[string]any{"sessionId": "session-a", "clear": true},
	}).mustSucceed(t)
	decode(t, f.invoke(t, "approval/timeout", map[string]any{
		"request": map[string]any{"sessionId": "session-a"},
	}).mustSucceed(t), &reply)
	if reply.ApprovalTimeoutMs != 60000 || reply.Source != "default" {
		t.Fatalf("cleared session override = %+v", reply)
	}
	f.invoke(t, "approval/timeout/set", map[string]any{
		"request": map[string]any{"clear": true},
	}).mustFail(t, CodeBadRequest)
	// Zero clears the default back to "wait indefinitely".
	f.invoke(t, "approval/timeout/set", map[string]any{
		"request": map[string]any{"approvalTimeoutMs": 0},
	}).mustSucceed(t)
	if got := f.runner.ApprovalTimeout(); got.Default != 0 {
		t.Fatalf("cleared default window = %s, want 0", got.Default)
	}
}

func TestApprovalTimeoutEndpointRejectsNegative(t *testing.T) {
	f := newFixture(t)
	f.invoke(t, "approval/timeout/set", map[string]any{
		"request": map[string]any{"approvalTimeoutMs": 5000},
	}).mustSucceed(t)
	for _, request := range []map[string]any{
		{"approvalTimeoutMs": -1},
		{"sessionId": "session-a", "approvalTimeoutMs": -1},
	} {
		f.invoke(t, "approval/timeout/set", map[string]any{"request": request}).mustFail(t, CodeBadRequest)
	}
	if got := f.runner.ApprovalTimeout(); got.Default != 5*time.Second || len(got.Sessions) != 0 {
		t.Fatalf("rejected requests changed the runner: %+v", got)
	}
}

func TestApprovalTimeoutEndpointPersistsBeforeApplying(t *testing.T) {
	f := newFixture(t)
	var saved *agent.ApprovalTimeout
	f.service.cfg.SaveApprovalTimeout = func(policy agent.ApprovalTimeout) error {
		saved = &policy
		return nil
	}
	f.invoke(t, "approval/timeout/set", map[string]any{
		"request": map[string]any{"approvalTimeoutMs": 30000},
	}).mustSucceed(t)
	if saved == nil || saved.Default != 30*time.Second {
		t.Fatalf("saved = %+v", saved)
	}
	if got := f.runner.ApprovalTimeout(); got.Default != 30*time.Second {
		t.Fatalf("runner window = %s", got.Default)
	}
	// A persistence failure must not apply the window in memory.
	f.service.cfg.SaveApprovalTimeout = func(agent.ApprovalTimeout) error {
		return errors.New("disk full")
	}
	f.invoke(t, "approval/timeout/set", map[string]any{
		"request": map[string]any{"approvalTimeoutMs": 1000},
	}).mustFail(t, CodeInternal)
	if got := f.runner.ApprovalTimeout(); got.Default != 30*time.Second {
		t.Fatalf("failed save changed the runner: %+v", got)
	}
}

func TestApprovalTimeoutFileRoundTrip(t *testing.T) {
	dir := t.TempDir()
	missing, err := LoadApprovalTimeout(dir)
	if err != nil || !missing.Empty() {
		t.Fatalf("missing file = %+v, %v", missing, err)
	}
	want := agent.ApprovalTimeout{
		Default:  time.Minute,
		Sessions: map[string]time.Duration{"session-a": 15 * time.Second},
	}
	if err := SaveApprovalTimeout(dir, want); err != nil {
		t.Fatal(err)
	}
	body, err := os.ReadFile(filepath.Join(dir, approvalTimeoutFileName))
	if err != nil {
		t.Fatal(err)
	}
	var file approvalTimeoutFile
	if err := json.Unmarshal(body, &file); err != nil {
		t.Fatal(err)
	}
	if file.Version != approvalTimeoutVersion || file.DefaultMs != 60000 || file.Sessions["session-a"] != 15000 {
		t.Fatalf("stored file = %+v", file)
	}
	got, err := LoadApprovalTimeout(dir)
	if err != nil || got.Default != want.Default || got.Sessions["session-a"] != want.Sessions["session-a"] {
		t.Fatalf("load = %+v, %v", got, err)
	}
	// Corrupt or negative files are errors, not a silent reset.
	if err := os.WriteFile(filepath.Join(dir, approvalTimeoutFileName), []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadApprovalTimeout(dir); err == nil {
		t.Fatal("a corrupt file was accepted")
	}
	if err := os.WriteFile(filepath.Join(dir, approvalTimeoutFileName),
		[]byte(`{"version":1,"defaultMs":-1}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadApprovalTimeout(dir); err == nil {
		t.Fatal("a negative default window was accepted")
	}
}
