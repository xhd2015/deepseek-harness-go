package api

import (
	"encoding/json"
	"strings"
	"testing"
)

// TestCommandsExecuteAcceptsAgentID: DSH's controller names the receiving agent
// `agentId` on this call, and eluc sends that shape. Reading only `sessionId`
// answered "sessionId is required" for every slash command from that caller.
func TestCommandsExecuteAcceptsAgentID(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	// A known command on a real session: the answer is the command's result, not
	// a bad-request, which is what proves the agent id resolved the session.
	f.invoke(t, "commands/execute", map[string]any{
		"agentId": opened.ID(),
		"line":    "/permission",
	}).mustSucceed(t)

	f.invoke(t, "commands/execute", map[string]any{
		"agentId": "session-nope",
		"line":    "/permission",
	}).mustFail(t, CodeNotFound)
}

// TestCommandsExecuteAgentIDReachesTheCommand: resolving the session is not
// enough — an arm that addresses it through the request field must see the
// resolved id too, or a compact call is handed an empty session and fails deep
// in the store.
func TestCommandsExecuteAgentIDReachesTheCommand(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	raw := f.invoke(t, "commands/execute", map[string]any{
		"agentId": opened.ID(),
		"line":    "/compact",
	}).mustSucceed(t)
	var stored struct {
		Result struct {
			Kind string `json:"kind"`
			Text string `json:"text"`
		} `json:"result"`
	}
	if err := json.Unmarshal(raw, &stored); err != nil {
		t.Fatalf("decode command result: %v", err)
	}
	// The fixture route declares no context window, so compact may legitimately
	// refuse; what must not happen is the empty-session failure the alias bug
	// produced, which means the resolved id never reached the command arm.
	if stored.Result.Kind == "error" {
		if strings.Contains(stored.Result.Text, "cannot encode an empty path segment") {
			t.Fatalf("compact ran against an empty session id: %s", stored.Result.Text)
		}
		if !strings.Contains(stored.Result.Text, "context window") {
			t.Fatalf("compact failed for an unexpected reason: %s", stored.Result.Text)
		}
	}
}
