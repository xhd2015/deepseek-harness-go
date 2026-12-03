package api

import "testing"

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
