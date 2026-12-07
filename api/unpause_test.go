package api

import "testing"

// Continuing a paused turn has one name. `session/resume` used to answer it, and
// that word means "open a stored session" everywhere else -- including the
// orchestrator spec that a client follows. A phone's Continue button sent
// `unpause` and got `unimplemented` back, so the feature worked on DSH and not
// here. Both halves are asserted: the name answers, and the old one does not, so
// a bridge added later has to delete this test deliberately.
func TestPausedTurnContinuesOverUnpauseOnly(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)

	// An idle session has nothing to continue, which must be data rather than an
	// error: the answer DSH gives an agent that is not paused.
	f.invoke(t, "session/pause", map[string]any{"request": map[string]any{"sessionId": opened.ID()}}).mustSucceed(t)
	f.invoke(t, "session/unpause", map[string]any{"request": map[string]any{"sessionId": opened.ID()}}).mustSucceed(t)

	failure := f.invoke(t, "session/resume", map[string]any{"request": map[string]any{"sessionId": opened.ID()}}).mustFail(t, CodeUnimplemented)
	if failure.Message == "" {
		t.Fatal("the refusal must name the endpoint a client should have called")
	}
}
