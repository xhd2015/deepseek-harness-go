package agent

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

func turnEndReasons(t *testing.T, opened *session.Session) []map[string]any {
	t.Helper()
	var reasons []map[string]any
	for _, event := range opened.Events() {
		if event.Type != session.EventTurnEnd {
			continue
		}
		var stored struct {
			Reason map[string]any `json:"reason"`
		}
		if json.Unmarshal(event.Data, &stored) == nil {
			reasons = append(reasons, stored.Reason)
		}
	}
	return reasons
}

// TestPauseOnIdleReportsFalse: there is nothing to suspend, and claiming otherwise
// would imply a state change that did not happen.
func TestPauseOnIdleReportsFalse(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	if runner.Pause(opened.ID()) {
		t.Fatal("pausing an idle session reported success")
	}
}

// TestPauseClosesTheTurnAsAPausedHook: the turn ends as an aborted hook turn whose
// reason names the pause, which is how a reader distinguishes it from a user stop.
func TestPauseClosesTheTurnAsAPausedHook(t *testing.T) {
	runner, opened, model := newTitleFixture(t, "Name")
	// A model that blocks lets the turn be paused while it is in flight.
	release := make(chan struct{})
	model.block = release
	defer close(release)

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "long job"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitUntil(t, func() bool { return runner.Running(opened.ID()) })
	if !runner.Pause(opened.ID()) {
		t.Fatal("pausing a running turn reported false")
	}
	waitIdle(t, runner, opened)

	reasons := turnEndReasons(t, opened)
	if len(reasons) == 0 {
		t.Fatal("the turn did not end")
	}
	last := reasons[len(reasons)-1]
	if last["kind"] != "aborted" {
		t.Fatalf("turn end = %+v", last)
	}
	reason, _ := last["reason"].(map[string]any)
	if reason["kind"] != "hook" || reason["reason"] != pauseReason {
		t.Fatalf("aborted reason = %+v, want hook/paused", reason)
	}
}

// TestResumeOpensATurnWithoutNewInput: continuing must not invent a user message; the
// model sees the history exactly as it stood when the stream was cut.
func TestResumeOpensATurnWithoutNewInput(t *testing.T) {
	runner, opened, model := newTitleFixture(t, "Name")
	release := make(chan struct{})
	model.block = release

	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "long job"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported busy")
	}
	waitUntil(t, func() bool { return runner.Running(opened.ID()) })
	// The stream is cut after the turn committed its opening message: a pause in
	// the moment between turn/start and the message commit never delivered it, and
	// the queue is then right to hand it to the next turn.
	waitUntil(t, func() bool {
		for _, event := range opened.Events() {
			if event.Type == session.EventUserMessage {
				return true
			}
		}
		return false
	})
	runner.Pause(opened.ID())
	waitIdle(t, runner, opened)
	close(release)
	model.setBlock(nil)

	usersBefore := 0
	for _, event := range opened.Events() {
		if event.Type == session.EventUserMessage {
			usersBefore++
		}
	}
	if !runner.Resume(opened.ID(), opened) {
		t.Fatal("resume reported false for a paused session")
	}
	waitIdle(t, runner, opened)
	usersAfter := 0
	for _, event := range opened.Events() {
		if event.Type == session.EventUserMessage {
			usersAfter++
		}
	}
	if usersAfter != usersBefore {
		t.Fatalf("resume injected %d user messages", usersAfter-usersBefore)
	}
}

// TestMaintenanceHoldsPromptUntilRelease: a job that owns the agent accepts a
// prompt into the inbox, opens no turn beside it, and wakes the queued prompt
// after the job releases the agent.
func TestMaintenanceHoldsPromptUntilRelease(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	started := make(chan struct{})
	release := make(chan struct{})
	done := make(chan error, 1)
	go func() {
		done <- runner.RunMaintenance(opened, func(ctx context.Context) error {
			close(started)
			<-release
			return nil
		})
	}()
	<-started
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hi"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("a prompt during maintenance was rejected")
	}
	if runner.Running(opened.ID()) {
		t.Fatal("a turn started while maintenance held the agent")
	}
	if turns, _ := runner.QueuedPrompts(opened); len(turns) != 1 {
		t.Fatalf("queued prompts = %d, want the held prompt", len(turns))
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatalf("maintenance: %v", err)
	}
	waitIdle(t, runner, opened)
	if turns, steps := runner.queued(opened); turns != 0 || steps != 0 {
		t.Fatalf("after release: %d next-turn / %d next-step, want drained", turns, steps)
	}
}

func waitUntil(t *testing.T, ready func() bool) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if ready() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("condition not reached")
}
