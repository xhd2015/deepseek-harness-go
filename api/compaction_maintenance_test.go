package api

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestPromptDuringManualCompactionIsAccepted pins the API contract the page
// depends on: a prompt sent while a manual compaction is summarizing returns
// accepted, never session/busy, stays queued with no turn running, and is
// processed once the compaction bracket closes.
func TestPromptDuringManualCompactionIsAccepted(t *testing.T) {
	f := newFixture(t)
	f.runner.SetCompactionWindow(8000)
	entered := make(chan struct{})
	release := make(chan struct{})
	f.runner.SetSummarizer(func(ctx context.Context, _ *session.Session, _ session.SeqRange) (string, error) {
		close(entered)
		select {
		case <-release:
			return "stub summary", nil
		case <-ctx.Done():
			return "", ctx.Err()
		}
	})
	opened := f.createSession(t)
	fillPressured(t, opened)

	done := make(chan error, 1)
	go func() {
		_, err := f.service.compact(json.RawMessage(fmt.Sprintf(
			`{"request":{"sessionId":%q}}`, opened.ID())))
		done <- err
	}()
	<-entered
	if !f.runner.InMaintenance(opened.ID()) {
		t.Fatal("manual compaction did not hold the maintenance phase")
	}
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(),
			"requestId": "rpc-during-compaction",
			"mode":      "queue",
			"content":   []any{map[string]any{"type": "text", "text": "after compaction"}},
		},
	}).mustSucceed(t)
	if f.runner.Running(opened.ID()) {
		t.Fatal("a prompt during compaction opened a turn")
	}
	if turns, steps := f.runner.QueuedPrompts(opened); len(turns) != 1 || len(steps) != 0 {
		t.Fatalf("queue during compaction: %d next-turn / %d next-step, want 1/0", len(turns), len(steps))
	}
	if containsEventType(opened, session.EventTurnStart) {
		t.Fatal("a turn/start row exists before compaction finished")
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatalf("session/compact: %v", err)
	}
	waitForEventData(t, opened, session.EventUserMessage, "after compaction")
}

func containsEventType(opened *session.Session, typ string) bool {
	for _, event := range opened.Events() {
		if event.Type == typ {
			return true
		}
	}
	return false
}

func waitForEventData(t *testing.T, opened *session.Session, typ, text string) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		for _, event := range opened.Events() {
			if event.Type == typ && strings.Contains(string(event.Data), text) {
				return
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("no %s carrying %q within the wait", typ, text)
}
