package agent

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

func compactionEventsOf(events []session.Event) []string {
	out := []string{}
	for _, event := range events {
		if strings.HasPrefix(event.Type, "compaction/") {
			out = append(out, event.Type)
		}
	}
	return out
}

func firstEventIndex(events []session.Event, typ string) int {
	for i, event := range events {
		if event.Type == typ {
			return i
		}
	}
	return -1
}

func waitForUserMessage(t *testing.T, runner *Runner, opened *session.Session, text string) {
	t.Helper()
	waitFor(t, func() bool { return userMessageContains(opened.Events(), text) })
	waitIdle(t, runner, opened)
}

func userMessageContains(events []session.Event, text string) bool {
	for _, event := range events {
		if event.Type != session.EventUserMessage || !strings.Contains(string(event.Data), text) {
			continue
		}
		return true
	}
	return false
}

// TestPromptDuringManualCompactionWaitsForBracket is the DSH contract: while a
// manual compaction's summary runs, a prompt is accepted into the durable inbox
// and no turn opens until the compaction bracket closes. The compaction start
// marker is written before summarization, and steering a queued item is refused
// because no turn is running.
func TestPromptDuringManualCompactionWaitsForBracket(t *testing.T) {
	runner, opened := compactionFixture(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		writeSSE(w, summaryAnswer("ok"))
	}))
	entered := make(chan struct{})
	release := make(chan struct{})
	runner.SetSummarizer(func(ctx context.Context, _ *session.Session, _ session.SeqRange) (string, error) {
		close(entered)
		select {
		case <-release:
			return "compact summary", nil
		case <-ctx.Done():
			return "", ctx.Err()
		}
	})
	done := make(chan error, 1)
	go func() {
		_, err := runner.Compact(opened.ID(), CompactOptions{})
		done <- err
	}()
	<-entered
	if !runner.InMaintenance(opened.ID()) {
		t.Fatal("manual compaction did not hold the maintenance phase")
	}
	if runner.Running(opened.ID()) {
		t.Fatal("manual compaction reported a running turn")
	}
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened,
		Content: []ContentPart{{Type: "text", Text: "after compaction"}},
		RPCID:   "rpc-after-compaction",
	}) {
		t.Fatal("a prompt during manual compaction was rejected")
	}
	if runner.Running(opened.ID()) {
		t.Fatal("a turn opened while manual compaction held the agent")
	}
	if turns, steps := runner.queued(opened); turns != 1 || steps != 0 {
		t.Fatalf("queue during compaction: %d next-turn / %d next-step, want 1/0", turns, steps)
	}
	nextTurn, _ := runner.QueuedPrompts(opened)
	if len(nextTurn) != 1 {
		t.Fatalf("next-turn prompts = %+v", nextTurn)
	}
	if err := runner.UpdateQueue(opened, nextTurn[0].ID, "steer", nil); !errors.Is(err, ErrSteerUnavailable) {
		t.Fatalf("steer during compaction = %v, want ErrSteerUnavailable", err)
	}
	events := opened.Events()
	if firstEventIndex(events, session.EventTurnStart) >= 0 {
		t.Fatal("a turn/start row was written while compaction was still summarizing")
	}
	if firstEventIndex(events, session.EventCompactionStart) < 0 {
		t.Fatal("no compaction/start was written before summarization")
	}
	if firstEventIndex(events, session.EventCompactionSummary) >= 0 {
		t.Fatal("compaction/summary was written before the summary was released")
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatalf("Compact: %v", err)
	}
	waitForUserMessage(t, runner, opened, "after compaction")
	events = opened.Events()
	if index := firstEventIndex(events, session.EventCompactionStart); index < 0 {
		t.Fatal("no compaction/start")
	}
	if got := compactionEventsOf(events); len(got) < 3 || got[0] != session.EventCompactionStart ||
		got[1] != session.EventCompactionSummary || got[2] != session.EventCompactionEnd {
		t.Fatalf("compaction events = %v", got)
	}
	startIdx := firstEventIndex(events, session.EventCompactionStart)
	summaryIdx := firstEventIndex(events, session.EventCompactionSummary)
	endIdx := firstEventIndex(events, session.EventCompactionEnd)
	turnIdx := firstEventIndex(events, session.EventTurnStart)
	if !(startIdx < summaryIdx && summaryIdx < endIdx && endIdx < turnIdx) {
		t.Fatalf("event order start=%d summary=%d end=%d turn=%d", startIdx, summaryIdx, endIdx, turnIdx)
	}
	if !userMessageContains(events, "after compaction") {
		t.Fatal("the waiting prompt never became a user message")
	}
}

// TestPromptDuringFailedManualCompactionStillRuns: the queue waits for the
// compaction to finish either way. A failed summary closes its bracket with an
// error and still releases the prompt that was accepted during the job.
func TestPromptDuringFailedManualCompactionStillRuns(t *testing.T) {
	runner, opened := compactionFixture(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		writeSSE(w, summaryAnswer("ok"))
	}))
	entered := make(chan struct{})
	release := make(chan struct{})
	var calls atomic.Int32
	runner.SetSummarizer(func(_ context.Context, _ *session.Session, _ session.SeqRange) (string, error) {
		if calls.Add(1) == 1 {
			close(entered)
			<-release
			return "", errors.New("summarizer unavailable")
		}
		return "compact summary", nil
	})
	done := make(chan error, 1)
	go func() {
		_, err := runner.Compact(opened.ID(), CompactOptions{})
		done <- err
	}()
	<-entered
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened,
		Content: []ContentPart{{Type: "text", Text: "runs after failure"}},
		RPCID:   "rpc-after-failure",
	}) {
		t.Fatal("a prompt during failing compaction was rejected")
	}
	if turns, steps := runner.queued(opened); turns != 1 || steps != 0 {
		t.Fatalf("queue before release = %d/%d", turns, steps)
	}
	close(release)
	if err := <-done; err == nil || !errors.Is(err, ErrCompactionSummary) {
		t.Fatalf("Compact = %v, want ErrCompactionSummary", err)
	}
	waitForUserMessage(t, runner, opened, "runs after failure")
	events := opened.Events()
	endIdx := firstEventIndex(events, session.EventCompactionEnd)
	turnIdx := firstEventIndex(events, session.EventTurnStart)
	if endIdx < 0 || turnIdx < 0 || endIdx > turnIdx {
		t.Fatalf("compaction/end=%d turn/start=%d, want end first", endIdx, turnIdx)
	}
	if firstEventIndex(events[:turnIdx], session.EventCompactionSummary) >= 0 {
		t.Fatal("the failed manual compaction wrote a summary")
	}
	if !userMessageContains(events, "runs after failure") {
		t.Fatal("the waiting prompt was not processed after the failed compaction")
	}
}

// TestSteerDuringManualCompactionWaitsAsQueue: there is no running turn for a
// steer to join while compaction runs, so the message waits in the queue and is
// delivered after the bracket closes instead of steering into the compaction.
func TestSteerDuringManualCompactionWaitsAsQueue(t *testing.T) {
	runner, opened := compactionFixture(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		writeSSE(w, summaryAnswer("ok"))
	}))
	entered := make(chan struct{})
	release := make(chan struct{})
	runner.SetSummarizer(func(_ context.Context, _ *session.Session, _ session.SeqRange) (string, error) {
		close(entered)
		<-release
		return "compact summary", nil
	})
	done := make(chan error, 1)
	go func() {
		_, err := runner.Compact(opened.ID(), CompactOptions{})
		done <- err
	}()
	<-entered
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened,
		Content: []ContentPart{{Type: "text", Text: "steered during compaction"}},
		Mode:    QueueNextStep,
		RPCID:   "rpc-steer-compaction",
	}) {
		t.Fatal("a steer during compaction was rejected")
	}
	if turns, steps := runner.queued(opened); turns != 1 || steps != 0 {
		t.Fatalf("queue = %d next-turn / %d next-step, want 1/0: steering waits as a turn", turns, steps)
	}
	if runner.Running(opened.ID()) {
		t.Fatal("a steer during compaction opened a turn")
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatalf("Compact: %v", err)
	}
	waitForUserMessage(t, runner, opened, "steered during compaction")
	if !userMessageContains(opened.Events(), "steered during compaction") {
		t.Fatal("the steered message was not delivered after compaction")
	}
}

// TestCancelDuringManualCompactionDrainsQueuedPrompt: cancelling maintenance
// stops the compaction, closes its bracket with an error, and releases the
// queued prompt, matching DSH's cancel that keeps the inbox.
func TestCancelDuringManualCompactionDrainsQueuedPrompt(t *testing.T) {
	runner, opened := compactionFixture(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		writeSSE(w, summaryAnswer("ok"))
	}))
	entered := make(chan struct{})
	var calls atomic.Int32
	runner.SetSummarizer(func(ctx context.Context, _ *session.Session, _ session.SeqRange) (string, error) {
		if calls.Add(1) == 1 {
			close(entered)
			<-ctx.Done()
			return "", ctx.Err()
		}
		return "compact summary", nil
	})
	done := make(chan error, 1)
	go func() {
		_, err := runner.Compact(opened.ID(), CompactOptions{})
		done <- err
	}()
	<-entered
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened,
		Content: []ContentPart{{Type: "text", Text: "after cancel"}},
		RPCID:   "rpc-after-cancel",
	}) {
		t.Fatal("a prompt during compaction was rejected")
	}
	if !runner.Cancel(opened.ID()) {
		t.Fatal("Cancel did not stop the maintenance job")
	}
	err := <-done
	if err == nil || !errors.Is(err, ErrCompactionCancelled) {
		t.Fatalf("Compact = %v, want ErrCompactionCancelled", err)
	}
	waitForUserMessage(t, runner, opened, "after cancel")
	events := opened.Events()
	endIdx := firstEventIndex(events, session.EventCompactionEnd)
	turnIdx := firstEventIndex(events, session.EventTurnStart)
	if endIdx < 0 || turnIdx < 0 || endIdx > turnIdx {
		t.Fatalf("compaction/end=%d turn/start=%d, want end first", endIdx, turnIdx)
	}
	if !userMessageContains(events, "after cancel") {
		t.Fatal("the queued prompt was lost after cancellation")
	}
}

// TestSecondCompactRefusedDuringMaintenance: one compaction at a time, and a
// second request is busy instead of opening a second bracket.
func TestSecondCompactRefusedDuringMaintenance(t *testing.T) {
	runner, opened := compactionFixture(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		writeSSE(w, summaryAnswer("ok"))
	}))
	entered := make(chan struct{})
	release := make(chan struct{})
	runner.SetSummarizer(func(_ context.Context, _ *session.Session, _ session.SeqRange) (string, error) {
		close(entered)
		<-release
		return "compact summary", nil
	})
	done := make(chan error, 1)
	go func() {
		_, err := runner.Compact(opened.ID(), CompactOptions{})
		done <- err
	}()
	<-entered
	if _, err := runner.Compact(opened.ID(), CompactOptions{}); err == nil || !errors.Is(err, ErrCompactionBusy) {
		t.Fatalf("second Compact = %v, want ErrCompactionBusy", err)
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatalf("first Compact: %v", err)
	}
	waitIdle(t, runner, opened)
	starts := 0
	for _, event := range opened.Events() {
		if event.Type == session.EventCompactionStart {
			starts++
		}
	}
	if starts != 1 {
		t.Fatalf("compaction/start count = %d, want 1", starts)
	}
}
