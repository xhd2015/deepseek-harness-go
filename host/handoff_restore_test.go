package host

import (
	"path/filepath"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// A session handed over with an open question must be restored into its wait, never
// continued and never prompted.
//
// Continuing it would run the model against a history whose question has no answer,
// and prompting it would discard the question entirely -- the person's reply would
// then arrive for something the model had already moved past. This is the one branch
// the whole handoff exists to make possible, so it is pinned here rather than left to
// the live path.

// A handed-off question restores the wait and leaves the model alone.
func TestRestorePutsAHandedOffQuestionBackIntoItsWait(t *testing.T) {
	dir := t.TempDir()
	store, err := session.NewStore(filepath.Join(dir, "sessions"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	waiting, err := store.Create(t.TempDir(), "standard")
	if err != nil {
		t.Fatal(err)
	}
	record := &ShutdownRecord{
		StartedAt: time.Now().Add(-time.Minute), DeadlineAt: time.Now(),
		PID: 1, Reason: "api",
		Sessions:  []ShutdownSession{{ID: waiting.ID(), State: "handoff", At: time.Now()}},
		Questions: []ShutdownQuestion{{Session: waiting.ID(), CallID: "call-ask"}},
	}
	path := filepath.Join(dir, shutdownRecordFile)
	if err := writeShutdownRecord(path, record); err != nil {
		t.Fatal(err)
	}

	boot := newBootReporter(dir, func(string, ...any) {}, map[string]any{})
	runner := &fakeRestore{}
	boot.restoreFromHandoff(dir, store, runner, nil)

	if got := runner.questions[waiting.ID()]; len(got) != 1 || got[0] != "call-ask" {
		t.Fatalf("restored questions = %v, want [call-ask]", got)
	}
	if len(runner.resumed) != 0 {
		t.Fatalf("the question's session was continued: %v", runner.resumed)
	}
	if len(runner.prompted) != 0 {
		t.Fatalf("the question's session was prompted: %v", runner.prompted)
	}

	restored, err := readShutdownRecord(path)
	if err != nil || restored == nil {
		t.Fatalf("record = %v, %v", restored, err)
	}
	if len(restored.Restored) != 1 || restored.Restored[0].Action != "questions" {
		t.Fatalf("marks = %+v, want one questions mark", restored.Restored)
	}
	if restored.Restored[0].State != "ok" {
		t.Fatalf("mark state = %q, want ok", restored.Restored[0].State)
	}
}

// A session with no question keeps the ordinary restore: the feature must not change
// how every other session is picked up.
func TestRestoreKeepsTheOrdinaryPathForSessionsWithoutQuestions(t *testing.T) {
	dir := t.TempDir()
	store, err := session.NewStore(filepath.Join(dir, "sessions"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	paused, err := store.Create(t.TempDir(), "standard")
	if err != nil {
		t.Fatal(err)
	}
	questioned, err := store.Create(t.TempDir(), "standard")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := paused.Append(session.EventTurnEnd, pausedTurnEnd); err != nil {
		t.Fatal(err)
	}
	record := &ShutdownRecord{
		StartedAt: time.Now().Add(-time.Minute), DeadlineAt: time.Now(),
		PID: 1, Reason: "api",
		Sessions: []ShutdownSession{
			{ID: paused.ID(), State: "paused", At: time.Now()},
			{ID: questioned.ID(), State: "handoff", At: time.Now()},
		},
		Questions: []ShutdownQuestion{{Session: questioned.ID(), CallID: "call-ask"}},
	}
	path := filepath.Join(dir, shutdownRecordFile)
	if err := writeShutdownRecord(path, record); err != nil {
		t.Fatal(err)
	}

	boot := newBootReporter(dir, func(string, ...any) {}, map[string]any{})
	runner := &fakeRestore{}
	boot.restoreFromHandoff(dir, store, runner, nil)

	if len(runner.resumed) != 1 || runner.resumed[0] != paused.ID() {
		t.Fatalf("resumed = %v, want only the paused session", runner.resumed)
	}
	if got := runner.questions[questioned.ID()]; len(got) != 1 {
		t.Fatalf("the questioned session restored %v, want one question", got)
	}
}

// A restored question whose session cannot be opened reports a failure instead of
// silently dropping it.
func TestRestoreReportsAQuestionItCannotOpen(t *testing.T) {
	dir := t.TempDir()
	store, err := session.NewStore(filepath.Join(dir, "sessions"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	record := &ShutdownRecord{
		StartedAt: time.Now().Add(-time.Minute), DeadlineAt: time.Now(),
		PID: 1, Reason: "api",
		Sessions:  []ShutdownSession{{ID: "session-missing", State: "handoff", At: time.Now()}},
		Questions: []ShutdownQuestion{{Session: "session-missing", CallID: "call-ask"}},
	}
	path := filepath.Join(dir, shutdownRecordFile)
	if err := writeShutdownRecord(path, record); err != nil {
		t.Fatal(err)
	}

	boot := newBootReporter(dir, func(string, ...any) {}, map[string]any{})
	runner := &fakeRestore{}
	boot.restoreFromHandoff(dir, store, runner, nil)

	restored, err := readShutdownRecord(path)
	if err != nil || restored == nil {
		t.Fatalf("record = %v, %v", restored, err)
	}
	if len(restored.Restored) != 1 {
		t.Fatalf("marks = %+v, want one", restored.Restored)
	}
	if restored.Restored[0].State == "ok" {
		t.Fatalf("an unopenable question was reported as restored: %+v", restored.Restored[0])
	}
	if restored.Restored[0].Error == "" {
		t.Fatalf("the failure names no cause: %+v", restored.Restored[0])
	}
}

// A session recorded as handed off but carrying no question is an error, not a
// silent continue: continuing would ask the model to proceed on a step whose tool
// call never got a result.
func TestRestoreRefusesAHandoffWithNoQuestion(t *testing.T) {
	dir := t.TempDir()
	store, err := session.NewStore(filepath.Join(dir, "sessions"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	waiting, err := store.Create(t.TempDir(), "standard")
	if err != nil {
		t.Fatal(err)
	}
	record := &ShutdownRecord{
		StartedAt: time.Now().Add(-time.Minute), DeadlineAt: time.Now(),
		PID: 1, Reason: "api",
		Sessions: []ShutdownSession{{ID: waiting.ID(), State: "handoff", At: time.Now()}},
		// No Questions: the state claims a handoff that has nothing to restore.
	}
	path := filepath.Join(dir, shutdownRecordFile)
	if err := writeShutdownRecord(path, record); err != nil {
		t.Fatal(err)
	}

	boot := newBootReporter(dir, func(string, ...any) {}, map[string]any{})
	runner := &fakeRestore{}
	boot.restoreFromHandoff(dir, store, runner, nil)

	if len(runner.resumed) != 0 || len(runner.prompted) != 0 {
		t.Fatalf("a handoff with no question was continued: %v / %v", runner.resumed, runner.prompted)
	}
	restored, err := readShutdownRecord(path)
	if err != nil || restored == nil {
		t.Fatalf("record = %v, %v", restored, err)
	}
	if len(restored.Restored) != 1 || restored.Restored[0].State != "error" {
		t.Fatalf("marks = %+v, want one error mark", restored.Restored)
	}
	if restored.Restored[0].Error == "" {
		t.Fatalf("the error names no cause: %+v", restored.Restored[0])
	}
}
