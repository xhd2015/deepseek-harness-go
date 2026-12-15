package host

import (
	"bufio"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// fakeTurns stands in for a runner: it answers which sessions are running, and
// each behaviour decides whether a pause request is honoured now (a checkpoint),
// never (a tool that will outlive the deadline), or refused outright.
type fakeTurns struct {
	mu      sync.Mutex
	running map[string]bool
	honour  bool
	paused  []string
	stopped []string
	// questions are the waits this fake hands over; unconfirmed is what the barrier
	// sees for accepted answers that have no result yet.
	questions   []agent.QuestionHandoff
	unconfirmed int
}

func (f *fakeTurns) BeginQuestionHandoff() (accepted, waiting []agent.QuestionHandoff) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return nil, f.questions
}

func (f *fakeTurns) EndQuestionHandoff() {}

func (f *fakeTurns) UnconfirmedAnswers() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.unconfirmed
}

func newFakeTurns(honour bool, ids ...string) *fakeTurns {
	running := map[string]bool{}
	for _, id := range ids {
		running[id] = true
	}
	return &fakeTurns{running: running, honour: honour}
}

func (f *fakeTurns) RunningSessions() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	ids := make([]string, 0, len(f.running))
	for id := range f.running {
		ids = append(ids, id)
	}
	return ids
}

func (f *fakeTurns) RequestPauseAtCheckpoint(id string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.running[id] {
		return false
	}
	f.paused = append(f.paused, id)
	if f.honour {
		// The checkpoint arrived: the turn is no longer running.
		delete(f.running, id)
	}
	return true
}

func (f *fakeTurns) Busy(id string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.running[id]
}

func (f *fakeTurns) TerminateForShutdown(id string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.running[id] {
		return false
	}
	delete(f.running, id)
	f.stopped = append(f.stopped, id)
	return true
}

// readEvents reads a lifecycle file into its records.
func readEvents(t *testing.T, path string) []map[string]any {
	t.Helper()
	file, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	defer file.Close()
	var records []map[string]any
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		var record map[string]any
		if err := json.Unmarshal(scanner.Bytes(), &record); err != nil {
			t.Fatalf("decode %q: %v", scanner.Text(), err)
		}
		records = append(records, record)
	}
	return records
}

// waitUntil polls until condition holds or the test gives up.
func waitUntil(t *testing.T, what string, condition func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if condition() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

// TestDrainPausesAtCheckpoints is the graceful path: every running session
// suspends where nothing is in flight, and the handoff records it as paused.
func TestDrainPausesAtCheckpoints(t *testing.T) {
	dir := t.TempDir()
	turns := newFakeTurns(true, "session-a", "session-b")
	stopped := false
	drain := &drainController{
		dataDir: dir, runner: turns, timeout: time.Second,
		logf: func(string, ...any) {},
		stop: func() { stopped = true },
	}
	drain.begin("api")
	waitUntil(t, "the drain to finish", func() bool { return stopped })

	record, err := readShutdownRecord(filepath.Join(dir, shutdownRecordFile))
	if err != nil || record == nil {
		t.Fatalf("record = %v, %v", record, err)
	}
	if len(record.Sessions) != 2 {
		t.Fatalf("recorded %d sessions, want 2: %+v", len(record.Sessions), record.Sessions)
	}
	for _, item := range record.Sessions {
		if item.State != "paused" {
			t.Fatalf("%s state = %q, want paused", item.ID, item.State)
		}
	}
	if len(turns.stopped) != 0 {
		t.Fatalf("sessions were stopped although every one paused: %v", turns.stopped)
	}
	records := readEvents(t, filepath.Join(dir, shutdownEventsFile))
	if last := records[len(records)-1]; last["kind"] != "finished" {
		t.Fatalf("last event = %v, want finished", last)
	}
	var sawPaused int
	for _, item := range records {
		if item["kind"] == "paused" {
			sawPaused++
		}
	}
	if sawPaused != 2 {
		t.Fatalf("paused events = %d, want 2: %v", sawPaused, records)
	}
}

// TestDrainStopsWhatCouldNotSuspend: past the deadline the remaining turns are
// stopped, and the handoff says so with a reason.
func TestDrainStopsWhatCouldNotSuspend(t *testing.T) {
	dir := t.TempDir()
	turns := newFakeTurns(false, "session-slow")
	stopped := false
	drain := &drainController{
		dataDir: dir, runner: turns, timeout: 60 * time.Millisecond,
		logf: func(string, ...any) {},
		stop: func() { stopped = true },
	}
	drain.begin("signal")
	waitUntil(t, "the drain to give up", func() bool { return stopped })

	record, _ := readShutdownRecord(filepath.Join(dir, shutdownRecordFile))
	if record == nil || len(record.Sessions) != 1 || record.Sessions[0].State != "aborted" {
		t.Fatalf("record = %+v, want one aborted session", record)
	}
	if len(turns.stopped) != 1 || turns.stopped[0] != "session-slow" {
		t.Fatalf("stopped = %v, want session-slow", turns.stopped)
	}
	records := readEvents(t, filepath.Join(dir, shutdownEventsFile))
	var aborted bool
	for _, item := range records {
		if item["kind"] == "aborted" && item["id"] == "session-slow" {
			aborted = true
		}
	}
	if !aborted {
		t.Fatalf("no aborted event: %v", records)
	}
}

// fakeRestore records what a boot asked of the runner.
type fakeRestore struct {
	mu       sync.Mutex
	resumed  []string
	prompted []string
	// questions records the sessions whose waits were restored instead of resumed.
	questions map[string][]string
}

func (f *fakeRestore) RestoreWaitingQuestions(opened *session.Session, callIDs []string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if opened == nil {
		return nil
	}
	if f.questions == nil {
		f.questions = map[string][]string{}
	}
	f.questions[opened.ID()] = append([]string{}, callIDs...)
	return nil
}

func (f *fakeRestore) RestoreSession(id string, opened *session.Session) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	if opened == nil {
		return false
	}
	f.resumed = append(f.resumed, id)
	return true
}

func (f *fakeRestore) Start(_ context.Context, req agent.PromptRequest) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	if req.Session == nil {
		return false
	}
	f.prompted = append(f.prompted, req.Session.ID()+":"+firstText(req.Content))
	return true
}

func firstText(parts []agent.ContentPart) string {
	if len(parts) == 0 {
		return ""
	}
	return parts[0].Text
}

// TestRestoreContinuesPausedAndPromptsAborted is the boot half: a paused session
// continues silently, an aborted one is prompted, and every entry is marked so the
// boot after that does nothing.
func TestRestoreContinuesPausedAndPromptsAborted(t *testing.T) {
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
	aborted, err := store.Create(t.TempDir(), "standard")
	if err != nil {
		t.Fatal(err)
	}
	record := &ShutdownRecord{
		StartedAt: time.Now().Add(-time.Minute), DeadlineAt: time.Now(),
		PID: 1, Reason: "api",
		Sessions: []ShutdownSession{
			{ID: paused.ID(), State: "paused", At: time.Now()},
			{ID: aborted.ID(), State: "aborted", At: time.Now(), Cause: "timeout"},
		},
	}
	path := filepath.Join(dir, shutdownRecordFile)
	if err := writeShutdownRecord(path, record); err != nil {
		t.Fatal(err)
	}

	// The boot half: no listener is reported, so the reporter is finished by the
	// restore alone for the purpose of the marks this test reads.
	boot := newBootReporter(dir, func(string, ...any) {}, map[string]any{})
	runner := &fakeRestore{}
	boot.restoreFromHandoff(dir, store, runner, nil)

	if len(runner.resumed) != 1 || runner.resumed[0] != paused.ID() {
		t.Fatalf("resumed = %v, want the paused session", runner.resumed)
	}
	if len(runner.prompted) != 1 || runner.prompted[0] != aborted.ID()+":"+restoredMessage {
		t.Fatalf("prompted = %v, want the aborted session with %q", runner.prompted, restoredMessage)
	}
	restored, err := readShutdownRecord(path)
	if err != nil || restored == nil {
		t.Fatalf("record = %v, %v", restored, err)
	}
	if restored.RestoredAt == nil {
		t.Fatalf("the handoff was not marked restored: %+v", restored)
	}
	if len(restored.Restored) != 2 {
		t.Fatalf("marks = %+v, want two", restored.Restored)
	}

	// The boot after that must not repeat any of it.
	second := &fakeRestore{}
	boot.restoreFromHandoff(dir, store, second, nil)
	if len(second.resumed) != 0 || len(second.prompted) != 0 {
		t.Fatalf("a restored handoff was restored again: %v %v", second.resumed, second.prompted)
	}
}

// TestRestoreSkipsEntriesAlreadyMarked keeps a crash halfway through a restore
// from repeating the sessions it already continued.
func TestRestoreSkipsEntriesAlreadyMarked(t *testing.T) {
	dir := t.TempDir()
	store, err := session.NewStore(filepath.Join(dir, "sessions"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	first, _ := store.Create(t.TempDir(), "standard")
	second, _ := store.Create(t.TempDir(), "standard")
	path := filepath.Join(dir, shutdownRecordFile)
	record := &ShutdownRecord{
		StartedAt: time.Now(), DeadlineAt: time.Now(), PID: 1, Reason: "api",
		Sessions: []ShutdownSession{
			{ID: first.ID(), State: "paused", At: time.Now()},
			{ID: second.ID(), State: "paused", At: time.Now()},
		},
		Restored: []RestoreMark{{ID: first.ID(), Action: "continue", State: "ok", At: time.Now()}},
	}
	if err := writeShutdownRecord(path, record); err != nil {
		t.Fatal(err)
	}
	boot := newBootReporter(dir, func(string, ...any) {}, map[string]any{})
	runner := &fakeRestore{}
	boot.restoreFromHandoff(dir, store, runner, nil)
	if len(runner.resumed) != 1 || runner.resumed[0] != second.ID() {
		t.Fatalf("resumed = %v, want only the unmarked session", runner.resumed)
	}
	after, _ := readShutdownRecord(path)
	if after == nil || after.RestoredAt == nil || len(after.Restored) != 2 {
		t.Fatalf("record = %+v, want both marks and restoredAt", after)
	}
}

// TestStartupEventsEndWithFinished pins the contract a reader depends on: the
// file ends with a finished record, and the boot steps are in it.
func TestStartupEventsEndWithFinished(t *testing.T) {
	dir := t.TempDir()
	boot := newBootReporter(dir, func(string, ...any) {}, map[string]any{"pid": 1})
	boot.event("store", map[string]any{"sessions": filepath.Join(dir, "sessions")})
	boot.listeningOn("127.0.0.1:8300")
	boot.restoredNow(0, 0)

	records := readEvents(t, filepath.Join(dir, startupEventsFile))
	if len(records) < 3 {
		t.Fatalf("records = %v", records)
	}
	kinds := make([]string, 0, len(records))
	for _, item := range records {
		kinds = append(kinds, item["kind"].(string))
	}
	if kinds[0] != "boot" || kinds[len(kinds)-1] != "finished" {
		t.Fatalf("kinds = %v, want boot first and finished last", kinds)
	}
	if !strings.Contains(strings.Join(kinds, ","), "listening") {
		t.Fatalf("the boot report has no listening record: %v", kinds)
	}

	// A second process truncates the file rather than appending to it.
	second := newBootReporter(dir, func(string, ...any) {}, map[string]any{"pid": 2})
	second.listeningOn("127.0.0.1:8300")
	second.restoredNow(0, 0)
	records = readEvents(t, filepath.Join(dir, startupEventsFile))
	if len(records) != 3 {
		t.Fatalf("a second boot appended instead of truncating: %v", records)
	}
}
