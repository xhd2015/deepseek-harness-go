package host

import (
	"path/filepath"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
)

// A question that was open when the process stopped is what the next process has to
// ask again. The drain writes it down, and it does so only after the accepted
// answers have their results: a record written earlier would drop one.

// The waiting question reaches the handoff record with its call id.
func TestDrainRecordsTheWaitingQuestion(t *testing.T) {
	dir := t.TempDir()
	turns := newFakeTurns(true, "session-q")
	turns.questions = []agent.QuestionHandoff{{Session: "session-q", CallID: "call-ask"}}
	stopped := false
	drain := &drainController{
		dataDir: dir, runner: turns, timeout: 2 * time.Second,
		logf: func(string, ...any) {},
		stop: func() { stopped = true },
	}
	drain.begin("api")
	waitUntil(t, "the drain to finish", func() bool { return stopped })

	record, err := readShutdownRecord(filepath.Join(dir, shutdownRecordFile))
	if err != nil || record == nil {
		t.Fatalf("record = %v, %v", record, err)
	}
	if len(record.Questions) != 1 {
		t.Fatalf("recorded %d questions, want 1: %+v", len(record.Questions), record.Questions)
	}
	if record.Questions[0].Session != "session-q" || record.Questions[0].CallID != "call-ask" {
		t.Fatalf("question = %+v", record.Questions[0])
	}
	// The session is recorded as handed over rather than paused: its turn stopped at
	// a point that is not a checkpoint, and the next process resumes it there.
	for _, item := range record.Sessions {
		if item.ID == "session-q" && item.State != "handoff" {
			t.Fatalf("session-q state = %q, want handoff", item.State)
		}
	}
}

// An accepted answer with no result on disk refuses the shutdown: writing the record
// would hand over a question whose answer was already given.
func TestDrainRefusesWhenAnAcceptedAnswerIsNotRecorded(t *testing.T) {
	dir := t.TempDir()
	store := shutdownTestStore(t, dir)
	opened := shutdownTestSession(t, store)
	turns := newFakeTurns(true, opened.ID())
	turns.unconfirmed = 1
	stopped := false
	drain := &drainController{
		dataDir: dir, store: store, runner: turns, timeout: 300 * time.Millisecond,
		logf: func(string, ...any) {},
		stop: func() { stopped = true },
	}
	drain.begin("api")
	waitUntil(t, "the drain to give up", func() bool { return !drain.isDraining() })

	if stopped {
		t.Fatal("the server stopped although the handoff could not be trusted")
	}
	record, err := readShutdownRecord(filepath.Join(dir, shutdownRecordFile))
	if err != nil {
		t.Fatalf("read record: %v", err)
	}
	if record != nil && len(record.Questions) > 0 {
		t.Fatalf("a refused shutdown wrote questions: %+v", record.Questions)
	}
	records := readEvents(t, filepath.Join(dir, shutdownEventsFile))
	var refusal map[string]any
	for _, item := range records {
		if item["kind"] == "refused" {
			refusal = item
		}
	}
	if refusal == nil {
		t.Fatalf("no refusal was recorded: %v", records)
	}
	if refusal["reason"] == "" {
		t.Fatalf("the refusal names no reason: %v", refusal)
	}
}

// A shutdown that waits for an unconfirmed answer to settle proceeds once it does.
func TestDrainProceedsOnceTheAnswerIsRecorded(t *testing.T) {
	dir := t.TempDir()
	store := shutdownTestStore(t, dir)
	opened := shutdownTestSession(t, store)
	turns := newFakeTurns(true, opened.ID())
	turns.unconfirmed = 1
	go func() {
		time.Sleep(100 * time.Millisecond)
		turns.mu.Lock()
		turns.unconfirmed = 0
		turns.mu.Unlock()
	}()
	stopped := false
	drain := &drainController{
		dataDir: dir, store: store, runner: turns, timeout: 3 * time.Second,
		logf: func(string, ...any) {},
		stop: func() { stopped = true },
	}
	drain.begin("api")
	waitUntil(t, "the drain to finish", func() bool { return stopped })

	if _, err := readShutdownRecord(filepath.Join(dir, shutdownRecordFile)); err != nil {
		t.Fatalf("the drain wrote no record: %v", err)
	}
}

// A question never rides in the record as a session state of its own: the session
// list stays one entry per session, which is what the restore loop walks.
func TestDrainDoesNotDuplicateSessionsForQuestions(t *testing.T) {
	dir := t.TempDir()
	turns := newFakeTurns(true, "session-q")
	turns.questions = []agent.QuestionHandoff{{Session: "session-q", CallID: "call-ask"}}
	stopped := false
	drain := &drainController{
		dataDir: dir, runner: turns, timeout: 2 * time.Second,
		logf: func(string, ...any) {},
		stop: func() { stopped = true },
	}
	drain.begin("api")
	waitUntil(t, "the drain to finish", func() bool { return stopped })

	record, err := readShutdownRecord(filepath.Join(dir, shutdownRecordFile))
	if err != nil || record == nil {
		t.Fatalf("record = %v, %v", record, err)
	}
	if len(record.Sessions) != 1 {
		t.Fatalf("recorded %d sessions for one session, want 1: %+v", len(record.Sessions), record.Sessions)
	}
}
