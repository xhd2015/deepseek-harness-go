package host

// Boot reporting and the restore that follows a graceful shutdown.
//
// Restoring suspended sessions is ordinary startup work: if the previous process
// left a handoff, this one continues them, whether or not anybody is watching.
// The startup event file exists so the reader -- the restart script, the person
// on the phone, an auditor tomorrow -- can see what that work did, not so it can
// trigger anything.

import (
	"context"
	"path/filepath"
	"sort"
	"sync"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// bootReporter owns the startup event file and decides when the boot is over.
//
// "Over" means both halves finished: the listener is up and the restore has
// either completed or found nothing to do. The finished record is what ends the
// observation stream, so it must be written exactly once and only when both are
// true -- a stream that ended at the restore would hide a listener that never
// came up.
type bootReporter struct {
	dataDir string
	log     *lifecycleLog
	logf    func(format string, args ...any)

	mu              sync.Mutex
	listenTimerOnce sync.Once
	listening       bool
	restored        bool
	finished        bool
	restoredN       int
	failedN         int
	started         time.Time
}

// newBootReporter truncates this process's startup file and emits the first
// records about the process itself.
func newBootReporter(dataDir string, logf func(format string, args ...any), boot map[string]any) *bootReporter {
	reporter := &bootReporter{
		dataDir: dataDir,
		logf:    logf,
		started: time.Now(),
	}
	reporter.log = openLifecycleLog(filepath.Join(dataDir, startupEventsFile), logf)
	reporter.log.Emit("boot", boot)
	return reporter
}

// path is the file the startup stream follows.
func (b *bootReporter) path() string {
	if b == nil {
		return ""
	}
	return b.log.Path()
}

// event records one boot step.
func (b *bootReporter) event(kind string, fields map[string]any) {
	if b == nil {
		return
	}
	b.log.Emit(kind, fields)
}

// listening records that the server is answering. Called from the serve path.
func (b *bootReporter) listeningOn(addr string) {
	if b == nil {
		return
	}
	// The record goes to the file before the flag flips: a restore that finishes
	// in this instant would otherwise write the finished record ahead of the
	// listening one, and a reader would see the boot end before it began serving.
	b.event("listening", map[string]any{"addr": addr})
	b.mu.Lock()
	b.listening = true
	b.mu.Unlock()
	b.maybeFinish()
}

// restoredNow records that the restore half is done.
func (b *bootReporter) restoredNow(restored, failed int) {
	if b == nil {
		return
	}
	b.mu.Lock()
	b.restored = true
	b.restoredN, b.failedN = restored, failed
	b.mu.Unlock()
	b.maybeFinish()
}

// maybeFinish writes the finished record once both halves are done.
//
// A host that never reports a listener -- one that mounts the handler in a
// process of its own, like the eluc host -- would otherwise leave the stream
// open forever, so the listener half is assumed after a grace period: the boot is
// over, and a reader waiting for the end of it is told so.
func (b *bootReporter) maybeFinish() {
	b.mu.Lock()
	if b.finished || !b.restored {
		b.mu.Unlock()
		return
	}
	if !b.listening {
		b.mu.Unlock()
		b.listenTimerOnce.Do(func() {
			time.AfterFunc(10*time.Second, func() {
				b.mu.Lock()
				if b.listening {
					b.mu.Unlock()
					return
				}
				b.listening = true
				b.mu.Unlock()
				b.maybeFinish()
			})
		})
		return
	}
	b.finished = true
	restored, failed := b.restoredN, b.failedN
	b.mu.Unlock()
	b.event("finished", map[string]any{
		"restored": restored, "failed": failed,
		"ms": time.Since(b.started).Milliseconds(),
	})
}

// restoreFromHandoff continues whatever the previous process left paused or
// stopped. It is called once per process, from a goroutine, because a provider
// that is slow to answer must not delay the page.
func (b *bootReporter) restoreFromHandoff(dataDir string, store *session.Store, runner restoreTarget, draining func() bool) {
	path := filepath.Join(dataDir, shutdownRecordFile)
	record, err := readShutdownRecord(path)
	if err != nil {
		b.event("restore.failed", map[string]any{"error": err.Error()})
		b.restoredNow(0, 0)
		return
	}
	if record == nil {
		b.event("restore.none", map[string]any{})
		b.restoredNow(0, 0)
		return
	}
	if record.RestoredAt != nil {
		// The previous boot already dealt with this handoff. Continuing again
		// would run every session twice, which is the double restore the marks
		// exist to prevent.
		b.event("restore.skipped", map[string]any{
			"record": record.StartedAt.Format(time.RFC3339),
			"at":     record.RestoredAt.Format(time.RFC3339),
		})
		b.restoredNow(0, 0)
		return
	}
	b.event("restore.record", map[string]any{
		"record":  record.StartedAt.Format(time.RFC3339),
		"total":   len(record.Sessions),
		"paused":  countRecordState(record.Sessions, "paused"),
		"aborted": countRecordState(record.Sessions, "aborted"),
	})

	done := map[string]bool{}
	for _, mark := range record.Restored {
		done[mark.ID] = true
	}
	restored, failed := 0, 0
	ids := make([]string, 0, len(record.Sessions))
	for _, item := range record.Sessions {
		ids = append(ids, item.ID)
	}
	sort.Strings(ids)
	for _, id := range ids {
		if done[id] {
			continue
		}
		if draining != nil && draining() {
			// A drain started under this restore: resuming now would be work the
			// shutdown immediately pauses again, so the entries stay unmarked and
			// the next boot picks them up.
			b.logf("restore: shutdown began, leaving the rest for the next boot")
			break
		}
		item := sessionByID(record.Sessions, id)
		var mark RestoreMark
		// A session whose turn was handed over with an open question must not be
		// continued or prompted: it has to sit exactly where it stopped, waiting for
		// the same answer, or the person's reply would arrive for a question the
		// model has already abandoned.
		if questions := questionsForSession(record.Questions, id); len(questions) > 0 {
			mark = b.restoreQuestions(store, runner, item, questions)
		} else {
			mark = b.restoreOne(store, runner, item, record.StartedAt)
		}
		switch mark.State {
		case "ok":
			restored++
		case "error":
			failed++
		}
		// The mark is written per session, so a crash halfway through a restore
		// leaves the remaining entries for the next boot instead of repeating the
		// finished ones.
		record.Restored = append(record.Restored, mark)
		if err := writeShutdownRecord(path, record); err != nil {
			b.logf("restore: mark %s: %v", id, err)
		}
	}
	if failed == 0 && len(record.Restored) >= len(record.Sessions) {
		now := time.Now()
		record.RestoredAt = &now
		if err := writeShutdownRecord(path, record); err != nil {
			b.logf("restore: finish record: %v", err)
		}
	}
	b.event("restore.complete", map[string]any{
		"restored": restored, "failed": failed, "total": len(record.Sessions),
	})
	b.restoredNow(restored, failed)
}

// restoreTarget is the part of the runner a boot uses: a paused session is
// continued, an aborted one is prompted. Naming it keeps the restore's bookkeeping
// testable without a model.
type restoreTarget interface {
	RestoreSession(sessionID string, opened *session.Session) bool
	Start(ctx context.Context, req agent.PromptRequest) bool
	// RestoreWaitingQuestions re-publishes the questions a previous process handed
	// over and parks a new wait for each, without running the model.
	RestoreWaitingQuestions(opened *session.Session, callIDs []string) error
}

// questionsForSession lists the handed-off asks one session owns.
func questionsForSession(questions []ShutdownQuestion, sessionID string) []string {
	var out []string
	for _, item := range questions {
		if item.Session == sessionID {
			out = append(out, item.CallID)
		}
	}
	return out
}

// restoreQuestions puts a handed-off session back into its wait.
//
// It deliberately does not start, resume or prompt: the model must stay exactly
// where it stopped until the person answers the question it was asking.
func (b *bootReporter) restoreQuestions(store *session.Store, runner restoreTarget, item ShutdownSession, callIDs []string) RestoreMark {
	mark := RestoreMark{ID: item.ID, At: time.Now()}
	mark.Action = "questions"
	opened, err := store.Open(item.ID)
	if err != nil {
		mark.State, mark.Error = "error", err.Error()
		b.event("restore.questions", map[string]any{
			"id": item.ID, "action": "open", "state": mark.State, "error": mark.Error,
		})
		return mark
	}
	if err := runner.RestoreWaitingQuestions(opened, callIDs); err != nil {
		mark.State, mark.Error = "error", err.Error()
	} else {
		mark.State = "ok"
	}
	b.event("restore.questions", map[string]any{
		"id": item.ID, "action": "questions", "state": mark.State, "callIds": callIDs,
	})
	return mark
}

// restoreOne continues one session and reports what happened.
func (b *bootReporter) restoreOne(store *session.Store, runner restoreTarget, item ShutdownSession, startedAt time.Time) RestoreMark {
	mark := RestoreMark{ID: item.ID, At: time.Now()}
	opened, err := store.Open(item.ID)
	if err != nil {
		mark.Action, mark.State, mark.Error = "open", "error", err.Error()
		b.event("restore.session", map[string]any{
			"id": item.ID, "action": "open", "state": "error", "error": err.Error(),
		})
		return mark
	}
	switch item.State {
	case "handoff":
		// A handed-off session is restored by restartFromQuestions above, which
		// knows its call ids. Reaching here means the record claimed the state but
		// carried no question, so there is nothing to publish and continuing would
		// run the model against a step whose tool call has no result.
		mark.Action, mark.State = "questions", "error"
		mark.Error = "the handoff names no question to restore"
		b.event("restore.session", map[string]any{
			"id": item.ID, "action": mark.Action, "state": mark.State, "error": mark.Error,
		})
		return mark
	case "aborted":
		// The turn was stopped mid-flight, so continuing needs a prompt: the
		// person asked for the work, the process went away, and this is where it
		// picks up.
		mark.Action = "resume"
		started := runner.Start(context.Background(), agent.PromptRequest{
			Session: opened,
			Content: []agent.ContentPart{{Type: "text", Text: restoredMessage}},
			RPCID:   "restore-" + item.ID,
		})
		if started {
			mark.State = "ok"
		} else {
			mark.State, mark.Error = "error", "the session did not accept a turn"
		}
		b.event("restore.session", map[string]any{
			"id": item.ID, "action": "resume", "message": restoredMessage, "state": mark.State,
		})
	default:
		mark.Action = "continue"
		checkpoint, paused, err := agent.PausedCheckpoint(context.Background(), opened)
		if err != nil {
			mark.State, mark.Error = "error", err.Error()
			b.event("restore.session", map[string]any{
				"id": item.ID, "action": mark.Action, "state": mark.State, "error": mark.Error,
			})
			return mark
		}
		if !paused || checkpoint.Time < startedAt.UnixMilli() ||
			(item.CheckpointSeq != nil && checkpoint.Seq != *item.CheckpointSeq) {
			mark.Action, mark.State = "skip", "skipped"
			b.event("restore.session", map[string]any{
				"id": item.ID, "action": mark.Action, "state": mark.State, "reason": "pause checkpoint is no longer current",
			})
			return mark
		}
		if runner.RestoreSession(item.ID, opened) {
			mark.State = "ok"
		} else {
			mark.State, mark.Error = "error", "the session did not resume"
		}
		b.event("restore.session", map[string]any{
			"id": item.ID, "action": "continue", "state": mark.State,
		})
	}
	return mark
}

// sessionByID finds one entry.
func sessionByID(sessions []ShutdownSession, id string) ShutdownSession {
	for _, item := range sessions {
		if item.ID == id {
			return item
		}
	}
	return ShutdownSession{ID: id, State: "paused"}
}

// countRecordState counts entries in one state.
func countRecordState(sessions []ShutdownSession, state string) int {
	count := 0
	for _, item := range sessions {
		if item.State == state {
			count++
		}
	}
	return count
}
