package host

// Graceful shutdown and boot reporting.
//
// A restart during work used to cost every running turn: the serve context was
// cancelled, the runner aborted each one with a disposal, and the thread showed
// up as aborted. This file replaces that with the sequence a person expects --
// sessions suspend at their next checkpoint, whatever could not suspend in time
// is stopped, the fact is written down, and the next process picks it up.
//
// Two files carry the story, both JSONL, both read back over HTTP as SSE:
//
//   - <DataDir>/shutdown-events.jsonl  how the drain went, written as it happens
//   - <DataDir>/startup-events.jsonl   how the boot went, truncated per process
//
// and one file carries the handoff across processes:
//
//   - <DataDir>/shutdown.json          what was paused or stopped, and what the
//                                      next boot has already restored

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

const (
	// startupEventsFile is this process's boot report. Truncated at boot: the
	// file answers "what did this process do", and the previous process's answer
	// belongs to the previous process.
	startupEventsFile = "startup-events.jsonl"
	// shutdownEventsFile is one drain's report, written while it happens.
	shutdownEventsFile = "shutdown-events.jsonl"
	// shutdownRecordFile is the handoff the next boot restores from.
	shutdownRecordFile = "shutdown.json"

	// defaultDrainTimeout is how long a graceful shutdown waits for sessions to
	// reach a checkpoint. Three minutes is longer than any single step of real
	// work and shorter than a person's patience for a restart.
	defaultDrainTimeout = 3 * time.Minute
	// drainPoll is how often the drain re-reads which sessions are still running.
	drainPoll = 100 * time.Millisecond

	// restoredMessage is the prompt an aborted session receives on the next boot.
	restoredMessage = "resume (server back)"
)

// lifecycleLog appends one JSONL record per event and prints the same event as
// one log line. One producer, two sinks: a reader of the stream and a reader of
// the service log can never be told different stories.
type lifecycleLog struct {
	mu   sync.Mutex
	path string
	file *os.File
	seq  int
	logf func(format string, args ...any)
}

// openLifecycleLog truncates path and returns a writer for it. A path that cannot
// be created yields a logger that still prints: losing the file must not lose the
// shutdown.
func openLifecycleLog(path string, logf func(format string, args ...any)) *lifecycleLog {
	log := &lifecycleLog{path: path, logf: logf}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err == nil {
		if file, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600); err == nil {
			log.file = file
		}
	}
	return log
}

// Emit writes one record and prints its line.
func (l *lifecycleLog) Emit(kind string, fields map[string]any) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.seq++
	record := make(map[string]any, len(fields)+3)
	for key, value := range fields {
		record[key] = value
	}
	record["seq"] = l.seq
	record["at"] = time.Now().Format(time.RFC3339Nano)
	record["kind"] = kind
	line, err := json.Marshal(record)
	if err != nil {
		return
	}
	if l.file != nil {
		_, _ = l.file.Write(append(line, '\n'))
		_ = l.file.Sync()
	}
	if l.logf != nil {
		l.logf("%s", describeLifecycleRecord(kind, fields))
	}
}

// Path is the file a reader follows, or "" when nothing was written.
func (l *lifecycleLog) Path() string {
	if l == nil {
		return ""
	}
	return l.path
}

// Close releases the file. The path stays readable for later readers.
func (l *lifecycleLog) Close() {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.file != nil {
		_ = l.file.Close()
		l.file = nil
	}
}

// describeLifecycleRecord renders the log line for one record. It is deliberately
// short: the file keeps every field, the line keeps the story.
func describeLifecycleRecord(kind string, fields map[string]any) string {
	text := kind
	for _, key := range []string{"version", "port", "dataDir", "id", "action", "state", "error", "addr", "paused", "aborted", "total", "record", "ms"} {
		value, ok := fields[key]
		if !ok {
			continue
		}
		text += fmt.Sprintf(" %s=%v", key, value)
	}
	return text
}

// ShutdownSession is one session this drain affected.
type ShutdownSession struct {
	ID    string    `json:"id"`
	Cwd   string    `json:"cwd,omitempty"`
	State string    `json:"state"`
	Cause string    `json:"cause,omitempty"`
	At    time.Time `json:"at"`
}

// RestoreMark records that the boot after a shutdown dealt with one session, so a
// later boot does not deal with it twice.
type RestoreMark struct {
	ID     string    `json:"id"`
	Action string    `json:"action"`
	State  string    `json:"state"`
	Error  string    `json:"error,omitempty"`
	At     time.Time `json:"at"`
}

// ShutdownRecord is the handoff between two processes.
type ShutdownRecord struct {
	StartedAt  time.Time         `json:"startedAt"`
	DeadlineAt time.Time         `json:"deadlineAt"`
	PID        int               `json:"pid"`
	Reason     string            `json:"reason"`
	Sessions   []ShutdownSession `json:"sessions"`
	RestoredAt *time.Time        `json:"restoredAt,omitempty"`
	Restored   []RestoreMark     `json:"restored,omitempty"`
}

// readShutdownRecord reads the handoff, or nil when there is none to read.
func readShutdownRecord(path string) (*ShutdownRecord, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var record ShutdownRecord
	if err := json.Unmarshal(raw, &record); err != nil {
		return nil, fmt.Errorf("read shutdown record: %w", err)
	}
	return &record, nil
}

// writeShutdownRecord publishes the handoff atomically, so a reader never sees
// half a record and a crash never leaves a torn one behind.
func writeShutdownRecord(path string, record *ShutdownRecord) error {
	raw, err := json.MarshalIndent(record, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, append(raw, '\n'), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// turnController is the part of the runner a drain drives. Naming it here keeps
// the shutdown sequence testable without a model: the rule being proved is what
// the drain does with running sessions, not how a turn ends.
type turnController interface {
	RunningSessions() []string
	RequestPauseAtCheckpoint(sessionID string) bool
	Busy(sessionID string) bool
	TerminateForShutdown(sessionID string) bool
}

// drainController runs one graceful shutdown and reports it.
type drainController struct {
	dataDir string
	runner  turnController
	store   *session.Store
	logf    func(format string, args ...any)
	timeout time.Duration
	stop    func()

	mu       sync.Mutex
	draining bool
	events   *lifecycleLog
	record   *ShutdownRecord
	finished bool
}

// begin starts a drain and returns immediately. A second call while draining
// changes nothing: the request is the promise, and there is no "now".
func (d *drainController) begin(reason string) {
	if d == nil {
		return
	}
	d.mu.Lock()
	if d.draining {
		d.mu.Unlock()
		d.events.Emit("accepted", map[string]any{"alreadyDraining": true})
		return
	}
	d.draining = true
	running := d.runner.RunningSessions()
	sort.Strings(running)
	started := time.Now()
	d.record = &ShutdownRecord{
		StartedAt: started, DeadlineAt: started.Add(d.timeout),
		PID: os.Getpid(), Reason: reason,
	}
	d.mu.Unlock()

	// The stream the caller is about to read is created here, before the
	// response is written, so the reader cannot miss its first record.
	d.events = openLifecycleLog(filepath.Join(d.dataDir, shutdownEventsFile), d.logf)
	d.events.Emit("draining", map[string]any{
		"running": len(running), "reason": reason,
		"deadlineAt": d.record.DeadlineAt.Format(time.RFC3339),
		"graceMs":    d.timeout.Milliseconds(),
	})
	go d.run(running, d.record.DeadlineAt)
}

// draining reports whether a graceful shutdown has begun.
func (d *drainController) isDraining() bool {
	if d == nil {
		return false
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.draining
}

// eventsPath is the file the shutdown stream follows.
func (d *drainController) eventsPath() string {
	if d == nil {
		return ""
	}
	return filepath.Join(d.dataDir, shutdownEventsFile)
}

// run waits for the sessions to suspend, stops the ones that did not, writes the
// record, and ends the process's serving.
func (d *drainController) run(running []string, deadline time.Time) {
	placement := map[string]string{}
	for _, id := range running {
		placement[id] = "paused"
	}
	pending := map[string]bool{}
	for _, id := range running {
		if !d.runner.RequestPauseAtCheckpoint(id) {
			// Stock that is not a turn (maintenance) has no checkpoint to reach;
			// it is not recorded, because there is nothing to restore.
			delete(placement, id)
			continue
		}
		pending[id] = true
	}
	for len(pending) > 0 {
		advanced := false
		for id := range pending {
			if d.runner.Busy(id) {
				continue
			}
			delete(pending, id)
			advanced = true
			d.events.Emit("paused", map[string]any{
				"id": id, "state": "paused",
				"elapsedMs": time.Since(d.record.StartedAt).Milliseconds(),
			})
		}
		if !advanced && time.Now().After(deadline) {
			break
		}
		if len(pending) == 0 {
			break
		}
		time.Sleep(drainPoll)
	}
	for id := range pending {
		placement[id] = "aborted"
		d.runner.TerminateForShutdown(id)
		d.events.Emit("aborted", map[string]any{
			"id": id, "state": "aborted", "cause": "timeout",
			"elapsedMs": time.Since(d.record.StartedAt).Milliseconds(),
		})
	}
	d.persist(placement)
}

// persist writes the handoff and ends the serve loop.
func (d *drainController) persist(placement map[string]string) {
	ids := make([]string, 0, len(placement))
	for id := range placement {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	sessions := make([]ShutdownSession, 0, len(ids))
	for _, id := range ids {
		sessions = append(sessions, ShutdownSession{
			ID: id, State: placement[id], At: time.Now(),
		})
	}
	d.mu.Lock()
	d.record.Sessions = sessions
	record := d.record
	d.mu.Unlock()

	path := filepath.Join(d.dataDir, shutdownRecordFile)
	if len(sessions) > 0 {
		if err := writeShutdownRecord(path, record); err != nil {
			d.events.Emit("record.failed", map[string]any{"error": err.Error()})
			d.logf("shutdown record: %v", err)
		} else {
			d.events.Emit("record", map[string]any{
				"path": path, "total": len(sessions),
				"paused": countState(sessions, "paused"), "aborted": countState(sessions, "aborted"),
			})
		}
	} else {
		// Nothing was running: there is nothing to restore, and a stale record
		// from an earlier drain must not be restored a second time.
		if err := os.Remove(path); err == nil {
			d.events.Emit("record.cleared", map[string]any{"path": path})
		}
	}
	d.events.Emit("finished", map[string]any{
		"exiting": true, "total": len(sessions),
		"paused": countState(sessions, "paused"), "aborted": countState(sessions, "aborted"),
		"ms": time.Since(record.StartedAt).Milliseconds(),
	})
	d.mu.Lock()
	d.finished = true
	d.mu.Unlock()
	d.events.Close()
	if d.stop != nil {
		d.stop()
	}
}

// countState counts sessions in one state.
func countState(sessions []ShutdownSession, state string) int {
	count := 0
	for _, item := range sessions {
		if item.State == state {
			count++
		}
	}
	return count
}
