package agent

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode/utf8"

	"github.com/xhd2015/deepseek-harness-go/session"
)

const (
	jobLiveRetention    = 256 * 1024
	jobSettledRetention = 16 * 1024
	jobOwnerLimit       = 10
	jobWaitDefault      = 30 * time.Second
	jobWaitMax          = 600 * time.Second
)

// jobSpillLimit bounds one stream's spill file. The ring keeps 256 KiB; the file
// keeps the whole stream, because that is what the notice promises -- up to a size
// a runaway loop cannot use to fill the disk. A variable, not a constant, so a test
// can prove the truncation marker without writing 64 MiB.
var jobSpillLimit int64 = 64 << 20

type jobManager struct {
	mu   sync.Mutex
	seq  uint64
	jobs map[string]*backgroundJob
}

type backgroundJob struct {
	mu sync.Mutex

	id    string
	kind  string
	label string
	owner string
	// manager is the registry that holds this job, so settlement can prune the finished history.
	manager    *jobManager
	seq        uint64
	status     string
	detail     string
	startedAt  int64
	finishedAt int64

	stdout        []byte
	stderr        []byte
	stdoutRead    int
	stderrRead    int
	stdoutDropped bool
	stderrDropped bool
	// The complete stream, on disk, so a reader that fell behind is told where the
	// rest is instead of "(unavailable)". DSH does the same with the shell's
	// per-stream spill file.
	spillOut, spillErr                   *os.File
	spillOutPath, spillErrPath           string
	spillOutBytes, spillErrBytes         int64
	spillOutTruncated, spillErrTruncated bool

	cancel          func()
	cancelRequested bool
	done            chan struct{}
	notify          func(string)
	emit            func(string, any) error

	suppressNotice bool
	settleCause    string
	killReason     string
	toolCall       map[string]any
	waiters        map[chan struct{}]struct{}
}

func newJobManager() *jobManager {
	return &jobManager{jobs: map[string]*backgroundJob{}}
}

func randomJobID(kind string) string {
	buf := make([]byte, 8)
	if _, err := rand.Read(buf); err != nil {
		return fmt.Sprintf("%s-%d", kind, time.Now().UnixNano())
	}
	return kind + "-" + hex.EncodeToString(buf)
}

func (m *jobManager) register(inv ToolInvocation, kind, label string) (*backgroundJob, error) {
	owner := ""
	if inv.SessionID != "" {
		owner = "session-" + inv.SessionID
	}
	id := randomJobID(kind)
	// Opened before the registry lock: creating two small files must not hold the
	// manager while a filesystem is slow.
	spill := openJobSpill(inv.SessionDir, id)
	m.mu.Lock()
	defer m.mu.Unlock()
	m.seq++
	seq := m.seq
	live := 0
	for _, job := range m.jobs {
		job.mu.Lock()
		active := job.status == "running" || job.status == "stopping"
		job.mu.Unlock()
		if job.owner == owner && active {
			live++
		}
	}
	if live >= jobOwnerLimit {
		spill.close()
		return nil, fmt.Errorf("background job limit reached for this owner (limit: %d); use job_kill to stop an unneeded job, wait for it to finish, then retry", jobOwnerLimit)
	}
	job := &backgroundJob{
		id:        id,
		kind:      kind,
		label:     label,
		owner:     owner,
		seq:       seq,
		status:    "running",
		startedAt: time.Now().UnixMilli(),
		done:      make(chan struct{}),
		waiters:   map[chan struct{}]struct{}{},
		notify:    inv.Notify,
		emit:      inv.Emit,
	}
	job.spillOut, job.spillOutPath = spill.out, spill.outPath
	job.spillErr, job.spillErrPath = spill.err, spill.errPath
	if inv.CallID != "" {
		job.toolCall = map[string]any{"callId": inv.CallID, "rootCallId": inv.RootCallID}
	}
	m.jobs[id] = job
	if inv.Emit != nil {
		data := map[string]any{
			"jobId":     id,
			"owner":     owner,
			"kind":      kind,
			"label":     label,
			"startedAt": job.startedAt,
		}
		if job.toolCall != nil {
			data["toolCall"] = job.toolCall
		}
		if err := inv.Emit(session.EventJobRegistered, data); err != nil {
			delete(m.jobs, id)
			spill.close()
			return nil, fmt.Errorf("failed to register background job: %v", err)
		}
	}
	return job, nil
}

func jobOwnerForSession(sessionID string) string {
	if sessionID == "" {
		return ""
	}
	return "session-" + sessionID
}

// lookup enforces the same isolation fence as DSH: a job is reachable only by
// its owner, while unowned jobs are open to every caller.
func (m *jobManager) lookup(id, owner string) (*backgroundJob, error) {
	m.mu.Lock()
	job := m.jobs[id]
	m.mu.Unlock()
	if job == nil {
		return nil, fmt.Errorf("unknown job %s", id)
	}
	if job.owner != "" && job.owner != owner {
		return nil, fmt.Errorf("job %s belongs to another session", id)
	}
	return job, nil
}

func (m *jobManager) list(owner string) []*backgroundJob {
	m.mu.Lock()
	jobs := make([]*backgroundJob, 0, len(m.jobs))
	for _, job := range m.jobs {
		if job.owner == "" || job.owner == owner {
			jobs = append(jobs, job)
		}
	}
	m.mu.Unlock()
	sort.Slice(jobs, func(i, j int) bool { return jobs[i].seq < jobs[j].seq })
	return jobs
}

// listAll returns every job regardless of owner. Teardown must cancel the jobs
// owned by the agent sessions too; list("") intentionally only exposes unowned
// jobs to a caller without a session.
func (m *jobManager) listAll() []*backgroundJob {
	m.mu.Lock()
	jobs := make([]*backgroundJob, 0, len(m.jobs))
	for _, job := range m.jobs {
		jobs = append(jobs, job)
	}
	m.mu.Unlock()
	sort.Slice(jobs, func(i, j int) bool { return jobs[i].seq < jobs[j].seq })
	return jobs
}

func (m *jobManager) closeAll() {
	jobs := m.listAll()
	for _, job := range jobs {
		job.mu.Lock()
		if job.status == "running" || job.status == "stopping" {
			job.settleCause = "teardown"
			job.suppressNotice = true
			cancel := job.cancel
			job.cancelRequested = true
			job.mu.Unlock()
			if cancel != nil {
				cancel()
			}
		} else {
			job.mu.Unlock()
		}
	}
	// Cancellation is asynchronous. Give producers a bounded chance to settle
	// so teardown does not return while their child processes are still dying.
	deadline := time.After(3 * time.Second)
	for _, job := range jobs {
		select {
		case <-job.done:
		case <-deadline:
			return
		}
	}
}

type jobWriter struct {
	job     *backgroundJob
	channel string
}

func (w jobWriter) Write(p []byte) (int, error) {
	w.job.appendOutput(w.channel, p)
	return len(p), nil
}

func (j *backgroundJob) appendOutput(channel string, data []byte) {
	j.mu.Lock()
	defer j.mu.Unlock()
	if channel == "stderr" {
		j.stderr = append(j.stderr, data...)
		j.spillWriteLocked(j.spillErr, &j.spillErrBytes, &j.spillErrTruncated, data)
		if len(j.stderr) > jobLiveRetention {
			drop := len(j.stderr) - jobLiveRetention
			j.stderr = append([]byte(nil), j.stderr[drop:]...)
			if j.stderrRead >= drop {
				j.stderrRead -= drop
			} else {
				j.stderrRead = 0
				j.stderrDropped = true
			}
		}
		return
	}
	j.stdout = append(j.stdout, data...)
	j.spillWriteLocked(j.spillOut, &j.spillOutBytes, &j.spillOutTruncated, data)
	if len(j.stdout) > jobLiveRetention {
		drop := len(j.stdout) - jobLiveRetention
		j.stdout = append([]byte(nil), j.stdout[drop:]...)
		if j.stdoutRead >= drop {
			j.stdoutRead -= drop
		} else {
			j.stdoutRead = 0
			j.stdoutDropped = true
		}
	}
}

// stopWasRequested reports whether a kill arrived before a process could be attached.
//
// A stop that lands during a launch must not be lost: attach() would honour it, but a launch
// that is still preparing has nothing attached yet, so it must ask before resuming.
func (j *backgroundJob) stopWasRequested() bool {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.cancelRequested
}

// attach arms cancellation for a started process. A stop request may arrive
// between registration and a successful spawn, so attach must honor the
// already-recorded request instead of losing it.
func (j *backgroundJob) attach(cancel func()) {
	j.mu.Lock()
	j.cancel = cancel
	stop := j.cancelRequested
	j.mu.Unlock()
	if stop && cancel != nil {
		cancel()
	}
}

// settle records the terminal outcome once. The durable job/settled event is
// appended before a completion notice is delivered.
func (j *backgroundJob) settle(status, detail string, producerReported bool) {
	j.mu.Lock()
	if j.status == "completed" || j.status == "killed" || j.status == "failed" {
		j.mu.Unlock()
		return
	}
	cause := "producer"
	if j.settleCause == "teardown" {
		// Teardown announced its cause before cancelling; the producer's Wait
		// reports the signal, but the settlement still belongs to teardown.
		cause = "teardown"
	} else if j.status == "stopping" {
		// A model kill sets the cause before the producer reports the signal.
		cause = "kill"
		if status == "killed" && j.killReason != "" {
			detail += "; " + j.killReason
		}
	}
	j.status = status
	j.detail = detail
	j.finishedAt = time.Now().UnixMilli()
	j.settleCause = cause
	// The stream is complete, so its file is complete: release the handle and keep
	// the path the notice names.
	j.closeSpillLocked()
	suppress := j.suppressNotice
	notify := j.notify
	waiters := make([]chan struct{}, 0, len(j.waiters))
	for waiter := range j.waiters {
		waiters = append(waiters, waiter)
	}
	j.waiters = map[chan struct{}]struct{}{}
	j.trimSettledLocked()
	data := map[string]any{
		"jobId":            j.id,
		"owner":            j.owner,
		"kind":             j.kind,
		"label":            j.label,
		"startedAt":        j.startedAt,
		"finishedAt":       j.finishedAt,
		"status":           status,
		"cause":            cause,
		"producerReported": producerReported,
	}
	if j.toolCall != nil {
		data["toolCall"] = j.toolCall
	}
	if detail != "" {
		data["detail"] = detail
	}
	j.mu.Unlock()
	// Commit the durable settlement before releasing waits so a job_output that
	// observes the terminal status can rely on the event already being logged.
	if j.emit != nil {
		_ = j.emit(session.EventJobSettled, data)
	}
	close(j.done)
	for _, waiter := range waiters {
		close(waiter)
	}
	if notify != nil && !suppress && len(waiters) == 0 && cause != "teardown" {
		notify(fmt.Sprintf("background job %s (%s: %s) finished %s. Read its output with job_output.",
			j.id, j.kind, j.label, j.statusLine()))
	}
}

func (j *backgroundJob) trimSettledLocked() {
	trim := func(data []byte, read int) ([]byte, int) {
		keep := len(data) - read
		if keep < jobSettledRetention {
			keep = jobSettledRetention
		}
		if keep >= len(data) {
			return data, read
		}
		drop := len(data) - keep
		next := read - drop
		if next < 0 {
			next = 0
		}
		return append([]byte(nil), data[drop:]...), next
	}
	j.stdout, j.stdoutRead = trim(j.stdout, j.stdoutRead)
	j.stderr, j.stderrRead = trim(j.stderr, j.stderrRead)
}

func (j *backgroundJob) statusLine() string {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.detail != "" {
		return fmt.Sprintf("[status: %s, %s]", j.status, j.detail)
	}
	return fmt.Sprintf("[status: %s]", j.status)
}

func (j *backgroundJob) snapshot() map[string]any {
	j.mu.Lock()
	defer j.mu.Unlock()
	value := map[string]any{
		"id":        j.id,
		"kind":      j.kind,
		"label":     j.label,
		"status":    j.status,
		"startedAt": j.startedAt,
	}
	if j.detail != "" {
		value["detail"] = j.detail
	}
	if j.finishedAt != 0 {
		value["finishedAt"] = j.finishedAt
	}
	return value
}

// registerWaiter adds a live wait. A settlement that releases it is reported as
// awaited, so the tool result is the model's only delivery of the completion.
func (j *backgroundJob) registerWaiter() chan struct{} {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.status == "completed" || j.status == "killed" || j.status == "failed" {
		return nil
	}
	waiter := make(chan struct{})
	j.waiters[waiter] = struct{}{}
	return waiter
}

func (j *backgroundJob) removeWaiter(waiter chan struct{}) {
	if waiter == nil {
		return
	}
	j.mu.Lock()
	delete(j.waiters, waiter)
	j.mu.Unlock()
}

// read returns the output since the previous consuming read.
func (j *backgroundJob) read() string {
	j.mu.Lock()
	defer j.mu.Unlock()
	out := string(j.stdout[j.stdoutRead:])
	errText := string(j.stderr[j.stderrRead:])
	j.stdoutRead = len(j.stdout)
	j.stderrRead = len(j.stderr)
	lossy := j.stdoutDropped || j.stderrDropped
	droppedOut, droppedErr := j.stdoutDropped, j.stderrDropped
	j.stdoutDropped = false
	j.stderrDropped = false
	body := out
	if body != "" && errText != "" && !strings.HasSuffix(body, "\n") {
		body += "\n"
	}
	if errText != "" {
		body += "[stderr]\n" + errText
	}
	if lossy {
		if body != "" && !strings.HasSuffix(body, "\n") {
			body += "\n"
		}
		body += "[some output was dropped from memory; full output: " + j.spillNoticeLocked(droppedOut, droppedErr) + "]"
	}
	return body
}

func (j *backgroundJob) finished() bool {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.status == "completed" || j.status == "killed" || j.status == "failed"
}

func (j *backgroundJob) stopByModel(reason string) bool {
	j.mu.Lock()
	if j.status == "completed" || j.status == "killed" || j.status == "failed" {
		j.mu.Unlock()
		return false
	}
	j.suppressNotice = true
	j.status = "stopping"
	j.killReason = reason
	j.cancelRequested = true
	cancel := j.cancel
	j.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	return true
}

// adopt turns a still-running foreground command into a background job without
// re-running it: the job takes the output produced so far, the wait goroutine
// that already owns the process, and the kill func for job_kill. DSH calls this
// promotion when a foreground bash call reaches its timeout
// (packages/shell/tool-bash/src/index.ts, promoteOnTimeout).
func (m *jobManager) adopt(inv ToolInvocation, kind, label, seedStdout, seedStderr string, done <-chan error, kill func()) (*backgroundJob, error) {
	job, err := m.register(inv, kind, label)
	if err != nil {
		return nil, err
	}
	job.appendOutput("stdout", []byte(seedStdout))
	job.appendOutput("stderr", []byte(seedStderr))
	job.attach(kill)
	go func() {
		waitErr := <-done
		exitCode := 0
		signalName := ""
		if waitErr != nil {
			var exitErr *exec.ExitError
			if !isExitError(waitErr, &exitErr) {
				job.settle("failed", waitErr.Error(), true)
				return
			}
			if status, ok := exitErr.Sys().(syscall.WaitStatus); ok && status.Signaled() {
				signalName = signalText(status.Signal())
			} else {
				exitCode = exitErr.ExitCode()
			}
		}
		if signalName != "" {
			job.settle("killed", "signal: "+signalName, true)
			return
		}
		job.settle("completed", fmt.Sprintf("exit code: %d", exitCode), true)
	}()
	return job, nil
}

func (j *backgroundJob) startProcess(cmd *exec.Cmd) error {
	cmd.Stdout = jobWriter{job: j, channel: "stdout"}
	cmd.Stderr = jobWriter{job: j, channel: "stderr"}
	if err := cmd.Start(); err != nil {
		j.settle("failed", err.Error(), false)
		return err
	}
	j.attach(func() {
		_ = terminateProcessGroup(cmd)
	})
	go func() {
		waitErr := cmd.Wait()
		exitCode := 0
		signalName := ""
		if waitErr != nil {
			var exitErr *exec.ExitError
			if !isExitError(waitErr, &exitErr) {
				j.settle("failed", waitErr.Error(), true)
				return
			}
			if status, ok := exitErr.Sys().(syscall.WaitStatus); ok && status.Signaled() {
				signalName = signalText(status.Signal())
			} else {
				exitCode = exitErr.ExitCode()
			}
		}
		if signalName != "" {
			j.settle("killed", "signal: "+signalName, true)
			return
		}
		j.settle("completed", fmt.Sprintf("exit code: %d", exitCode), true)
	}()
	return nil
}

func (e *ToolExecutor) jobOutput(ctx context.Context, inv ToolInvocation, args map[string]any) ToolOutcome {
	id, ok := stringArg(args, "job_id")
	if !ok || strings.TrimSpace(id) == "" {
		return ToolOutcome{Text: "invalid job_id: expected a non-empty string", IsError: true}
	}
	// The argument is validated before the job is looked up, so a bad timeout is
	// reported as a bad timeout rather than as an unknown job -- the ordering DSH
	// uses, and the one that tells a caller what to fix.
	wait := boolArg(args, "wait")
	timeout := jobWaitDefault
	if raw, present := args["timeout_ms"]; present {
		value, ok := numberArg(args, "timeout_ms")
		if !ok || value <= 0 {
			return ToolOutcome{Text: fmt.Sprintf("invalid timeout_ms: expected a positive number of milliseconds, got %v", raw), IsError: true}
		}
		if value > float64(jobWaitMax/time.Millisecond) {
			value = float64(jobWaitMax / time.Millisecond)
		}
		timeout = time.Duration(value * float64(time.Millisecond))
	}
	owner := jobOwnerForSession(inv.SessionID)
	job, err := e.jobs.lookup(id, owner)
	if err != nil {
		return ToolOutcome{Text: err.Error(), IsError: true}
	}
	if wait {
		// A user message ends this wait without touching the job: the person has
		// something to say now, and the job keeps producing output they can collect
		// with another job_output.
		steer, steerPending := e.yieldWaitFor(inv)
		if steerPending {
			return jobOutputResult(job, yieldReturned)
		}
		if waiter := job.registerWaiter(); waiter != nil {
			timer := time.NewTimer(timeout)
			stopped := false
			select {
			case <-waiter:
			case <-steer:
				stopped = true
				job.removeWaiter(waiter)
			case <-timer.C:
				job.removeWaiter(waiter)
			case <-ctx.Done():
				job.removeWaiter(waiter)
				timer.Stop()
				return ToolOutcome{Text: "[stopped: cancelled]", IsError: true}
			}
			timer.Stop()
			if stopped {
				return jobOutputResult(job, yieldReturned)
			}
		}
	}
	body := job.read()
	if body == "" {
		body = "(no new output)"
	}
	if !strings.HasSuffix(body, "\n") {
		body += "\n"
	}
	body += job.statusLine()
	// The harness truncates a result by keeping its head, and this result's
	// answer lives in its tail: the dropped-output notice, the spill path, the
	// status. A 256 KiB ring fills the result limit exactly, so without this the
	// model would receive 256 KiB of the stream and nothing else.
	return ToolOutcome{Text: fitToolResultText(body)}
}

// jobOutputResult renders what a job has produced so far, with a notice saying why
// the wait ended. A wait that yields is not a failure: the job is still running and
// its output is still readable.
func jobOutputResult(job *backgroundJob, kind YieldKind) ToolOutcome {
	body := job.read()
	if body == "" {
		body = "(no new output)"
	}
	if !strings.HasSuffix(body, "\n") {
		body += "\n"
	}
	return ToolOutcome{Text: fitToolResultText(body + job.statusLine() + "\n" + YieldNotice(kind, job.id))}
}

// yieldWaitFor reports the steer channel for one invocation.
func (e *ToolExecutor) yieldWaitFor(inv ToolInvocation) (<-chan struct{}, bool) {
	if e == nil || e.yieldWait == nil || inv.SessionID == "" {
		return nil, false
	}
	return e.yieldWait(inv.SessionID)
}

// fitToolResultText keeps a result under the durable limit from its tail, with a
// marker saying how much of the head went missing.
func fitToolResultText(text string) string {
	if len(text) <= toolOutputLimit {
		return text
	}
	const marker = "[output truncated: the earlier %d bytes of this result were dropped, keeping the end]\n"
	// The number is formatted twice: its width is fixed once the length is known,
	// so a second pass keeps the total inside the limit.
	dropped := len(text) - toolOutputLimit + len(fmt.Sprintf(marker, len(text)))
	if dropped < 0 {
		dropped = 0
	}
	head := fmt.Sprintf(marker, dropped)
	budget := toolOutputLimit - len(head)
	if budget <= 0 {
		return truncateUTF8(head, toolOutputLimit)
	}
	tail := text[len(text)-budget:]
	for len(tail) > 0 && !utf8.RuneStart(tail[0]) {
		tail = tail[1:]
	}
	return head + tail
}

func (e *ToolExecutor) jobList(inv ToolInvocation) ToolOutcome {
	jobs := e.jobs.list(jobOwnerForSession(inv.SessionID))
	if len(jobs) == 0 {
		return ToolOutcome{Text: "(no background jobs)"}
	}
	lines := make([]string, 0, len(jobs))
	for _, job := range jobs {
		job.mu.Lock()
		lines = append(lines, fmt.Sprintf("%s [%s] %s — %s", job.id, job.kind, job.status, job.label))
		job.mu.Unlock()
	}
	return ToolOutcome{Text: strings.Join(lines, "\n")}
}

func (e *ToolExecutor) jobKill(inv ToolInvocation, args map[string]any) ToolOutcome {
	id, ok := stringArg(args, "job_id")
	if !ok || strings.TrimSpace(id) == "" {
		return ToolOutcome{Text: "invalid job_id: expected a non-empty string", IsError: true}
	}
	reason, _ := stringArg(args, "reason")
	owner := jobOwnerForSession(inv.SessionID)
	job, err := e.jobs.lookup(id, owner)
	if err != nil {
		return ToolOutcome{Text: err.Error(), IsError: true}
	}
	if job.stopByModel(reason) {
		return ToolOutcome{Text: "requested cancellation of job " + id}
	}
	return ToolOutcome{Text: fmt.Sprintf("job %s had already finished %s", id, job.statusLine())}
}

func (e *ToolExecutor) closeJobs() {
	if e != nil && e.jobs != nil {
		e.jobs.closeAll()
	}
}

// remove drops one job record.
//
// This is what a FOREGROUND call does when it settles while the caller was still waiting: the
// model never saw the job id, so leaving a record behind would accumulate one entry per
// foreground command and let a later job_output read output nobody was ever told about. The
// reference removes the record and suppresses the notice for exactly that reason, and it does so
// per call rather than by trimming a global history.
func (m *jobManager) remove(id, owner string) error {
	m.mu.Lock()
	job := m.jobs[id]
	if job == nil {
		m.mu.Unlock()
		return fmt.Errorf("unknown job %s", id)
	}
	if job.owner != "" && job.owner != owner {
		m.mu.Unlock()
		return fmt.Errorf("job %s belongs to another session", id)
	}
	// Suppress the completion notice: the caller already carries this result, so a notice would
	// be a second report of one fact.
	job.mu.Lock()
	job.suppressNotice = true
	status := job.status
	job.mu.Unlock()
	delete(m.jobs, id)
	m.mu.Unlock()
	_ = status
	return nil
}

// jobSpillFiles is the pair of files one job writes its complete streams to.
type jobSpillFiles struct {
	out, err         *os.File
	outPath, errPath string
}

// openJobSpill creates the two spill files for one job, or returns empty paths
// when the session has no directory to write into (an old record, or a binding
// without a home). The caller keeps the paths either way.
func openJobSpill(sessionDir, id string) jobSpillFiles {
	dir := strings.TrimSpace(sessionDir)
	if dir == "" {
		return jobSpillFiles{}
	}
	spillDir := filepath.Join(dir, "spill")
	if err := os.MkdirAll(spillDir, 0o755); err != nil {
		return jobSpillFiles{}
	}
	open := func(suffix string) (*os.File, string) {
		path := filepath.Join(spillDir, "job-"+id+"-"+suffix+".log")
		file, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
		if err != nil {
			return nil, ""
		}
		return file, path
	}
	files := jobSpillFiles{}
	files.out, files.outPath = open("stdout")
	files.err, files.errPath = open("stderr")
	return files
}

// close releases both files.
func (f jobSpillFiles) close() {
	if f.out != nil {
		_ = f.out.Close()
	}
	if f.err != nil {
		_ = f.err.Close()
	}
}

// spillWriteLocked mirrors one chunk into the job's spill file, up to the limit.
//
// A write that fails disables the file for the rest of the job: the ring still
// answers reads, and the notice falls back to naming only the stream it has.
func (j *backgroundJob) spillWriteLocked(file *os.File, written *int64, truncated *bool, data []byte) {
	if file == nil || *truncated || len(data) == 0 {
		return
	}
	remaining := int64(jobSpillLimit) - *written
	if remaining <= 0 {
		*truncated = true
		return
	}
	if int64(len(data)) > remaining {
		data = data[:remaining]
		*truncated = true
	}
	n, err := file.Write(data)
	*written += int64(n)
	if err != nil {
		*truncated = true
	}
}

// spillNoticeLocked renders the paths a lossy read points at. The dropped flags
// are passed in because the read clears them before it renders.
func (j *backgroundJob) spillNoticeLocked(droppedOut, droppedErr bool) string {
	paths := make([]string, 0, 2)
	if droppedOut && j.spillOutPath != "" {
		paths = append(paths, j.spillOutPath)
	}
	if droppedErr && j.spillErrPath != "" {
		paths = append(paths, j.spillErrPath)
	}
	if len(paths) == 0 {
		return "(unavailable)"
	}
	notice := strings.Join(paths, ", ")
	if j.spillOutTruncated || j.spillErrTruncated {
		notice += " (truncated at " + fileDigestSizeText(jobSpillLimit) + ")"
	}
	return notice
}

// closeSpillLocked releases the spill files. Settlement keeps the paths: the
// notice names them, and a reader may still arrive afterwards.
func (j *backgroundJob) closeSpillLocked() {
	if j.spillOut != nil {
		_ = j.spillOut.Close()
		j.spillOut = nil
	}
	if j.spillErr != nil {
		_ = j.spillErr.Close()
		j.spillErr = nil
	}
}
