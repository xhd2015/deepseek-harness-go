package agent

// The confined run's state machine, independent of the platform that spawns the process.
//
// This lives in a portable file on purpose. Every rule below is Go logic — which cancellation
// outcome applies at which state, when a promotion is honest, what a kill owes a caller — and
// the previous rounds shipped these rules as Windows-only code, where they could only be
// observed by reading. A rule that can only be tested on a machine nobody has is a rule that
// stays wrong.
//
// The platform supplies three things through `pwshPlatform`: how to prepare a spawn, how to
// turn a spawn into a child, and nothing else. Everything about ORDER lives here.
//
// # The states, and why each boundary exists
//
//	preparing   the token, the ACL grants, the pipes. Cancelling here means NO process runs.
//	started     the child exists but has executed nothing (CREATE_SUSPENDED). Cancelling here
//	            means kill and wait: nothing observable ever happened.
//	published   the thread was resumed. Only NOW can a deadline PROMOTE, because only now is
//	            there a running process whose output a job can keep reading.
//	settled     the child exited and its output was drained.
//
// # The one defect these states exist to prevent
//
// The earlier shape detached unconditionally on `ctx.Done()`, so a call with no registered job
// reported a promotion while its child was killed by the job's close. The two facts — "is
// there a running process" and "is there somewhere to read it from" — are separate, and a
// promotion needs BOTH.

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/xhd2015/deepseek-harness-go/agent/winsandbox"
)

// pwshState is where a launch has got to.
type pwshState string

const (
	statePreparing pwshState = "preparing"
	stateStarted   pwshState = "started"
	statePublished pwshState = "published"
	stateSettled   pwshState = "settled"
)

// pwshOutcome is how a run stopped.
type pwshOutcome string

const (
	// outcomeSettled means the child ran to completion.
	outcomeSettled pwshOutcome = "settled"
	// outcomePromoted means the deadline expired with a registered job holding the child, so
	// the caller keeps reading through job_output.
	outcomePromoted pwshOutcome = "promoted"
	// outcomeKilled means the run ended by killing the child and waiting for it.
	outcomeKilled pwshOutcome = "killed"
	// outcomeNoProcess means the run never produced a runnable process.
	outcomeNoProcess pwshOutcome = "no-process"
)

// pwshChild is a started process, as this package needs it.
//
// `*winsandbox.Child` satisfies it on Windows; a test supplies its own. Keeping the interface
// here is what lets the state machine run anywhere.
type pwshChild interface {
	Wait() (int, error)
	Kill() error
	Close() error
}

// pwshPlatform is the platform half: prepare and spawn, nothing else.
type pwshPlatform interface {
	// prepare resolves the spawn's argv, environment and roots for one call.
	prepare(ctx context.Context, p *pwshController, workdir string) (winsandbox.SpawnOptions, error)
	// spawn starts the child, honouring the before-resume gate.
	spawn(options winsandbox.SpawnOptions) (pwshChild, error)
}

// pwshExecution is one confined run's settled result.
type pwshExecution struct {
	exitCode int
	stdout   string
	stderr   string
	// stdoutTruncated and stderrTruncated report that the in-memory tail dropped earlier
	// bytes; the spill paths name the complete streams.
	stdoutTruncated bool
	stderrTruncated bool
	stdoutSpill     string
	stderrSpill     string
	// captureErr names a degraded capture: the tail is real, the spill is not.
	captureErr error
	// timeoutMs records the budget this run was given.
	timeoutMs int
	// timedOut reports that the deadline ended the wait.
	timedOut bool
	// processPublished reports that a process was created and resumed.
	processPublished bool
	// outcome is how the run stopped.
	outcome pwshOutcome
	verdict winsandbox.Verdict
	// runnerFailed marks a broken sandbox: the command did not run.
	runnerFailed bool
}

// pwshController owns one confined run.
type pwshController struct {
	executor *ToolExecutor
	inv      ToolInvocation
	// job is the registry entry, when one was admitted. A nil job means no registry answered,
	// so a deadline must KILL rather than promote.
	job *backgroundJob
	// mode is the effective mode, already resolved by the tool layer.
	mode string
	// command is the script the child runs.
	command string
	// workdir is the resolved working directory for this call.
	workdir string
	// output is the capture owned for the child's lifetime.
	output *childStreams
	// platform prepares and spawns. It is a field so a test can substitute it.
	platform pwshPlatform

	mu    sync.Mutex
	state pwshState
	child pwshChild

	// resumeCommitted is the launch's winning claim.
	//
	// Once the gate sets it, the resume WILL run and the deadline may no longer report "nothing
	// ran"; it must wait for the published state and resolve from there. This is what makes the
	// two outcomes mutually exclusive: without it the gate could return, release the lock, and the
	// deadline could claim before ResumeThread executed — after which the command runs anyway.
	resumeCommitted bool
	// deadlineClaimed is the definite handoff between the deadline and the resume.
	//
	// Without it there is a window between "the gate said yes" and "ResumeThread returned" in which
	// the deadline path sees state == preparing/started, reports that no process ran, and the
	// command then starts anyway: one call, two contradictory claims.
	//
	// The handoff is a flag set under mu, not a long-held lock. Whichever side takes mu first
	// decides: the deadline sets deadlineClaimed and knows no resume can follow (the gate checks
	// the flag), or the gate sees no claim, resumes, and sets published — after which the deadline
	// sees a published process. Holding a lock across the whole spawn would work too, but it would
	// make the deadline wait for the very preparation it exists to bound.
	deadlineClaimed bool

	// settleOnce makes settlement single-shot: the settle goroutine and a kill path must not
	// both drain and close.
	settleOnce    sync.Once
	settled       chan struct{}
	settledClosed bool
	settleResult  pwshExecution
	settleErr     error

	// stderr carries a copy of the child's error stream for classification, because the job's
	// ring buffer is consumed by job_output and must not be read twice.
	stderrTap *tapBuffer
}

// tapBuffer keeps a bounded copy of a stream for this call's own classification.
type tapBuffer struct {
	mu    sync.Mutex
	limit int
	data  []byte
}

// Write appends within the limit, keeping the tail.
func (t *tapBuffer) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.data = append(t.data, p...)
	if len(t.data) > t.limit {
		t.data = append(t.data[:0], t.data[len(t.data)-t.limit:]...)
	}
	return len(p), nil
}

// text is the retained tail.
func (t *tapBuffer) text() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return string(t.data)
}

// newPwshController creates a controller for one call.
func newPwshController(executor *ToolExecutor, inv ToolInvocation, job *backgroundJob, mode, command string) *pwshController {
	return &pwshController{
		executor: executor,
		inv:      inv,
		job:      job,
		mode:     mode,
		command:  command,
		platform: defaultPwshPlatform(),
		state:    statePreparing,
		settled:  make(chan struct{}),
	}
}

// currentState reports the state under the lock.
func (p *pwshController) currentState() pwshState {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.state
}

// setState moves to a state.
func (p *pwshController) setState(next pwshState) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.state = next
}

// stderrTapFor returns the tap the capture mirrors stderr into.
func (p *pwshController) stderrTapFor() *tapBuffer {
	if p.stderrTap == nil {
		p.stderrTap = &tapBuffer{limit: bashMaxOutputBytes}
	}
	return p.stderrTap
}

// attachCapture creates the pipes and feeds the job's ring buffer as a tee.
//
// Both streams go to the job so job_output reads LIVE output, and stderr also reaches this
// call's tap so classification never consumes the model's cursor.
func (p *pwshController) attachCapture() (stdout, stderr *os.File, err error) {
	var stdoutTee, stderrTee io.Writer
	if p.job != nil {
		stdoutTee = jobWriter{job: p.job, channel: "stdout"}
		stderrTee = io.MultiWriter(jobWriter{job: p.job, channel: "stderr"}, tolerantWriter{p.stderrTapFor()})
	}
	p.output, err = openChildStreamsTee(p.inv.SessionDir, bashMaxOutputBytes, stdoutTee, stderrTee)
	if err != nil {
		// The directory, because it is the one input this call is given: a packed install can reach
		// here with no session directory at all, and "invalid argument" from a path operation reads
		// like a bug in the capture rather than a missing input.
		return nil, nil, fmt.Errorf("open child streams (sessionDir=%q): %w", p.inv.SessionDir, err)
	}
	stdout, stderr = p.output.WriteEnds()
	return stdout, stderr, nil
}

// start spawns the child and records the transition to started, then published.
//
// The cancellation gate is installed ON the spawn, so a deadline that expires between "the
// process exists" and "the thread resumed" kills it instead of resuming it. The gate also
// honours a job kill that arrived while the launch was still preparing.
func (p *pwshController) start(ctx context.Context, options winsandbox.SpawnOptions) error {
	options.BeforeResume = func() error {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("cancelled before resume: %w", err)
		}
		if p.job != nil && p.job.stopWasRequested() {
			return fmt.Errorf("killed before resume")
		}
		// The COMMIT: under one lock, either the deadline already won (so this refuses and nothing
		// will run) or the launch wins and records that a resume is now certain. There is no window
		// in between, because both decisions are the same critical section.
		p.mu.Lock()
		if p.deadlineClaimed {
			p.mu.Unlock()
			return fmt.Errorf("the deadline was already reported as a cancelled preparation")
		}
		p.resumeCommitted = true
		p.mu.Unlock()
		return nil
	}
	child, err := p.platform.spawn(options)
	if err != nil {
		return err
	}
	p.mu.Lock()
	p.child = child
	p.state = stateStarted
	// The gate committed, so a deadline claim cannot exist here: the two are mutually exclusive by
	// construction. The assert documents that and would catch a future edit that re-opened the
	// window.
	claimed := p.deadlineClaimed && !p.resumeCommitted
	p.mu.Unlock()
	if claimed {
		p.killAndWait()
		return fmt.Errorf("the deadline was already reported as a cancelled preparation")
	}

	if p.output != nil {
		if closeErr := p.output.CloseWriteEnds(); closeErr != nil {
			p.killAndWait()
			return closeErr
		}
	}
	if p.job != nil {
		started := child
		p.job.attach(func() { _ = started.Kill() })
		if p.job.stopWasRequested() {
			p.killAndWait()
			return fmt.Errorf("killed before resume")
		}
	}
	// Publication and the claim check are one critical section: after this, the deadline sees
	// published, and before it, the gate refused.
	p.mu.Lock()
	if p.deadlineClaimed {
		p.mu.Unlock()
		p.killAndWait()
		return fmt.Errorf("the deadline was already reported as a cancelled preparation")
	}
	p.state = statePublished
	p.mu.Unlock()
	return nil
}

// settle drains the child and the capture exactly once.
func (p *pwshController) settle() (pwshExecution, error) {
	p.settleOnce.Do(func() {
		p.mu.Lock()
		child := p.child
		p.mu.Unlock()
		if child == nil {
			p.settleErr = fmt.Errorf("no process to settle")
			p.settleResult = p.failureExecution()
			return
		}
		exitCode, waitErr := child.Wait()
		closeErr := child.Close()
		var finishErr error
		if p.output != nil {
			finishErr = p.output.Finish()
		}
		p.setState(stateSettled)
		if waitErr != nil {
			p.settleErr = waitErr
			p.settleResult = p.failureExecution()
			return
		}
		if closeErr != nil {
			p.settleErr = closeErr
			p.settleResult = p.failureExecution()
			return
		}
		p.settleResult = p.result(exitCode)
		p.settleResult.captureErr = finishErr
	})
	// Closing must happen OUTSIDE the Once body. A caller that reached the wait while the first
	// caller held the Once would otherwise wait for a channel only that caller could close.
	if p.markSettled() {
		close(p.settled)
	}
	<-p.settled
	return p.settleResult, p.settleErr
}

// markSettled reports whether this call is the one that completes settlement.
//
// The Once guarantees the body ran once; this flag tells exactly one caller to close the
// channel, which is what lets every other waiters proceed.
func (p *pwshController) markSettled() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.settledClosed {
		return false
	}
	p.settledClosed = true
	return true
}

// killAndWait stops the tree and waits, so nothing survives the call.
func (p *pwshController) killAndWait() {
	p.mu.Lock()
	child := p.child
	p.mu.Unlock()
	if child == nil {
		return
	}
	_ = child.Kill()
	if p.output != nil {
		_ = p.output.CloseWriteEnds()
	}
	_, _ = p.settle()
}

// result assembles the settled execution.
func (p *pwshController) result(exitCode int) pwshExecution {
	execution := pwshExecution{
		exitCode:         exitCode,
		processPublished: true,
		outcome:          outcomeSettled,
		verdict:          winsandbox.Verdict{Mode: p.mode, Enforcement: winsandbox.EnforcementPartial},
	}
	if p.output != nil {
		execution.stdout = p.output.stdout.text()
		execution.stderr = p.output.stderr.text()
		execution.stdoutTruncated = p.output.stdout.isTruncated()
		execution.stderrTruncated = p.output.stderr.isTruncated()
		execution.stdoutSpill = p.output.stdout.path()
		execution.stderrSpill = p.output.stderr.path()
		execution.captureErr = errors.Join(p.output.stdout.err(), p.output.stderr.err())
	}
	// Classification reads the TAP, never the job's ring.
	stderrForVerdict := execution.stderr
	if p.stderrTap != nil {
		stderrForVerdict = p.stderrTap.text()
	}
	if p.mode != string(winsandbox.ModeDangerFull) {
		execution.verdict = winsandbox.Classify(p.mode, exitCode, stderrForVerdict)
	}
	return execution
}

// failureExecution reports a run whose process could not be settled.
func (p *pwshController) failureExecution() pwshExecution {
	execution := p.result(0)
	execution.runnerFailed = true
	execution.verdict = winsandbox.Verdict{
		Mode: p.mode, RunnerFailed: true, Enforcement: winsandbox.EnforcementPartial,
	}
	return execution
}

// runForeground executes one command and resolves the deadline against the state.
//
// The whole launch — preparation, spawn, wait — runs in a goroutine so the DEADLINE is honoured
// while preparation is still running. Waiting for preparation to finish before consulting the
// context is what made a slow native ACL setup un-cancellable: the caller stayed blocked long
// past its budget and only then learned the deadline had passed.
//
// Returning early is safe because the launch goroutine is gated: `prepare` refuses to hand back
// options once the context is done, and the before-resume gate refuses to resume a process whose
// caller has already given up. So a slow preparation that finishes after the deadline produces no
// running process.
func (p *pwshController) runForeground(ctx context.Context, timeoutMs int) (pwshExecution, error) {
	// Buffered, so the launch goroutine never blocks on a caller that already returned.
	launched := make(chan pwshLaunchResult, 1)
	// started tells the deadline path whether a process exists, which decides kill vs nothing.
	started := make(chan pwshStartResult, 1)

	go func() {
		options, err := p.platform.prepare(ctx, p, p.workdir)
		if err != nil {
			// The stage, because the three ways a launch can fail here produce different fixes and
			// the same "invalid argument" text. Without it the message named no step at all.
			err = fmt.Errorf("prepare: %w", err)
			started <- pwshStartResult{started: false, err: err}
			execution := p.withoutProcess(err, ctx)
			execution.timeoutMs = timeoutMs
			launched <- pwshLaunchResult{execution: execution, err: err}
			return
		}
		stdout, stderr, captureErr := p.attachCapture()
		if captureErr != nil {
			captureErr = fmt.Errorf("capture: %w", captureErr)
			started <- pwshStartResult{started: false, err: captureErr}
			execution := p.withoutProcess(captureErr, ctx)
			execution.timeoutMs = timeoutMs
			launched <- pwshLaunchResult{execution: execution, err: captureErr}
			return
		}
		options.Stdout = stdout
		options.Stderr = stderr
		if startErr := p.start(ctx, options); startErr != nil {
			startErr = fmt.Errorf("spawn: %w", startErr)
			started <- pwshStartResult{started: false, err: startErr}
			execution := p.withoutProcess(startErr, ctx)
			execution.timeoutMs = timeoutMs
			launched <- pwshLaunchResult{execution: execution, err: startErr}
			return
		}
		started <- pwshStartResult{started: true}
		execution, settleErr := p.settle()
		p.recordJobOutcome(execution, settleErr)
		execution.timeoutMs = timeoutMs
		launched <- pwshLaunchResult{execution: execution, err: settleErr}
	}()

	select {
	case result := <-launched:
		return result.execution, result.err
	case <-ctx.Done():
		// The deadline won the race. What happens next depends on whether a process exists YET,
		// which is not known synchronously — so the answer is taken from the launch goroutine.
		//
		// A preparation still running is NOT waited for: `prepare` and the gate both consult this
		// same context, so it cannot produce a resumed process. The launch goroutine reports back
		// on the buffered channel and is drained here so its capture is released.
		return p.resolveDeadline(ctx, timeoutMs, launched, started)
	}
}

// resolveDeadline decides the outcome when the deadline wins, without blocking on preparation.
func (p *pwshController) resolveDeadline(ctx context.Context, timeoutMs int, launched chan pwshLaunchResult, started chan pwshStartResult) (pwshExecution, error) {
	// ONE committed decision, taken under mu.
	//
	// The two facts are exclusive, and reading them separately was wrong twice over. `started` may
	// already carry a verdict; consuming it and returning before this branch would bypass it, which
	// is how the branch that reports a failed resume became unreachable while a test still passed.
	p.mu.Lock()
	committed := p.resumeCommitted
	if !committed {
		// Claim the verdict: after this the gate refuses to resume, so "no process ran" is true
		// rather than merely true-so-far.
		p.deadlineClaimed = true
	}
	p.mu.Unlock()

	if committed {
		// The launch won, so the command is going to run and this path may NOT report "nothing ran".
		select {
		case outcome := <-started:
			// The committed launch may still FAIL to resume, and that failure is the answer: calling
			// resolveCancellation regardless would discard the real ResumeThread or cleanup error and
			// report a generic cancellation, so the caller would never learn the sandbox broke.
			if !outcome.started {
				result := <-launched
				result.execution.timeoutMs = timeoutMs
				if result.err == nil {
					return result.execution, fmt.Errorf(
						"the committed launch failed without an error: %v", outcome.err)
				}
				return result.execution, result.err
			}
			return p.resolveCancellation(ctx, timeoutMs)
		case result := <-launched:
			result.execution.timeoutMs = timeoutMs
			return result.execution, result.err
		}
	}
	state := p.state

	go func() {
		// Draining is what releases the capture the launch goroutine may have created.
		<-launched
	}()
	if state == statePublished {
		// A process did get published before the deadline was resolved.
		return p.resolveCancellation(ctx, timeoutMs)
	}
	// No process exists and none can now be resumed: the gate will see deadlineClaimed and refuse. That is a REFUSAL and it must be reported as one — returning a nil error here
	// would tell the caller its command succeeded with no output.
	execution := pwshExecution{
		outcome:          outcomeNoProcess,
		timedOut:         ctx.Err() == context.DeadlineExceeded,
		timeoutMs:        timeoutMs,
		verdict:          winsandbox.Verdict{Mode: p.mode, Enforcement: winsandbox.EnforcementPartial},
		processPublished: false,
	}
	return execution, cancellationError(ctx)
}

// cancellationError names why the caller's context ended.
func cancellationError(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return fmt.Errorf("the command was cancelled before it started: the deadline expired during preparation")
		}
		return fmt.Errorf("the command was cancelled before it started: %w", err)
	}
	return nil
}

// pwshLaunchResult and pwshStartResult are what the launch goroutine reports.
type pwshLaunchResult struct {
	execution pwshExecution
	err       error
}

type pwshStartResult struct {
	started bool
	err     error
}

// recordJobOutcome settles the registry entry once, from wherever the run ended.
func (p *pwshController) recordJobOutcome(execution pwshExecution, settleErr error) {
	if p.job == nil || p.job.finished() {
		return
	}
	switch {
	case settleErr != nil:
		p.job.settle("failed", settleErr.Error(), true)
	case execution.outcome == outcomeKilled:
		p.job.settle("killed", "stopped before it finished", true)
	case execution.exitCode != 0:
		p.job.settle("failed", fmt.Sprintf("exit code: %d", execution.exitCode), true)
	default:
		p.job.settle("completed", fmt.Sprintf("exit code: %d", execution.exitCode), true)
	}
}

// resolveCancellation decides what a deadline means AT THIS STATE.
//
// This method is the defect's fix. It promotes only when there is a PUBLISHED process AND a
// registered job: a published process with no job has nowhere to be read from, so promoting it
// would tell the caller to fetch output that no id can reach, while the job's close killed the
// child anyway.
func (p *pwshController) resolveCancellation(ctx context.Context, timeoutMs int) (pwshExecution, error) {
	state := p.currentState()
	// A CALLER ABORT is not a deadline. An abort means the session is going away, so there is
	// nobody left to read a promotion: keeping the child alive would leak a process whose
	// output no one will request, while the job's close kills it anyway.
	deadline := errors.Is(ctx.Err(), context.DeadlineExceeded)
	if state == statePublished && p.job != nil && deadline {
		// The job keeps the child and the capture keeps draining; the settle goroutine still
		// runs and records the outcome when the child finally exits.
		//
		// The write ends stay OPEN here, deliberately. start() already closed the parent's
		// copies, but closing them again from this path would be harmless only if the child
		// held its own duplicates — and the drain must keep reading whatever the child writes
		// AFTER the promotion, which is the entire promise job_output makes.
		// ONE consuming read of the job's ring, which is what seeds this result so that the next
		// job_output continues exactly where it stops.
		//
		// Reading the capture's own tail would look right and be wrong twice: the tail is a
		// separate cursor that the model never advances, so the same bytes would be reported again
		// on the first job_output, and the ring would still hold everything.
		consumed := p.job.read()
		return pwshExecution{
			timedOut:         true,
			processPublished: true,
			outcome:          outcomePromoted,
			timeoutMs:        timeoutMs,
			stdout:           consumed,
			verdict:          winsandbox.Verdict{Mode: p.mode, Enforcement: winsandbox.EnforcementPartial},
		}, nil
	}
	// Everything else is killed and waited for: a deadline before publication, a caller abort,
	// or a published process whose output nobody can read.
	//
	// The reason a resolved launch failed is carried out EXPLICITLY. It used to leak out only
	// through settleResult's side channel, which meant a caller could see an error it had no way to
	// classify — and a resume failure, a cleanup failure and a broken sandbox all looked alike.
	p.killAndWait()
	execution := p.settleResult
	execution.timedOut = ctx.Err() == context.DeadlineExceeded
	execution.timeoutMs = timeoutMs
	if execution.outcome == outcomeSettled {
		execution.outcome = outcomeKilled
	}
	// A kill before publication produced no process at all, and saying "killed" would imply
	// there was one.
	if state == statePreparing || state == stateStarted {
		execution.processPublished = false
	}
	// The settlement's own error is the reason, when it was a failure rather than a kill.
	if p.settleErr != nil && execution.runnerFailed {
		return execution, p.settleErr
	}
	return execution, nil
}

// withoutProcess builds the result of a run that never produced a runnable process.
func (p *pwshController) withoutProcess(err error, ctx context.Context) pwshExecution {
	return pwshExecution{
		outcome:    outcomeNoProcess,
		timedOut:   ctx.Err() == context.DeadlineExceeded,
		captureErr: err,
		verdict:    winsandbox.Verdict{Mode: p.mode, Enforcement: winsandbox.EnforcementPartial},
	}
}

// runBackground starts the child and returns without waiting.
func (p *pwshController) runBackground(workdir string) error {
	ctx := context.Background()
	options, err := p.platform.prepare(ctx, p, workdir)
	if err != nil {
		return err
	}
	stdout, stderr, captureErr := p.attachCapture()
	if captureErr != nil {
		return captureErr
	}
	options.Stdout = stdout
	options.Stderr = stderr
	if err := p.start(ctx, options); err != nil {
		return err
	}
	go func() {
		execution, settleErr := p.settle()
		p.recordJobOutcome(execution, settleErr)
	}()
	return nil
}

// confinedWorkspace resolves the directory this call may write inside.
func (e *ToolExecutor) confinedWorkspace(inv ToolInvocation) (string, error) {
	base, err := e.baseDir(inv)
	if err != nil {
		return "", err
	}
	return filepath.EvalSymlinks(base)
}

// privateTempDir returns this session's private temp directory, creating it on first use.
//
// It is keyed by session AND workspace so two sessions sharing one workspace get DISTINCT temp
// directories: sharing them would let one session write the other's scratch files, which is
// exactly what the separate capability SIDs exist to prevent.
func (e *ToolExecutor) privateTempDir(inv ToolInvocation, workspace string) (string, error) {
	key := inv.SessionID + "\x00" + workspace
	e.tempMu.Lock()
	defer e.tempMu.Unlock()
	if dir, ok := e.tempDirs[key]; ok {
		return dir, nil
	}
	if e.tempDirs == nil {
		e.tempDirs = map[string]string{}
	}
	dir, err := os.MkdirTemp(os.TempDir(), "dsh-pwsh-")
	if err != nil {
		return "", fmt.Errorf("create private temp directory: %w", err)
	}
	if winsandbox.TempRootInsideWorkspace(workspace, dir) {
		_ = os.RemoveAll(dir)
		return "", fmt.Errorf("the private temp directory %s would sit inside the workspace %s", dir, workspace)
	}
	e.tempDirs[key] = dir
	return dir, nil
}

// releasePrivateTempDirs revokes every private temp grant and removes the directories.
//
// The ACL is revoked BEFORE the files are removed, so a failure to delete does not leave a
// directory a capability SID can still write.
func (e *ToolExecutor) releasePrivateTempDirs() {
	e.tempMu.Lock()
	pending := make([]string, 0, len(e.tempDirs))
	for key, dir := range e.tempDirs {
		pending = append(pending, dir)
		delete(e.tempDirs, key)
	}
	e.tempMu.Unlock()
	for _, dir := range pending {
		// The revoke is platform-gated. A host with no ACL backend never granted this
		// directory, so there is nothing to revoke and nothing to report; a real host revokes
		// before removing so a delete failure cannot leave a writable directory.
		_ = revokeTempGrant(dir)
		_ = os.RemoveAll(dir)
	}
}

// pwshProgram resolves this host's PowerShell.
func (e *ToolExecutor) pwshProgram() (string, error) {
	if strings.TrimSpace(e.pwshPath) != "" {
		return e.pwshPath, nil
	}
	resolved := resolvePwshPath("", os.Getenv, "windows", pwshCandidateExists)
	if strings.TrimSpace(resolved) == "" {
		return "", fmt.Errorf("no PowerShell found on this host")
	}
	return resolved, nil
}
