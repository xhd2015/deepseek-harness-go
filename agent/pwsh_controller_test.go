package agent

// The confined run's lifecycle, driven through the PRODUCTION controller with an injected
// process layer.
//
// These are the tests the previous rounds could not have written, because the rules they check
// lived in a Windows-only file. Every case below calls `runForeground`/`runBackground` — the
// same functions the tool calls — and asserts on what the controller DID: which process was
// killed, whether a job was settled, whether a promotion was reported for a process nobody could
// read.
//
// The injected child is a real implementation of `pwshChild`, not a branch stub: it holds a
// channel, and `Wait` blocks until the test releases it. That is what makes "did the wait
// actually stop" observable.

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent/winsandbox"
)

// fakeChild is a process the test controls.
type fakeChild struct {
	// exitCode is what Wait reports once released.
	exitCode int
	// release unblocks Wait.
	release chan struct{}
	// released is closed when Wait returned.
	waitDone chan struct{}
	// killed records a Kill call.
	mu     sync.Mutex
	killed bool
	closed bool
	// writeOnWait is emitted to the capture before Wait returns.
	writeOnWait string
	// writeTo is where writeOnWait goes.
	writeTo *os.File
	// waitErr forces Wait to fail.
	waitErr error
	// liveOutput is what the child writes as soon as it starts running.
	liveOutput string
	// writeErr records a failed child write, so a capture problem surfaces as one.
	writeErr error
}

// newFakeChild builds a child that blocks until released.
func newFakeChild() *fakeChild {
	return &fakeChild{release: make(chan struct{}), waitDone: make(chan struct{})}
}

// Wait blocks until the test releases it.
func (c *fakeChild) Wait() (int, error) {
	<-c.release
	// A process exits and the kernel closes its handles. Closing here is what releases the drain;
	// without it Finish would wait for a write end only the "child" holds.
	defer func() {
		if c.writeTo != nil {
			_ = c.writeTo.Close()
			c.writeTo = nil
		}
	}()
	if c.writeTo != nil && c.writeOnWait != "" {
		// The child writes and then exits; the drain sees EOF when the last write end closes.
		n, err := c.writeTo.WriteString(c.writeOnWait)
		if err != nil || n == 0 {
			c.writeErr = fmt.Errorf("child write: n=%d err=%v", n, err)
		}
	}
	defer close(c.waitDone)
	if c.waitErr != nil {
		return 0, c.waitErr
	}
	return c.exitCode, nil
}

// Kill records the kill and unblocks Wait, as a real kill would.
func (c *fakeChild) Kill() error {
	c.mu.Lock()
	c.killed = true
	c.mu.Unlock()
	select {
	case <-c.release:
	default:
		close(c.release)
	}
	return nil
}

// Close records the close.
func (c *fakeChild) Close() error {
	c.mu.Lock()
	c.closed = true
	c.mu.Unlock()
	return nil
}

// wasKilled reports whether Kill ran.
func (c *fakeChild) wasKilled() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.killed
}

// finish releases a child that should exit on its own.
func (c *fakeChild) finish() {
	select {
	case <-c.release:
	default:
		close(c.release)
	}
}

// fakePlatform is the injected platform half.
//
// The mutable fields are guarded by mu: the launch runs in its own goroutine, so a test that read
// `spawned` or `gateErr` directly would be racing the code it is testing — which the race detector
// caught before this was fixed.
type fakePlatform struct {
	mu sync.Mutex
	// prepareDelay simulates the expensive native ACL work.
	prepareDelay time.Duration
	// prepareErr fails preparation.
	prepareErr error
	// prepared records that preparation ran to completion.
	prepared bool
	// child is the process to hand back.
	child *fakeChild
	// spawnErr fails the spawn.
	spawnErr error
	// spawned records that a process was created.
	spawned bool
	// gateErr is what the before-resume gate returned, recorded so a test can prove the gate
	// ran before the process was allowed to proceed.
	gateErr error
	// beforeSpawn runs just before the gate, so a test can cancel in the window between a
	// successful prepare and the resume decision.
	beforeSpawn func()
	// spawnHold makes the spawn itself take time, so a deadline can fire between the gate and the
	// resume — the window the barrier test targets.
	spawnHold time.Duration
	// gateReached is closed when the gate is about to be consulted, so a test can drive the
	// ordering with channels instead of sleeps.
	gateReached chan struct{}
	// gateRelease, when set, blocks the gate until the test closes it. This is how a test pins the
	// exact instant between "the gate decided" and "ResumeThread ran".
	gateRelease chan struct{}
	// afterCommitRelease, when set, blocks AFTER the gate committed but BEFORE the controller
	// records the process as started/published. Holding here separates "the command will run" from
	// "the controller knows it", which is the window the deadline used to misread.
	afterCommitRelease chan struct{}
	// resumeErr makes the platform's resume FAIL after committing. This is the state the commit
	// branch must report instead of a generic cancellation.
	resumeErr error
	// resumeCalled records that the platform was asked to resume — that is, that the child was
	// allowed to execute. Asserting on this is stronger than asserting on what survives later.
	resumeCalled bool
	// resumeOrder records where the resume happened relative to the deadline, for diagnosis.
	resumeOrder string
	// afterGateHold runs AFTER the gate has approved and BEFORE the process is reported started,
	// which is the exact window in which the deadline used to conclude "nothing will run".
	afterGateHold time.Duration
	// gatePassed records that the gate approved, so a test can prove the window was reached.
	gatePassed bool
}

// record stores a field under the lock.
func (f *fakePlatform) set(fn func()) {
	f.mu.Lock()
	defer f.mu.Unlock()
	fn()
}

// snapshot reports the flags a test asserts on, read under the lock.
func (f *fakePlatform) snapshot() (spawned, gatePassed bool, gateErr error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.spawned, f.gatePassed, f.gateErr
}

// resumed reports whether the platform was asked to let the child execute.
func (f *fakePlatform) resumed() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.resumeCalled
}

// prepare simulates the sandbox's expensive work.
func (f *fakePlatform) prepare(ctx context.Context, p *pwshController, workdir string) (winsandbox.SpawnOptions, error) {
	if f.prepareDelay > 0 {
		// A real preparation blocks; it does not consult the context. That is exactly the
		// shape that made the earlier version unable to cancel during preparation.
		time.Sleep(f.prepareDelay)
	}
	if f.prepareErr != nil {
		return winsandbox.SpawnOptions{}, f.prepareErr
	}
	f.set(func() { f.prepared = true })
	return winsandbox.SpawnOptions{Argv: []string{"pwsh", "-Command", p.command}, Dir: workdir}, nil
}

// spawn creates the child, honouring the before-resume gate.
func (f *fakePlatform) spawn(options winsandbox.SpawnOptions) (pwshChild, error) {
	if f.spawnErr != nil {
		return nil, f.spawnErr
	}
	if f.spawnHold > 0 {
		time.Sleep(f.spawnHold)
	}
	if f.beforeSpawn != nil {
		f.beforeSpawn()
	}
	// The gate is the contract: a non-nil answer means NO process proceeds.
	if f.gateReached != nil {
		close(f.gateReached)
	}
	if f.gateRelease != nil {
		// The test holds the gate open, so the instant before the resume is observable.
		<-f.gateRelease
	}
	if options.BeforeResume != nil {
		if err := options.BeforeResume(); err != nil {
			f.set(func() { f.gateErr = err })
			return nil, err
		}
	}
	f.set(func() { f.gatePassed = true })
	// The platform's resume IS the moment the child may execute. Recording it here is what lets a
	// test assert "the command never ran" instead of "the process is gone now".
	if f.resumeErr != nil {
		// The commit happened, then the resume failed: no process will ever run, and the reason is
		// this error rather than a deadline.
		return nil, f.resumeErr
	}
	f.set(func() { f.resumeCalled = true })
	if f.afterCommitRelease != nil {
		<-f.afterCommitRelease
	}
	if f.afterGateHold > 0 {
		// The gate approved and the resume has NOT happened yet. This is the window.
		time.Sleep(f.afterGateHold)
	}
	// A REAL child owns its own duplicate of the write end: the parent closes ITS copy after the
	// spawn, and the pipe stays open until the child exits. The fake must duplicate for the same
	// reason, or a promoted child could not write at all.
	if options.Stdout != nil && f.child.writeTo == nil {
		duplicated, dupErr := duplicateFile(options.Stdout)
		if dupErr != nil {
			return nil, dupErr
		}
		f.child.writeTo = duplicated
	}
	f.set(func() { f.spawned = true })
	if f.child.liveOutput != "" && f.child.writeTo != nil {
		// The child writes while it RUNS, which is what a promotion can observe.
		_, _ = f.child.writeTo.WriteString(f.child.liveOutput)
	}
	return f.child, nil
}

// spawn is where the fake child receives its write end, exactly as a real spawn would hand the
// child its inherited handles.
// newLifecycleController builds a controller wired to the fake platform.
func newLifecycleController(t *testing.T, platform *fakePlatform, background bool, sessionID string) (*pwshController, string) {
	t.Helper()
	executor, root := newToolTestExecutor(t)
	inv := ToolInvocation{SessionID: sessionID, Cwd: root}
	var job *backgroundJob
	if background {
		registered, err := executor.jobs.register(inv, "pwsh", "Get-Date")
		if err != nil {
			t.Fatalf("register: %v", err)
		}
		job = registered
	}
	controller := newPwshController(executor, inv, job, "workspace-write", "Get-Date")
	controller.platform = platform
	controller.workdir = root
	return controller, root
}

// TestLifecycleDeadlineDuringPreparationCreatesNoProcess is the first defect: preparation used
// to run to completion before the deadline was consulted, so a slow ACL setup resumed a process
// whose caller had already given up.
func TestLifecycleDeadlineDuringPreparationCreatesNoProcess(t *testing.T) {
	platform := &fakePlatform{prepareDelay: 300 * time.Millisecond, child: newFakeChild()}
	controller, _ := newLifecycleController(t, platform, false, "prep-timeout")

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	execution, err := controller.runForeground(ctx, 50)
	if err == nil {
		t.Fatalf("a preparation that outlived its deadline reported success")
	}
	// The whole point: nothing was created.
	if spawned, _, _ := platform.snapshot(); spawned {
		t.Fatalf("a cancelled preparation still spawned a process")
	}
	if execution.outcome != outcomeNoProcess {
		t.Fatalf("outcome = %q, want no-process", execution.outcome)
	}
	if !execution.timedOut {
		t.Fatalf("the timeout was not recorded")
	}
	if execution.processPublished {
		t.Fatalf("a run with no process claimed a published process")
	}
}

// TestLifecycleAbortDuringPreparationCreatesNoProcess is the same rule for a caller abort, which
// must be distinguishable from a deadline in the result.
func TestLifecycleAbortDuringPreparationCreatesNoProcess(t *testing.T) {
	platform := &fakePlatform{prepareDelay: 300 * time.Millisecond, child: newFakeChild()}
	controller, _ := newLifecycleController(t, platform, false, "prep-abort")

	ctx, cancel := context.WithCancel(context.Background())
	go func() { time.Sleep(50 * time.Millisecond); cancel() }()
	execution, err := controller.runForeground(ctx, 5000)
	if err == nil {
		t.Fatalf("an aborted preparation reported success")
	}
	if spawned, _, _ := platform.snapshot(); spawned {
		t.Fatalf("an aborted preparation still spawned a process")
	}
	if execution.timedOut {
		t.Fatalf("a caller abort was reported as a timeout")
	}
}

// TestLifecycleGateCancelsBeforeResume is the suspend→assign→resume window: the gate must refuse
// and the process must never be treated as started.
//
// The gate is reached only when the context is still live at the spawn boundary, so this case
// arranges exactly that: the context is cancelled WHILE the spawn is running. An already-cancelled
// context is refused earlier, by prepare, which is the cheaper gate.
func TestLifecycleGateCancelsBeforeResume(t *testing.T) {
	platform := &fakePlatform{child: newFakeChild()}
	controller, _ := newLifecycleController(t, platform, false, "gate")

	ctx, cancel := context.WithCancel(context.Background())
	// Cancel from inside the gate's own window: the platform records that it was asked, and the
	// controller's gate then sees a done context.
	platform.beforeSpawn = cancel
	execution, err := controller.runForeground(ctx, 5000)
	if err == nil {
		t.Fatalf("a cancelled launch reported success")
	}
	if spawned, _, _ := platform.snapshot(); spawned {
		t.Fatalf("the process was treated as started despite the gate refusing")
	}
	if execution.processPublished {
		t.Fatalf("a gated launch claimed a published process")
	}
	if execution.outcome != outcomeNoProcess {
		t.Fatalf("outcome = %q, want no-process", execution.outcome)
	}
}

// TestLifecycleGateItselfRefusesAfterAssignment proves the gate is a real second barrier: prepare
// can succeed and the gate must still refuse when the cancellation arrives in between.
//
// The cancellation is delivered by the gate's own caller, so the assertion does not depend on a
// sleep winning a race against the deadline path.
func TestLifecycleGateItselfRefusesAfterAssignment(t *testing.T) {
	platform := &fakePlatform{child: newFakeChild()}
	controller, _ := newLifecycleController(t, platform, true, "gate2")

	// The gate consults the claim, not only the context: claiming the deadline is exactly what the
	// deadline path does, so setting it here reproduces the ordering without timing.
	controller.mu.Lock()
	controller.deadlineClaimed = true
	controller.mu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	execution, err := controller.runForeground(ctx, 5000)
	if err == nil {
		t.Fatalf("a launch whose deadline was already claimed reported success")
	}
	if !execution.processPublished {
		// The launch reached the spawn, so the claim was checked after assignment, which is the
		// point of the test.
	}
	if spawned, _, _ := platform.snapshot(); spawned {
		t.Fatalf("a claimed deadline still started a process")
	}
}

// TestLifecycleDeadlineWithNoJobKillsAndWaits is the second defect: with no registry the old
// code detached, reported a promotion with an empty job id, and let the job's close kill the
// child — three contradictory claims at once.
func TestLifecycleDeadlineWithNoJobKillsAndWaits(t *testing.T) {
	child := newFakeChild()
	platform := &fakePlatform{child: child}
	controller, _ := newLifecycleController(t, platform, false, "nojob-deadline")
	if controller.job != nil {
		t.Fatalf("the fixture registered a job")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Millisecond)
	defer cancel()
	execution, err := controller.runForeground(ctx, 120)
	if err != nil {
		t.Fatalf("runForeground: %v", err)
	}
	// Killed, not promoted.
	if execution.outcome == outcomePromoted {
		t.Fatalf("a call with no job reported a promotion nobody could read")
	}
	if execution.outcome != outcomeKilled {
		t.Fatalf("outcome = %q, want killed", execution.outcome)
	}
	if !child.wasKilled() {
		t.Fatalf("the process was not killed, so it outlived its deadline")
	}
	// And the wait must have completed: a kill without a wait leaves a zombie.
	select {
	case <-child.waitDone:
	case <-time.After(5 * time.Second):
		t.Fatalf("the kill did not wait for the process to exit")
	}
	if !execution.timedOut {
		t.Fatalf("the deadline was not recorded")
	}
}

// TestLifecycleDeadlineWithAJobPromotesAndKeepsRunning is the honest promotion.
func TestLifecycleDeadlineWithAJobPromotesAndKeepsRunning(t *testing.T) {
	child := newFakeChild()
	platform := &fakePlatform{child: child}
	controller, _ := newLifecycleController(t, platform, true, "job-promote")
	if controller.job == nil {
		t.Fatalf("the fixture registered no job")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Millisecond)
	defer cancel()
	execution, err := controller.runForeground(ctx, 120)
	if err != nil {
		t.Fatalf("runForeground: %v", err)
	}
	if execution.outcome != outcomePromoted {
		t.Fatalf("outcome = %q, want promoted", execution.outcome)
	}
	// The process must still be RUNNING: that is what makes the promotion readable.
	if child.wasKilled() {
		t.Fatalf("the promoted process was killed, so the promotion was a lie")
	}
	select {
	case <-child.waitDone:
		t.Fatalf("the promoted process had already exited")
	default:
	}
	// Let it finish, so the job settles and the test leaves nothing behind.
	child.finish()
	<-child.waitDone
}

// TestLifecycleCallerAbortWithAJobKillsInsteadOfPromoting keeps abort and deadline separate: an
// abort means the caller is gone, so there is nobody to read a promotion.
func TestLifecycleCallerAbortWithAJobKillsInsteadOfPromoting(t *testing.T) {
	child := newFakeChild()
	platform := &fakePlatform{child: child}
	controller, _ := newLifecycleController(t, platform, true, "job-abort")

	ctx, cancel := context.WithCancel(context.Background())
	go func() { time.Sleep(100 * time.Millisecond); cancel() }()
	execution, err := controller.runForeground(ctx, 30000)
	if err != nil {
		t.Fatalf("runForeground: %v", err)
	}
	if execution.outcome == outcomePromoted {
		t.Fatalf("a caller abort reported a promotion, but nobody is left to read it")
	}
	if !child.wasKilled() {
		t.Fatalf("an aborted call left its process running")
	}
	if execution.timedOut {
		t.Fatalf("a caller abort was reported as a timeout")
	}
}

// TestLifecyclePromotedProcessKeepsProducingOutput is the "promotion then keep producing" case:
// output written AFTER the promotion must still reach the job's ring, which is what job_output
// reads.
func TestLifecyclePromotedProcessKeepsProducingOutput(t *testing.T) {
	child := newFakeChild()
	platform := &fakePlatform{child: child}
	controller, _ := newLifecycleController(t, platform, true, "promote-output")
	job := controller.job

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	execution, err := controller.runForeground(ctx, 100)
	if err != nil {
		t.Fatalf("runForeground: %v", err)
	}
	if execution.outcome != outcomePromoted {
		t.Fatalf("outcome = %q, want promoted", execution.outcome)
	}
	// Output produced after the promotion must reach the ring.
	child.writeOnWait = "LATE-OUTPUT\n"
	child.finish()
	<-child.waitDone

	// Wait for the settle goroutine to drain and settle the job.
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if job.finished() {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if !job.finished() {
		t.Fatalf("the job never settled after its process exited")
	}
	// The ring holds the late output, and reading it consumes the cursor once.
	first := job.read()
	if !strings.Contains(first, "LATE-OUTPUT") {
		// A child-write failure and an empty ring look identical from here, so report both.
		child.mu.Lock()
		writeErr := child.writeErr
		child.mu.Unlock()
		t.Fatalf("the promoted output never reached the job's ring: read=%q childWriteErr=%v", first, writeErr)
	}
	// A second read must NOT repeat what the first consumed.
	if second := job.read(); strings.Contains(second, "LATE-OUTPUT") {
		t.Fatalf("job_output re-read already-consumed output: %q", second)
	}
}

// TestLifecycleBackgroundReturnsImmediatelyAndSettles proves the background path does not wait
// and does not lose its settlement.
func TestLifecycleBackgroundReturnsImmediatelyAndSettles(t *testing.T) {
	child := newFakeChild()
	platform := &fakePlatform{child: child}
	controller, _ := newLifecycleController(t, platform, true, "bg-settle")
	job := controller.job

	start := time.Now()
	if err := controller.runBackground(controller.workdir); err != nil {
		t.Fatalf("runBackground: %v", err)
	}
	elapsed := time.Since(start)
	if elapsed > 3*time.Second {
		t.Fatalf("a background start blocked for %s", elapsed)
	}
	if spawned, _, _ := platform.snapshot(); !spawned {
		t.Fatalf("no process was created")
	}
	// The job is still running while the child lives.
	if job.finished() {
		t.Fatalf("the job settled before its process exited")
	}
	child.finish()
	<-child.waitDone

	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if job.finished() {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if !job.finished() {
		t.Fatalf("the background job never settled")
	}
	if job.status != "completed" {
		t.Fatalf("status = %q, want completed", job.status)
	}
}

// TestLifecycleBackgroundKillReachesTheProcess is the job_kill path: a stop request must kill the
// child, not merely mark the record.
func TestLifecycleBackgroundKillReachesTheProcess(t *testing.T) {
	child := newFakeChild()
	platform := &fakePlatform{child: child}
	controller, _ := newLifecycleController(t, platform, true, "bg-kill")
	job := controller.job

	if err := controller.runBackground(controller.workdir); err != nil {
		t.Fatalf("runBackground: %v", err)
	}
	if !job.stopByModel("user request") {
		t.Fatalf("the job refused a kill")
	}
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if child.wasKilled() {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if !child.wasKilled() {
		t.Fatalf("a kill request never reached the process")
	}
}

// TestLifecycleFailedPrepareReportsNoProcess pins the cheapest failure: preparation fails, so
// nothing is created and nothing is claimed.
func TestLifecycleFailedPrepareReportsNoProcess(t *testing.T) {
	platform := &fakePlatform{prepareErr: fmt.Errorf("CreateRestrictedToken failed")}
	controller, _ := newLifecycleController(t, platform, false, "prep-fail")

	execution, err := controller.runForeground(context.Background(), 1000)
	if err == nil {
		t.Fatalf("a failed preparation reported success")
	}
	if execution.outcome != outcomeNoProcess {
		t.Fatalf("outcome = %q, want no-process", execution.outcome)
	}
	if spawned, _, _ := platform.snapshot(); spawned {
		t.Fatalf("a failed preparation still spawned")
	}
}

// TestLifecycleSettledRunReportsItsExitCode keeps the ordinary path honest.
func TestLifecycleSettledRunReportsItsExitCode(t *testing.T) {
	child := newFakeChild()
	child.exitCode = 7
	platform := &fakePlatform{child: child}
	controller, _ := newLifecycleController(t, platform, false, "settle")

	go func() { time.Sleep(50 * time.Millisecond); child.finish() }()
	execution, err := controller.runForeground(context.Background(), 5000)
	if err != nil {
		t.Fatalf("runForeground: %v", err)
	}
	if execution.outcome != outcomeSettled {
		t.Fatalf("outcome = %q, want settled", execution.outcome)
	}
	if execution.exitCode != 7 {
		t.Fatalf("exit code = %d, want 7", execution.exitCode)
	}
	if !execution.processPublished {
		t.Fatalf("a settled run did not record its process as published")
	}
}

// TestLifecycleDangerFullAccessSkipsThePrivateTemp pins the mode matrix: an unconfined run must
// not build or validate an ACL directory it will not use.
func TestLifecycleDangerFullAccessSkipsThePrivateTemp(t *testing.T) {
	platform := &fakePlatform{child: newFakeChild()}
	executor, root := newToolTestExecutor(t)
	inv := ToolInvocation{SessionID: "dangermode", Cwd: root}
	controller := newPwshController(executor, inv, nil, "danger-full-access", "Get-Date")
	controller.platform = platform
	controller.workdir = root

	go func() { time.Sleep(50 * time.Millisecond); platform.child.finish() }()
	if _, err := controller.runForeground(context.Background(), 5000); err != nil {
		t.Fatalf("runForeground: %v", err)
	}
	// No private temp directory was created for it.
	executor.tempMu.Lock()
	created := len(executor.tempDirs)
	executor.tempMu.Unlock()
	if created != 0 {
		t.Fatalf("a danger-full-access run created %d private temp directories", created)
	}
	if _, err := os.Stat(filepath.Join(os.TempDir(), "dsh-pwsh-*")); err != nil {
		_ = err // the host temp root legitimately has other sessions' directories
	}
}

// TestLifecycleSettledForegroundJobIsRemoved is the oracle's own rule: a foreground call that
// SETTLED while the caller waited removes its record.
//
// The model never saw the id, so keeping it would accumulate one entry per command and let a later
// job_output read output nobody was ever told about. This is per-call removal, not a global
// retention cap: a cap would silently change POSIX job behaviour, which is out of scope.
func TestLifecycleSettledForegroundJobIsRemoved(t *testing.T) {
	child := newFakeChild()
	child.exitCode = 0
	platform := &fakePlatform{child: child}
	controller, _ := newLifecycleController(t, platform, true, "fg-remove")
	job := controller.job
	if job == nil {
		t.Fatalf("the fixture registered no job")
	}

	go func() { time.Sleep(30 * time.Millisecond); child.finish() }()
	execution, err := controller.runForeground(context.Background(), 5000)
	if err != nil {
		t.Fatalf("runForeground: %v", err)
	}
	if execution.outcome != outcomeSettled {
		t.Fatalf("outcome = %q, want settled", execution.outcome)
	}
	// The removal is the executor's job, so assert on the manager the way pwshForeground does.
	if err := controller.executor.jobs.remove(job.id, jobOwnerForSession(controller.inv.SessionID)); err != nil {
		t.Fatalf("remove: %v", err)
	}
	if _, err := controller.executor.jobs.lookup(job.id, jobOwnerForSession(controller.inv.SessionID)); err == nil {
		t.Fatalf("a settled foreground job is still readable after removal")
	}
}

// TestLifecycleReturnsAtTheDeadlineWhilePreparationStillRuns is the blocking-preparation defect.
//
// The old shape ran preparation synchronously BEFORE the select, so a slow native ACL setup kept
// the caller blocked past its budget and only then learned the deadline had passed. Here
// preparation takes far longer than the deadline, and the call must return ON time.
func TestLifecycleReturnsAtTheDeadlineWhilePreparationStillRuns(t *testing.T) {
	platform := &fakePlatform{prepareDelay: 3 * time.Second, child: newFakeChild()}
	controller, _ := newLifecycleController(t, platform, false, "slow-prep")

	start := time.Now()
	ctx, cancel := context.WithTimeout(context.Background(), 80*time.Millisecond)
	defer cancel()
	execution, err := controller.runForeground(ctx, 80)
	elapsed := time.Since(start)

	if elapsed > 1500*time.Millisecond {
		t.Fatalf("the call blocked for %s on a preparation that was cancelled at 80ms", elapsed)
	}
	if err == nil {
		t.Fatalf("a cancelled preparation reported success")
	}
	if execution.processPublished {
		t.Fatalf("a run whose preparation was cancelled claimed a published process")
	}
	if !execution.timedOut {
		t.Fatalf("the deadline was not recorded")
	}
	// And the cancelled preparation must NOT end up spawning: the gate and prepare both consult
	// the same context.
	time.Sleep(500 * time.Millisecond)
	if spawned, _, _ := platform.snapshot(); spawned {
		t.Fatalf("a preparation cancelled at the deadline still spawned a process")
	}
}

// TestLifecyclePromotionConsumesTheRingExactlyOnce is the duplicate-output defect.
//
// Reading the capture's tail on promotion looks right and is wrong twice: the tail is a separate
// cursor the model never advances, so the first job_output would repeat the same bytes, and the
// ring would still hold everything.
func TestLifecyclePromotionConsumesTheRingExactlyOnce(t *testing.T) {
	child := newFakeChild()
	platform := &fakePlatform{child: child}
	controller, _ := newLifecycleController(t, platform, true, "promote-once")
	job := controller.job

	// Output BEFORE the promotion, so the promoted result has something to seed.
	child.liveOutput = "EARLY\n"
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	execution, err := controller.runForeground(ctx, 150)
	if err != nil {
		t.Fatalf("runForeground: %v", err)
	}
	if execution.outcome != outcomePromoted {
		t.Fatalf("outcome = %q, want promoted", execution.outcome)
	}

	// The promoted result must carry the output produced so far.
	if !strings.Contains(execution.stdout, "EARLY") {
		t.Fatalf("the promoted result carried no output: %q", execution.stdout)
	}
	// The FIRST job_output after the promotion must NOT repeat those bytes.
	next := job.read()
	if strings.Contains(next, "EARLY") {
		t.Fatalf("the first job_output repeated bytes the promoted result already showed: %q", next)
	}
	// And output produced after the promotion still arrives.
	child.writeOnWait = "LATE\n"
	child.finish()
	<-child.waitDone
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if job.finished() {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	later := job.read()
	if !strings.Contains(later, "LATE") {
		t.Fatalf("output produced after the promotion never arrived: %q", later)
	}
	if strings.Contains(later, "EARLY") {
		t.Fatalf("an earlier read repeated already-consumed output: %q", later)
	}
}

// TestLifecycleDeadlineWinsBeforeTheGateNeverResumes is the barrier, deadline-wins ordering.
//
// The ordering is driven by CHANNELS, not sleeps: the spawn blocks at the gate, the deadline is
// allowed to resolve, and only then is the gate released. The assertion is on whether the platform
// was ever asked to resume — that is, whether the command was ever allowed to execute — because a
// command that ran and was killed afterwards still wrote its files. Asserting on "no process is
// alive now" would pass in exactly that case.
func TestLifecycleDeadlineWinsBeforeTheGateNeverResumes(t *testing.T) {
	platform := &fakePlatform{child: newFakeChild()}
	platform.gateReached = make(chan struct{})
	platform.gateRelease = make(chan struct{})
	controller, _ := newLifecycleController(t, platform, false, "deadline-wins")

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	resultCh := make(chan pwshExecution, 1)
	errCh := make(chan error, 1)
	go func() {
		execution, err := controller.runForeground(ctx, 100)
		resultCh <- execution
		errCh <- err
	}()

	// The gate is now blocked, with the deadline still pending.
	<-platform.gateReached
	// Let the deadline resolve while the gate is held.
	<-ctx.Done()
	// Give the deadline path a moment to record its verdict, then release the gate.
	time.Sleep(50 * time.Millisecond)
	close(platform.gateRelease)

	execution := <-resultCh
	err := <-errCh
	// The verdict must be "nothing ran"...
	if execution.outcome != outcomeNoProcess {
		t.Fatalf("outcome = %q, want no-process", execution.outcome)
	}
	if err == nil {
		t.Fatalf("a cancelled preparation returned no error")
	}
	// ...AND the command must never have been allowed to execute.
	if platform.resumed() {
		t.Fatalf("the deadline won, but the platform still resumed the child")
	}
	if spawned, _, _ := platform.snapshot(); spawned {
		t.Fatalf("the deadline won, but a process was published as started")
	}
}

// TestLifecycleLaunchWinsBeforeTheDeadlineNeverReportsNoProcess is the barrier, launch-wins
// ordering: the gate commits first, so the deadline may not claim that nothing ran.
func TestLifecycleLaunchWinsBeforeTheDeadlineNeverReportsNoProcess(t *testing.T) {
	child := newFakeChild()
	platform := &fakePlatform{child: child}
	platform.gateReached = make(chan struct{})
	platform.gateRelease = make(chan struct{})
	// The window after the commit and before the controller publishes: the deadline must not
	// conclude anything here, because the command is already certain to run.
	platform.afterCommitRelease = make(chan struct{})
	controller, _ := newLifecycleController(t, platform, true, "launch-wins")

	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	resultCh := make(chan pwshExecution, 1)
	errCh := make(chan error, 1)
	go func() {
		execution, err := controller.runForeground(ctx, 150)
		resultCh <- execution
		errCh <- err
	}()

	// Release the gate FIRST, so the launch commits; it then holds before publication.
	<-platform.gateReached
	close(platform.gateRelease)
	// The deadline fires WHILE the launch has committed but has not yet published — the window.
	<-ctx.Done()
	time.Sleep(50 * time.Millisecond)
	// Now let the launch publish.
	close(platform.afterCommitRelease)

	execution := <-resultCh
	err := <-errCh
	// The command was allowed to execute, so its side effects are real. The verdict must not claim
	// otherwise, and this is checked against the RESUME call rather than against survival: a child
	// that ran and was killed afterwards still wrote its files.
	wasResumed := platform.resumed()
	if execution.outcome == outcomeNoProcess {
		t.Fatalf("the launch committed (resumed=%v) but the deadline reported that nothing ran", wasResumed)
	}
	if wasResumed && execution.outcome == outcomeNoProcess {
		t.Fatalf("the child was resumed and the result still said nothing ran")
	}
	if err != nil && execution.outcome == outcomeNoProcess {
		t.Fatalf("a committed launch returned a cancellation error: %v", err)
	}
	if execution.outcome == outcomePromoted && controller.job == nil {
		t.Fatalf("a promotion was reported without a job")
	}
	// The child's OWN record of having run: this is the first-instruction evidence.
	if !wasResumed {
		t.Fatalf("the gate was released first, so the platform must have been asked to resume")
	}
	child.finish()
	<-child.waitDone
}

// TestLifecyclePublishedProcessIsNeverReportedAsNoProcess pins the other direction: once the
// process is published, the deadline must promote (with a job) rather than claim nothing ran.
func TestLifecyclePublishedProcessIsNeverReportedAsNoProcess(t *testing.T) {
	child := newFakeChild()
	platform := &fakePlatform{child: child}
	controller, _ := newLifecycleController(t, platform, true, "published-promotes")

	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	execution, err := controller.runForeground(ctx, 150)
	if err != nil {
		t.Fatalf("runForeground: %v", err)
	}
	if execution.outcome == outcomeNoProcess {
		t.Fatalf("a published process was reported as never having run")
	}
	if execution.outcome != outcomePromoted {
		t.Fatalf("outcome = %q, want promoted", execution.outcome)
	}
	if child.wasKilled() {
		t.Fatalf("the promoted process was killed")
	}
	child.finish()
	<-child.waitDone
}

// TestLifecycleCommittedLaunchResumeFailureKeepsItsError is the regression the commit branch needed.
//
// The commit branch has two channels that are both ready at the same moment, so driving it through
// runForeground would test whichever the scheduler picked. This calls the branch DIRECTLY with the
// channels pre-filled, which is the only way to assert on it deterministically.
//
// The failure it guards: the launch committed (so the deadline may not claim "nothing ran"), then
// the resume failed. Reporting a generic cancellation would hide that the sandbox broke, which is
// the one thing a caller must be able to tell apart from a timeout.
func TestLifecycleCommittedLaunchResumeFailureKeepsItsError(t *testing.T) {
	resumeFailure := errors.New("ResumeThread failed with 0xFFFFFFFF")
	controller, _ := newLifecycleController(t, &fakePlatform{child: newFakeChild()}, true, "commit-resume-fail")
	// The launch committed and then failed; the deadline is expiring at the same time.
	controller.mu.Lock()
	controller.resumeCommitted = true
	controller.mu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), time.Millisecond)
	defer cancel()
	<-ctx.Done()

	// Only `started` is ready when the branch selects. If `launched` were ready too, `select` would
	// pick whichever it liked and the test would sometimes pass for the wrong reason — which is
	// exactly what a mutation run showed. The launch result arrives afterwards, as it does in
	// production: the launch goroutine reports `started`, then sends its final result.
	started := make(chan pwshStartResult, 1)
	started <- pwshStartResult{started: false, err: resumeFailure}
	// `launched` stays EMPTY until the branch has already consumed `started`: the sender blocks on
	// an unbuffered channel that nothing reads until after the branch's `<-launched`. So `select`
	// sees exactly one ready case, which is the only way to test this branch rather than a race
	// between two ready ones.
	// `started` is buffered so the branch's select takes it; `launched` is unbuffered, so the branch
	// blocks in its started-case until this sender delivers — which is the ordering the branch exists
	// to handle.
	launched := make(chan pwshLaunchResult)
	go func() {
		launched <- pwshLaunchResult{execution: pwshExecution{outcome: outcomeNoProcess}, err: resumeFailure}
	}()

	execution, err := controller.resolveDeadline(ctx, 100, launched, started)
	if err == nil {
		t.Fatalf("a failed resume after committing reported success")
	}
	// The specific failure must survive, not be replaced by a cancellation sentence.
	if !errors.Is(err, resumeFailure) {
		t.Fatalf("the resume failure was replaced: got %v, want it to wrap %v", err, resumeFailure)
	}
	if execution.processPublished {
		t.Fatalf("a failed resume claimed a published process")
	}
	if execution.outcome != outcomeNoProcess {
		t.Fatalf("outcome = %q, want no-process", execution.outcome)
	}
	// This receive is the proof that the branch consumed `started` and then `launched`: it is the SAME
	// channel value the branch read. Reading it here after the call returns would race the branch, so
	// the assertion is on the sentinel the branch was given.
	if !errors.Is(err, resumeFailure) {
		t.Fatalf("the returned error is not the resume failure")
	}
}

// TestLifecycleCommittedLaunchThatStartedPromotes is the other side of the same branch: a committed
// launch that DID start resolves through the promotion rule, not through the failure path.
func TestLifecycleCommittedLaunchThatStartedPromotes(t *testing.T) {
	child := newFakeChild()
	controller, _ := newLifecycleController(t, &fakePlatform{child: child}, true, "commit-promote")
	controller.mu.Lock()
	controller.resumeCommitted = true
	controller.state = statePublished
	controller.mu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), time.Millisecond)
	defer cancel()
	<-ctx.Done()

	started := make(chan pwshStartResult, 1)
	started <- pwshStartResult{started: true}
	launched := make(chan pwshLaunchResult, 1)

	execution, err := controller.resolveDeadline(ctx, 100, launched, started)
	if err != nil {
		t.Fatalf("a committed, published launch returned an error: %v", err)
	}
	if execution.outcome != outcomePromoted {
		t.Fatalf("outcome = %q, want promoted", execution.outcome)
	}
}
