//go:build windows

package winsandbox

// The confined spawn: create the process suspended under the restricted token, put
// it in a kill-on-close job, resume it, and hand back the running child.
//
// The order is not negotiable. A process created with CREATE_SUSPENDED runs no
// instruction until its thread is resumed, so the two failure points between
// creation and resume are safe places to abandon a launch: nothing can have
// happened yet. Creating it RESUMED and then assigning it to the job would leave a
// window in which the child runs unowned, and that window is what a process tree
// escapes through.
//
// The call is CreateProcessAsUserW rather than syscall.StartProcess because the
// suspended launch needs the initial THREAD handle: ResumeThread operates on it,
// and StartProcess does not expose it.

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"unicode/utf16"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Wait waits for the child and returns its exit code.
func (c *Child) Wait() (int, error) {
	if c == nil || c.Process == nil {
		return 0, fmt.Errorf("winsandbox: no process to wait for")
	}
	state, err := c.Process.Wait()
	if err != nil {
		return 0, err
	}
	code := state.ExitCode()
	if code < 0 {
		return 0, fmt.Errorf("winsandbox: the process was terminated without an exit code")
	}
	return code, nil
}

// Kill terminates the whole tree through the job.
//
// TerminateJobObject reaches grandchildren; a TerminateProcess on the direct child
// would leave anything it started running.
func (c *Child) Kill() error {
	if c == nil {
		return nil
	}
	// The lock is held ACROSS the call, not just across the field read. A handle read and then used
	// outside the lock is a snapshot: Close could release it in between, and TerminateJobObject
	// would run against a closed or reused handle.
	called, err := c.withJob(func(job Handle) error {
		if err := windows.TerminateJobObject(windows.Handle(job), 1); err != nil {
			return fmt.Errorf("TerminateJobObject: %w", err)
		}
		return nil
	})
	if err != nil {
		return err
	}
	if called {
		return nil
	}
	if c.Process != nil {
		return c.Process.Kill()
	}
	return nil
}

// Close releases the job and the token. Closing a kill-on-close job kills whatever
// is still in it, which is the intended outcome for an abandoned child.
func (c *Child) Close() error {
	if c == nil {
		return nil
	}
	// Single-shot ownership: whoever closes first releases the handles, and a second Close is a
	// no-op rather than a double close of a live kernel handle.
	job, token, owner := c.markClosed()
	if !owner {
		return nil
	}
	var failures []error
	if job != 0 {
		if err := windows.CloseHandle(windows.Handle(job)); err != nil {
			failures = append(failures, fmt.Errorf("CloseHandle(job): %w", err))
		}
	}
	if token != 0 {
		if err := windows.Token(token).Close(); err != nil {
			failures = append(failures, fmt.Errorf("close token: %w", err))
		}
	}
	return errors.Join(failures...)
}

// createdProcess is what the create step returns before assignment.
type createdProcess struct {
	pid     int
	process windows.Handle
	thread  windows.Handle
}

// spawner is the injectable surface, so the orchestration can be tested by
// observing call order and cleanup without a Windows host.
type spawner struct {
	// prepare builds the restricted token.
	prepare func(options SpawnOptions) (windows.Token, error)
	// createJob creates a kill-on-close job.
	createJob func() (windows.Handle, error)
	// createProcess creates the suspended child.
	createProcess func(options SpawnOptions, token windows.Token) (createdProcess, error)
	// assign puts the process in the job.
	assign func(job, process windows.Handle) error
	// resume resumes the child's initial thread.
	resume func(thread windows.Handle) (uint32, error)
}

// spawn runs the confined launch and either returns a running child or releases
// everything the failed step required.
func spawn(step spawner, options SpawnOptions) (*Child, error) {
	token, err := step.prepare(options)
	if err != nil {
		return nil, err
	}
	// Unconfined still gets a Job Object: the process TREE must stay killable even when no
	// token restricts it, or a command that spawns children leaks them past its deadline.
	// What danger-full-access gives up is the restricted token and the grants — not the
	// ownership of the tree. The token step above already returned without touching the ACL
	// backend, so this path cannot be blocked by a sandbox that failed to prepare.
	if options.Mode == ModeDangerFull {
		return spawnUnconfined(step, options)
	}
	job, err := step.createJob()
	if err != nil {
		_ = token.Close()
		return nil, fmt.Errorf("create job: %w", err)
	}
	created, err := step.createProcess(options, token)
	if err != nil {
		cleanupErr := applyLaunchFailure(planLaunchFailure(StepCreate, false, false), job, created, token)
		// Each step is named: ERROR_INVALID_PARAMETER is returned by several of them and names none,
		// so a report saying only "invalid argument" cannot be acted on.
		return nil, errors.Join(fmt.Errorf("create process: %w", err), cleanupErr)
	}
	if err := step.assign(job, created.process); err != nil {
		cleanupErr := applyLaunchFailure(planLaunchFailure(StepAssign, true, false), job, created, token)
		return nil, errors.Join(fmt.Errorf("assign to job: %w", err), cleanupErr)
	}
	// The last gate before a single instruction runs. A cancellation that arrived during
	// preparation — which for a confined launch includes the ACL work — lands here.
	//
	// The refusal is planned as IN JOB, because assignment already succeeded: the job owns the
	// suspended process, so closing it reaps the tree. Planning it as out-of-job leaked both the
	// suspended process and the job handle, and because the process is suspended it never ran
	// and nothing ever noticed.
	if options.BeforeResume != nil {
		if gateErr := options.BeforeResume(); gateErr != nil {
			cleanupErr := abandonInJob(created, job, token)
			return nil, errors.Join(fmt.Errorf("before resume: %w", gateErr), cleanupErr)
		}
	}
	previous, err := step.resume(created.thread)
	if err == nil && !resumeSucceeded(previous) {
		// The sentinel is a failure even when the call reported none.
		err = fmt.Errorf("ResumeThread failed with %#x", previous)
	} else if err != nil {
		err = fmt.Errorf("resume thread: %w", err)
	}
	if err != nil {
		cleanupErr := applyLaunchFailure(planLaunchFailure(StepResume, true, true), job, created, token)
		return nil, errors.Join(err, cleanupErr)
	}
	// The child owns its stdio now, and the thread handle is spent.
	_ = windows.CloseHandle(created.thread)
	process, err := os.FindProcess(created.pid)
	if err != nil {
		_ = windows.CloseHandle(created.process)
		_ = windows.CloseHandle(job)
		_ = token.Close()
		return nil, fmt.Errorf("FindProcess(%d): %w", created.pid, err)
	}
	// The PROCESS handle from CreateProcess is ours, and os.FindProcess on Windows opens a
	// separate one. Keeping both leaks a kernel handle per command, which on a long session
	// is a resource exhaustion rather than a cosmetic leak: close the original now, since
	// the Child's Wait goes through os.Process.
	_ = windows.CloseHandle(created.process)
	child := &Child{Process: process}
	child.setJob(Handle(job))
	child.setToken(Handle(token))
	return child, nil
}

// abandonInJob releases a launch whose process was assigned but never resumed.
//
// The report must be TRUE about what was observed, so this returns an error whenever it cannot
// prove the process is gone. Returning success while a suspended process still existed is the kind
// of failure that never surfaces: the process never runs, so nothing downstream notices.
//
// Order, and each step is load-bearing:
//
//  1. TERMINATE THE TREE through the job. The job owns every descendant, so this is the only call
//     that reaches grandchildren. It goes FIRST — waiting before terminating would make the wait
//     sit out its full timeout on a process nobody asked to stop.
//  2. WAIT on the ORIGINAL process handle and CHECK the answer. WAIT_OBJECT_0 is the only
//     acceptable result; WAIT_TIMEOUT means it is still alive and WAIT_FAILED means the wait
//     itself broke. Both are failures, not "probably fine".
//  3. RELEASE the thread, process, job and token handles.
func abandonInJob(created createdProcess, job windows.Handle, token windows.Token) error {
	var failures []error
	// Step 1: the tree, first.
	if job != 0 {
		if err := windows.TerminateJobObject(job, 1); err != nil {
			failures = append(failures, fmt.Errorf("TerminateJobObject: %w", err))
		}
	} else if created.process != 0 {
		// No job: the direct process is all there is.
		if err := windows.TerminateProcess(created.process, 1); err != nil {
			failures = append(failures, fmt.Errorf("TerminateProcess: %w", err))
		}
	}
	// Step 2: wait on the original handle, and verify.
	if created.process != 0 {
		if err := waitForExitObserved(created.process, abandonTimeoutMs); err != nil {
			failures = append(failures, err)
		}
	}
	// Step 3: release.
	if created.thread != 0 {
		if err := windows.CloseHandle(created.thread); err != nil {
			failures = append(failures, fmt.Errorf("CloseHandle(thread): %w", err))
		}
	}
	if created.process != 0 {
		if err := windows.CloseHandle(created.process); err != nil {
			failures = append(failures, fmt.Errorf("CloseHandle(process): %w", err))
		}
	}
	if job != 0 {
		if err := windows.CloseHandle(job); err != nil {
			failures = append(failures, fmt.Errorf("CloseHandle(job): %w", err))
		}
	}
	if token != 0 {
		if err := token.Close(); err != nil {
			failures = append(failures, fmt.Errorf("close token: %w", err))
		}
	}
	return errors.Join(failures...)
}

// abandonTimeoutMs bounds how long a cleanup waits for an exit it asked for.
const abandonTimeoutMs = 10000

// waitForExitObserved waits on a process handle and reports whether the exit was OBSERVED.
//
// The three outcomes are distinct on purpose. A timeout means the process outlived the termination
// request, which is a cleanup failure the caller must hear about; returning nil there would claim a
// reclamation that did not happen.
func waitForExitObserved(handle windows.Handle, timeoutMs uint32) error {
	event, err := windows.WaitForSingleObject(handle, timeoutMs)
	if err != nil {
		return fmt.Errorf("WaitForSingleObject: %w", err)
	}
	switch event {
	case windows.WAIT_OBJECT_0:
		return nil
	case uint32(windows.WAIT_TIMEOUT):
		return fmt.Errorf("the process did not exit within %dms after termination", timeoutMs)
	default:
		return fmt.Errorf("WaitForSingleObject returned %#x, which does not prove the process exited", event)
	}
}

// applyLaunchFailure performs exactly the cleanup one failed step requires, and reports any part
// that could not be verified.
func applyLaunchFailure(failure LaunchFailure, job windows.Handle, created createdProcess, token windows.Token) error {
	cleanup := failure.Cleanup
	var failures []error
	// A step that got as far as the job terminates the TREE first: the job is the owner, and
	// waiting before terminating would spend the whole timeout waiting for a process nobody asked
	// to stop.
	if cleanup.TerminateProcess && created.process != 0 {
		if err := windows.TerminateProcess(created.process, 1); err != nil {
			failures = append(failures, fmt.Errorf("TerminateProcess: %w", err))
		}
	}
	if cleanup.TerminateTree && job != 0 {
		if err := windows.TerminateJobObject(job, 1); err != nil {
			failures = append(failures, fmt.Errorf("TerminateJobObject: %w", err))
		}
	}
	// The wait comes AFTER the termination and BEFORE the handle closes, because the handle is what
	// observes the exit.
	if cleanup.WaitForExit && created.process != 0 {
		if err := waitForExitObserved(created.process, abandonTimeoutMs); err != nil {
			failures = append(failures, err)
		}
	}
	if cleanup.CloseThread && created.thread != 0 {
		if err := windows.CloseHandle(created.thread); err != nil {
			failures = append(failures, fmt.Errorf("CloseHandle(thread): %w", err))
		}
	}
	if cleanup.CloseProcess && created.process != 0 {
		if err := windows.CloseHandle(created.process); err != nil {
			failures = append(failures, fmt.Errorf("CloseHandle(process): %w", err))
		}
	}
	if cleanup.CloseJob && job != 0 {
		if err := windows.CloseHandle(job); err != nil {
			failures = append(failures, fmt.Errorf("CloseHandle(job): %w", err))
		}
	}
	if cleanup.CloseToken && token != 0 {
		if err := token.Close(); err != nil {
			failures = append(failures, fmt.Errorf("close token: %w", err))
		}
	}
	return errors.Join(failures...)
}

// Spawn runs one confined command through the real Win32 implementation.
//
// There is no unconfined fallback: every failure returns an error, and the caller
// reports it as a broken sandbox rather than running the command another way.
func Spawn(options SpawnOptions) (*Child, error) {
	return spawn(nativeSpawner(), options)
}

// nativeSpawner is the real Win32 implementation.
func nativeSpawner() spawner {
	return spawner{
		prepare:       nativePrepare,
		createJob:     nativeCreateJob,
		createProcess: nativeCreateProcess,
		assign:        nativeAssign,
		resume:        nativeResume,
	}
}

// nativePrepare builds the restricted token and applies both grants.
//
// danger-full-access returns a zero token without touching anything: the child then
// runs with the harness's own authority, which is exactly what that mode means. The
// two roots are required only for a confined mode, so an unconfined call passes
// neither.
func nativePrepare(options SpawnOptions) (windows.Token, error) {
	if options.Mode == ModeDangerFull {
		return 0, nil
	}
	workspaceRoot, err := canonicalPath(options.WorkspaceRoot)
	if err != nil {
		return 0, fmt.Errorf("resolve workspace: %w", err)
	}
	tempRoot, err := canonicalPath(options.TempDir)
	if err != nil {
		return 0, fmt.Errorf("resolve temp dir: %w", err)
	}
	// A private temp inside the workspace would inherit the workspace grant, so the
	// two capabilities would stop being distinct.
	if TempRootInsideWorkspace(workspaceRoot, tempRoot) {
		return 0, fmt.Errorf("the private temp directory %s must be outside the workspace %s",
			tempRoot, workspaceRoot)
	}
	current, err := currentProcessToken()
	if err != nil {
		return 0, err
	}
	defer current.Close()
	logon, err := logonSid(current)
	if err != nil {
		return 0, err
	}
	workspaceSid, err := sidFromString(WorkspaceWriteSid(workspaceRoot))
	if err != nil {
		return 0, err
	}
	tempSid, err := sidFromString(TempWriteSid(tempRoot))
	if err != nil {
		return 0, err
	}
	world, err := windows.CreateWellKnownSid(winWorldSid)
	if err != nil {
		return 0, fmt.Errorf("create Everyone SID: %w", err)
	}
	// read-only carries no capability SID, so a standing workspace ACE from an
	// earlier workspace-write period stays inert.
	restricting := []*windows.SID{logon, world}
	if options.Mode == ModeWorkspaceWrite {
		restricting = append(restricting, workspaceSid, tempSid)
		// Grant before spawn, so the child never runs against an ungranted root. The
		// workspace ACE is standing (the reuse cache); the temp ACE is revocable.
		if _, err := grantWrite(workspaceRoot, workspaceSid, true); err != nil {
			return 0, err
		}
		if _, err := grantWrite(tempRoot, tempSid, false); err != nil {
			return 0, err
		}
	}
	restricted, err := restrictedToken(current, restricting)
	if err != nil {
		return 0, err
	}
	// The default DACL edit is what lets the child create its own pipes and files;
	// without it a piped-stdio grandchild spawn surfaces as EPERM.
	defaultGrant := world
	if options.Mode == ModeWorkspaceWrite {
		defaultGrant = workspaceSid
	}
	if err := grantTokenDefaultDacl(restricted, defaultGrant); err != nil {
		_ = restricted.Close()
		return 0, err
	}
	if err := lowerToLowIntegrity(restricted); err != nil {
		_ = restricted.Close()
		return 0, err
	}
	return restricted, nil
}

// nativeCreateJob creates a kill-on-close job.
func nativeCreateJob() (windows.Handle, error) {
	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return 0, fmt.Errorf("CreateJobObject: %w", err)
	}
	if err := setKillOnClose(job); err != nil {
		_ = windows.CloseHandle(job)
		return 0, err
	}
	return job, nil
}

// childEnvironment is the environment the child actually receives.
//
// For workspace-write the child's TMP and TEMP are REWRITTEN to the private temp
// directory it was granted. Granting the directory without pointing the child at it
// would leave every temp write aimed at the ambient root, where it is denied — the
// child would look broken rather than confined. read-only leaves TMP/TEMP alone:
// writes there are denied anyway, and rewriting them would imply a grant that does
// not exist.
func childEnvironment(options SpawnOptions) []string {
	if options.Mode != ModeWorkspaceWrite {
		return options.Env
	}
	env := make([]string, 0, len(options.Env)+2)
	for _, entry := range options.Env {
		key, _, ok := strings.Cut(entry, "=")
		if ok {
			upper := toLower(key)
			// A caller's own TMP/TEMP is replaced, not duplicated.
			if upper == "tmp" || upper == "temp" {
				continue
			}
		}
		env = append(env, entry)
	}
	env = append(env, "TMP="+options.TempDir, "TEMP="+options.TempDir)
	return env
}

// nativeCreateProcess creates the suspended child under the restricted token with
// the caller's stdio.
func nativeCreateProcess(options SpawnOptions, token windows.Token) (createdProcess, error) {
	if len(options.Argv) == 0 {
		return createdProcess{}, fmt.Errorf("no command to spawn")
	}
	commandLine, err := utf16FromString(quoteCommandLine(options.Argv))
	if err != nil {
		return createdProcess{}, fmt.Errorf("encode command line: %w", err)
	}
	envBlock, err := environmentBlock(childEnvironment(options))
	if err != nil {
		return createdProcess{}, fmt.Errorf("encode environment (%d entries): %w", len(options.Env), err)
	}
	dir, err := utf16FromString(options.Dir)
	if err != nil {
		return createdProcess{}, fmt.Errorf("encode directory %q: %w", options.Dir, err)
	}
	// stdio handles must be inheritable for STARTF_USESTDHANDLES to carry them, so
	// they are marked temporarily and restored afterwards.
	restore, stdio, err := inheritableStdio(options)
	if err != nil {
		return createdProcess{}, fmt.Errorf("inheritable stdio: %w", err)
	}
	defer restore()

	startup := windows.StartupInfo{
		Flags:      windows.STARTF_USESTDHANDLES,
		StdInput:   stdio[0],
		StdOutput:  stdio[1],
		StdErr:     stdio[2],
		ShowWindow: windows.SW_HIDE,
	}
	startup.Cb = uint32(unsafe.Sizeof(startup))
	var info windows.ProcessInformation
	if err := windows.CreateProcessAsUser(
		token,
		nil,
		commandLine,
		nil, nil,
		true,
		// CREATE_SUSPENDED is what makes the assignment gap harmless;
		// CREATE_UNICODE_ENVIRONMENT is required for the wide env block.
		windows.CREATE_SUSPENDED|windows.CREATE_UNICODE_ENVIRONMENT,
		envBlock,
		dir,
		&startup,
		&info,
	); err != nil {
		// The parameters, not just the call. ERROR_INVALID_PARAMETER names neither the argument nor
		// the reason, and every one of these is a candidate: an empty working directory, an
		// environment block Windows will not accept, or a stdio handle the restricted token cannot
		// inherit. The values make the report answerable without another Windows round trip.
		return createdProcess{}, fmt.Errorf(
			"CreateProcessAsUser: %w (dir=%q envEntries=%d envBlockWords=%d stdio=[%v %v %v] commandLineWords=%d)",
			err, options.Dir, len(options.Env), utf16Length(envBlock),
			startup.StdInput, startup.StdOutput, startup.StdErr, utf16Length(commandLine))
	}
	return createdProcess{
		pid:     int(info.ProcessId),
		process: info.Process,
		thread:  info.Thread,
	}, nil
}

// inheritableStdio duplicates the caller's stdio into inheritable handles and
// returns the restore function that puts the originals back.
func inheritableStdio(options SpawnOptions) (func(), [3]windows.Handle, error) {
	var handles [3]windows.Handle
	var restores []func()
	fail := func(err error) (func(), [3]windows.Handle, error) {
		for _, restore := range restores {
			restore()
		}
		return func() {}, handles, err
	}
	sources := []*os.File{options.Stdin, options.Stdout, options.Stderr}
	for index, file := range sources {
		if file == nil {
			continue
		}
		handle := windows.Handle(file.Fd())
		// Mark inheritable. The previous flag cannot be read back through x/sys, so
		// the restore clears inheritability rather than guessing: the harness's own
		// stdio is opened non-inheritable, and leaving it inheritable would leak a
		// handle into every later child.
		if err := windows.SetHandleInformation(handle, windows.HANDLE_FLAG_INHERIT, windows.HANDLE_FLAG_INHERIT); err != nil {
			return fail(fmt.Errorf("SetHandleInformation(inherit): %w", err))
		}
		restoring := handle
		restores = append(restores, func() {
			_ = windows.SetHandleInformation(restoring, windows.HANDLE_FLAG_INHERIT, 0)
		})
		handles[index] = handle
	}
	return func() {
		for _, restore := range restores {
			restore()
		}
	}, handles, nil
}

// quoteCommandLine renders argv as one Windows command line.
func quoteCommandLine(argv []string) string {
	quoted := make([]string, 0, len(argv))
	for _, arg := range argv {
		quoted = append(quoted, syscall.EscapeArg(arg))
	}
	return strings.Join(quoted, " ")
}

// utf16FromString renders one Go string as a NUL-terminated UTF-16 buffer.
func utf16FromString(text string) (*uint16, error) {
	pointer, err := windows.UTF16PtrFromString(text)
	if err != nil {
		return nil, err
	}
	return pointer, nil
}

// environmentBlock builds the sorted, double-NUL-terminated UTF-16 block
// CREATE_UNICODE_ENVIRONMENT expects.
//
// It encodes the block ITSELF instead of going through windows.UTF16PtrFromString, because that
// function REJECTS an embedded NUL — which is exactly what an environment block is made of. Every
// confined launch failed here with "encode environment: invalid argument", so pwsh never ran a single
// command on Windows: the restricted token was built, the job was created, and the process was never
// started.
func environmentBlock(env []string) (*uint16, error) {
	sorted := append([]string(nil), env...)
	// Windows expects the entries sorted by name, case-insensitively.
	sortStringsFold(sorted)
	for _, entry := range sorted {
		// An entry is NAME=VALUE; a NUL inside one would split it into two.
		if strings.ContainsRune(entry, 0) {
			return nil, fmt.Errorf("environment entry %q contains a NUL", entry)
		}
	}
	joined := strings.Join(sorted, "\x00") + "\x00\x00"
	encoded := utf16.Encode([]rune(joined))
	if len(encoded) == 0 || encoded[len(encoded)-1] != 0 {
		encoded = append(encoded, 0)
	}
	return &encoded[0], nil
}

// nativeAssign puts the process in the job.
func nativeAssign(job, process windows.Handle) error {
	if err := windows.AssignProcessToJobObject(job, process); err != nil {
		return fmt.Errorf("AssignProcessToJobObject: %w", err)
	}
	return nil
}

// nativeResume resumes the child's initial thread.
//
// ResumeThread returns the thread's PREVIOUS suspend count, so only 0xFFFFFFFF is
// failure. A count above 1 means the thread had been suspended more than once; it
// does NOT prove the thread is now running, so a caller that needs that fact
// observes the child rather than trusting the count.
func nativeResume(thread windows.Handle) (uint32, error) {
	previous, err := windows.ResumeThread(thread)
	if err != nil {
		return 0, fmt.Errorf("ResumeThread: %w", err)
	}
	return previous, nil
}

// currentProcessToken opens the current process token with the rights a restricted
// duplicate needs.
func currentProcessToken() (windows.Token, error) {
	process, err := windows.GetCurrentProcess()
	if err != nil {
		return 0, fmt.Errorf("GetCurrentProcess: %w", err)
	}
	var token windows.Token
	if err := windows.OpenProcessToken(process,
		tokenQuery|tokenDuplicate|tokenAdjustDefault|tokenAssignPrimary, &token); err != nil {
		return 0, fmt.Errorf("OpenProcessToken: %w", err)
	}
	return token, nil
}

// sidFromString parses an S-1-4-x-y capability SID.
func sidFromString(text string) (*windows.SID, error) {
	sid, err := windows.StringToSid(text)
	if err != nil {
		return nil, fmt.Errorf("parse SID %q: %w", text, err)
	}
	return sid, nil
}

// canonicalPath resolves a path to an absolute form with symlinks resolved, which
// the SID derivation requires.
func canonicalPath(path string) (string, error) {
	absolute, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	return filepath.EvalSymlinks(absolute)
}

// spawnUnconfined runs a command with the harness's own authority.
//
// It is the danger-full-access path and nothing else: no restricted token, no job, no
// ACL. The process still gets the caller's stdio and its own environment, so the only
// difference from a confined run is the absence of confinement.
func spawnUnconfined(step spawner, options SpawnOptions) (*Child, error) {
	if len(options.Argv) == 0 {
		return nil, fmt.Errorf("no command to spawn")
	}
	// The SAME sequence as a confined launch: create suspended, assign, gate, resume.
	//
	// `exec.Cmd.Start` cannot create a suspended process, so the earlier version started the
	// command and only then opened a handle to assign it. A short-lived command could therefore
	// exit — or spawn children — before the job owned it, which is precisely the escape the job
	// exists to prevent. Building the process with CreateProcessW and CREATE_SUSPENDED closes
	// that window without needing a token.
	job, err := step.createJob()
	if err != nil {
		return nil, err
	}
	created, err := createSuspendedUnconfined(options)
	if err != nil {
		_ = windows.CloseHandle(job)
		return nil, err
	}
	if err := step.assign(job, created.process); err != nil {
		// Not in the job: terminate directly and WAIT, because a suspended process still has to
		// be observed to be gone before this reports failure.
		cleanupErr := applyLaunchFailure(planLaunchFailure(StepAssign, true, false), job, created, 0)
		return nil, errors.Join(err, cleanupErr)
	}
	// The gate runs for EVERY mode: an unconfined launch still honours a cancelled caller, and
	// skipping the gate here is how a command whose deadline expired could start anyway.
	if options.BeforeResume != nil {
		if gateErr := options.BeforeResume(); gateErr != nil {
			cleanupErr := abandonInJob(created, job, 0)
			return nil, errors.Join(gateErr, cleanupErr)
		}
	}
	previous, err := step.resume(created.thread)
	if err == nil && !resumeSucceeded(previous) {
		err = fmt.Errorf("ResumeThread failed with %#x", previous)
	}
	if err != nil {
		applyLaunchFailure(planLaunchFailure(StepResume, true, true), job, created, 0)
		return nil, err
	}
	_ = windows.CloseHandle(created.thread)
	process, err := os.FindProcess(created.pid)
	if err != nil {
		_ = windows.CloseHandle(created.process)
		_ = windows.CloseHandle(job)
		return nil, fmt.Errorf("FindProcess(%d): %w", created.pid, err)
	}
	// os.FindProcess opens its own handle, so the CreateProcess handle is released here.
	_ = windows.CloseHandle(created.process)
	child := &Child{Process: process}
	child.setJob(Handle(job))
	return child, nil
}

// createSuspendedUnconfined creates a process that has executed nothing.
//
// It is the same primitive a confined launch uses, minus the token: the child is created
// suspended with the caller's stdio and environment, so the job can own it BEFORE it runs.
func createSuspendedUnconfined(options SpawnOptions) (createdProcess, error) {
	commandLine, err := windows.UTF16PtrFromString(quoteCommandLine(options.Argv))
	if err != nil {
		return createdProcess{}, err
	}
	envBlock, err := environmentBlock(childEnvironment(options))
	if err != nil {
		return createdProcess{}, err
	}
	dir, err := windows.UTF16PtrFromString(options.Dir)
	if err != nil {
		return createdProcess{}, err
	}
	restore, stdio, err := inheritableStdio(options)
	if err != nil {
		return createdProcess{}, fmt.Errorf("inheritable stdio: %w", err)
	}
	defer restore()

	startup := windows.StartupInfo{
		Flags:      windows.STARTF_USESTDHANDLES,
		StdInput:   stdio[0],
		StdOutput:  stdio[1],
		StdErr:     stdio[2],
		ShowWindow: windows.SW_HIDE,
	}
	startup.Cb = uint32(unsafe.Sizeof(startup))
	var info windows.ProcessInformation
	if err := windows.CreateProcess(nil, commandLine, nil, nil, true,
		windows.CREATE_SUSPENDED|windows.CREATE_UNICODE_ENVIRONMENT,
		envBlock, dir, &startup, &info); err != nil {
		return createdProcess{}, fmt.Errorf("CreateProcess: %w", err)
	}
	return createdProcess{pid: int(info.ProcessId), process: info.Process, thread: info.Thread}, nil
}

// utf16Length counts the words of a NUL-terminated UTF-16 string.
func utf16Length(text *uint16) int {
	if text == nil {
		return 0
	}
	length := 0
	for pointer := unsafe.Pointer(text); *(*uint16)(pointer) != 0; pointer = unsafe.Add(pointer, 2) {
		length++
	}
	return length
}
