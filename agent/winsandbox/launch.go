package winsandbox

// The confined launch's decision logic, separated from the Win32 calls so the
// two failure modes the reviewer required are testable without a Windows host.
//
// The launch is three steps, and each has its own cleanup because each leaves
// different resources behind:
//
//	create (suspended)  ->  assign to job  ->  resume
//
//   - Create fails: nothing exists yet, so only the job and the token are freed.
//   - Assign fails: the process EXISTS and is still suspended, so it has to be
//     terminated directly — it is not in the job, so closing the job cannot
//     reach it. Terminating a suspended process is what proves the command never
//     ran.
//   - Resume fails: the process EXISTS and IS in the kill-on-close job, so
//     closing the job is what reaps it. TerminateProcess would also work, but the
//     job is the authority that owns it now, and the reference closes the job.
//
// ResumeThread's return value is the trap: it returns the thread's PREVIOUS
// suspend count as a DWORD, so 0 and any positive count are success and only
// 0xFFFFFFFF is failure. An `!= 0` check would read 0xFFFFFFFF as a large
// suspend count and publish a process that never started running.

import "fmt"

// resumeFailed is ResumeThread's failure sentinel.
const resumeFailed = 0xFFFFFFFF

// resumeSucceeded reports whether one ResumeThread return value means the thread
// was resumed.
//
// Any value but the sentinel is a success: the count is how many times the
// thread was suspended before, and 0 through the maximum legal count all mean the
// thread is now running.
func resumeSucceeded(previousSuspendCount uint32) bool {
	return previousSuspendCount != resumeFailed
}

// LaunchStep names one step whose failure needs its own cleanup.
type LaunchStep string

const (
	StepCreate LaunchStep = "create"
	StepAssign LaunchStep = "assign"
	StepResume LaunchStep = "resume"
)

// Cleanup is the ordered set of releases one failed step requires.
type Cleanup struct {
	// TerminateProcess terminates the created process directly. Used only while
	// the process is NOT in the job.
	TerminateProcess bool
	// TerminateTree terminates the whole job. Used when the process IS in the job: the job owns
	// every descendant, so a direct terminate would leave grandchildren running. It must run
	// BEFORE any wait, or the wait spends its timeout on a process nobody asked to stop.
	TerminateTree bool
	// CloseJob closes the kill-on-close job. When the process is in the job, this
	// reaps it; when it is not, this only frees the handle.
	CloseJob bool
	// CloseThread and CloseProcess free the handles Create returned.
	CloseThread  bool
	CloseProcess bool
	// CloseToken frees the restricted token.
	CloseToken bool
	// WaitForExit blocks until the process has actually exited, so a failure is reported only
	// after the tree is gone rather than while it is still dying.
	WaitForExit bool
}

// LaunchFailure is what one failed step must do.
type LaunchFailure struct {
	Step    LaunchStep
	Cleanup Cleanup
}

// planLaunchFailure returns the cleanup a failed step requires.
//
// This is the whole reason the steps are modeled separately: a single "close
// everything" handler would either leak the suspended process (assign) or
// terminate a process the job already owns (resume).
func planLaunchFailure(step LaunchStep, processCreated, processInJob bool) LaunchFailure {
	switch step {
	case StepCreate:
		// Nothing was created, so there is no process handle and no thread.
		return LaunchFailure{Step: step, Cleanup: Cleanup{CloseJob: true, CloseToken: true}}
	case StepAssign:
		// Created but not in the job: the job cannot reap it, so it must be
		// terminated directly while it is still suspended.
		return LaunchFailure{Step: step, Cleanup: Cleanup{
			TerminateProcess: processCreated && !processInJob,
			CloseJob:         true,
			CloseThread:      true,
			CloseProcess:     true,
			CloseToken:       true,
			WaitForExit:      processCreated,
		}}
	case StepResume:
		// Two ways to arrive here, and they are NOT the same:
		//
		//   in the job     the kill-on-close job is the owner, so closing it reaps the tree.
		//                  This covers a failed ResumeThread AND the before-resume gate: the
		//                  gate runs AFTER assignment, so a refusal at that point is still an
		//                  in-job launch.
		//   not in the job the process exists suspended and nothing owns it, so it must be
		//                  terminated directly; closing a job it was never assigned to reaps
		//                  nothing and would leak a suspended process forever.
		//
		// Getting this wrong is a silent resource leak in the direction that does not crash:
		// the process is suspended so it never runs, and nothing ever reaps it.
		return LaunchFailure{Step: step, Cleanup: Cleanup{
			TerminateProcess: processCreated && !processInJob,
			// In the job, the TREE is terminated: closing a kill-on-close job would also reap it,
			// but only after the wait below has already timed out.
			TerminateTree: processInJob,
			CloseJob:      processInJob,
			CloseThread:   true,
			CloseProcess:  true,
			CloseToken:    true,
			// A failed resume leaves a process that must be OBSERVED to be gone before the
			// caller is told the launch failed: reporting early would return while a suspended
			// tree still existed.
			WaitForExit: processCreated,
		}}
	default:
		panic(fmt.Sprintf("winsandbox: unknown launch step %q", step))
	}
}

// launchOutcome is the settled verdict of one confined launch attempt.
type launchOutcome struct {
	// Started reports a process that was created, assigned and resumed.
	Started bool
	// Step names the failed step when Started is false.
	Step LaunchStep
	// CommandRan reports whether the command could have had any effect. It is
	// false for every failed step: a suspended process has not executed, and a
	// process that never resumed has not either.
	CommandRan bool
}

// classifyLaunch turns three step results into one outcome.
func classifyLaunch(created, assigned, resumed bool) launchOutcome {
	switch {
	case !created:
		return launchOutcome{Step: StepCreate}
	case !assigned:
		// The process was created suspended and never resumed, so it could not
		// have run a single instruction.
		return launchOutcome{Step: StepAssign}
	case !resumed:
		// Assignment succeeded but the thread never resumed, so still nothing
		// ran.
		return launchOutcome{Step: StepResume}
	default:
		return launchOutcome{Started: true, CommandRan: true}
	}
}
