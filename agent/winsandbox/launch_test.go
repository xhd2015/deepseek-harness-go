package winsandbox

import "testing"

// TestResumeThreadReturnValue pins the corrected contract.
//
// ResumeThread returns the thread's PREVIOUS suspend count. 0xFFFFFFFF is the
// only failure value; every other value — including 0, the common case — means the
// thread is now running. A `!= 0` test would read 0xFFFFFFFF as "was suspended
// 4294967295 times" and report success for a process that never started.
func TestResumeThreadReturnValue(t *testing.T) {
	cases := []struct {
		name  string
		count uint32
		want  bool
	}{
		{"a thread that was not suspended", 0, true},
		{"a thread suspended once", 1, true},
		{"a thread suspended several times", 3, true},
		{"the largest legal suspend count", resumeFailed - 1, true},
		{"the documented failure sentinel", resumeFailed, false},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			if got := resumeSucceeded(test.count); got != test.want {
				t.Fatalf("resumeSucceeded(%#x) = %v, want %v", test.count, got, test.want)
			}
		})
	}
}

// TestResumeFailureIsNotMistakenForSuccess states the bug the fix prevents, in
// one place, so a future rewrite of the check cannot silently reintroduce it.
func TestResumeFailureIsNotMistakenForSuccess(t *testing.T) {
	if resumeSucceeded(resumeFailed) {
		t.Fatalf("0xFFFFFFFF was read as a suspend count; the process would be " +
			"published as started although ResumeThread failed")
	}
}

// TestAssignFailureTerminatesTheSuspendedProcess is case U1.
//
// AssignProcessToJobObject failed, so the created process is NOT in the job.
// Closing the job cannot reap it, and it must not be left suspended-but-alive:
// TerminateProcess is the only authority that reaches it, and because it never
// resumed, the command cannot have run.
func TestAssignFailureTerminatesTheSuspendedProcess(t *testing.T) {
	failure := planLaunchFailure(StepAssign, true, false)
	if !failure.Cleanup.TerminateProcess {
		t.Fatalf("an assign failure did not terminate the created process: %+v", failure.Cleanup)
	}
	if !failure.Cleanup.CloseJob || !failure.Cleanup.CloseThread ||
		!failure.Cleanup.CloseProcess || !failure.Cleanup.CloseToken {
		t.Fatalf("an assign failure leaked a handle: %+v", failure.Cleanup)
	}
	outcome := classifyLaunch(true, false, false)
	if outcome.Started || outcome.CommandRan {
		t.Fatalf("an assign failure was reported as a started command: %+v", outcome)
	}
}

// TestResumeFailureReapsThroughTheJob is case U2.
//
// ResumeThread failed after a successful assign, so the process IS in the
// kill-on-close job. Closing the job is what reaps it; a direct terminate is not
// used because the job owns the tree now. The command still never ran.
func TestResumeFailureReapsThroughTheJob(t *testing.T) {
	failure := planLaunchFailure(StepResume, true, true)
	if failure.Cleanup.TerminateProcess {
		t.Fatalf("a resume failure terminated directly instead of closing the job: %+v", failure.Cleanup)
	}
	if !failure.Cleanup.CloseJob {
		t.Fatalf("a resume failure left the job open, so the process would survive: %+v", failure.Cleanup)
	}
	if !failure.Cleanup.CloseThread || !failure.Cleanup.CloseProcess || !failure.Cleanup.CloseToken {
		t.Fatalf("a resume failure leaked a handle: %+v", failure.Cleanup)
	}
	outcome := classifyLaunch(true, true, false)
	if outcome.Started || outcome.CommandRan {
		t.Fatalf("a resume failure was reported as a started command: %+v", outcome)
	}
}

// TestCreateFailureTouchesNoProcess keeps the third step honest: there is no
// process or thread handle to close, so the failure path must not try.
func TestCreateFailureTouchesNoProcess(t *testing.T) {
	failure := planLaunchFailure(StepCreate, false, false)
	if failure.Cleanup.TerminateProcess || failure.Cleanup.CloseProcess || failure.Cleanup.CloseThread {
		t.Fatalf("a create failure took a process action: %+v", failure.Cleanup)
	}
	if !failure.Cleanup.CloseJob || !failure.Cleanup.CloseToken {
		t.Fatalf("a create failure leaked the job or the token: %+v", failure.Cleanup)
	}
	if outcome := classifyLaunch(false, false, false); outcome.CommandRan {
		t.Fatalf("a create failure reported that the command ran: %+v", outcome)
	}
}

// TestEveryFailedLaunchSaysTheCommandNeverRan is the single promise all three
// paths share, stated once.
func TestEveryFailedLaunchSaysTheCommandNeverRan(t *testing.T) {
	for _, test := range []struct {
		name              string
		created, assigned bool
	}{
		{"create failed", false, false},
		{"assign failed", true, false},
		{"resume failed", true, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			outcome := classifyLaunch(test.created, test.assigned, false)
			if outcome.CommandRan || outcome.Started {
				t.Fatalf("%s reported a started command: %+v", test.name, outcome)
			}
		})
	}
}

// TestSuccessfulLaunchIsTheOnlyStartedOutcome pins the positive arm, so the
// classification cannot claim failure everywhere and pass.
func TestSuccessfulLaunchIsTheOnlyStartedOutcome(t *testing.T) {
	outcome := classifyLaunch(true, true, true)
	if !outcome.Started || !outcome.CommandRan {
		t.Fatalf("a fully successful launch was reported as failed: %+v", outcome)
	}
}

// TestGateRefusalAfterAssignReapsThroughTheJob is the leak the review found.
//
// The before-resume gate runs AFTER assignment, so a refusal at that point is an IN-JOB launch.
// Planning it as out-of-job produced a cleanup that neither terminated the suspended process nor
// closed the job: the process never ran (so nothing observable failed) and nothing ever reaped
// it, which is a silent leak rather than a visible bug.
func TestGateRefusalAfterAssignReapsThroughTheJob(t *testing.T) {
	failure := planLaunchFailure(StepResume, true, true)
	if !failure.Cleanup.CloseJob {
		t.Fatalf("a gate refusal left the job open: %+v", failure.Cleanup)
	}
	// And it must be OBSERVED to be gone before the launch reports failure.
	if !failure.Cleanup.WaitForExit {
		t.Fatalf("a gate refusal reported failure without waiting for the process: %+v", failure.Cleanup)
	}
}

// TestResumeWithoutTheJobTerminatesDirectly is the other half, and the distinction is the point.
//
// A resume failure with no job means the process exists suspended and NOBODY owns it. Closing a
// job it was never assigned to would reap nothing, so it must be terminated directly.
func TestResumeWithoutTheJobTerminatesDirectly(t *testing.T) {
	failure := planLaunchFailure(StepResume, true, false)
	if !failure.Cleanup.TerminateProcess {
		t.Fatalf("an unowned suspended process was not terminated: %+v", failure.Cleanup)
	}
	if failure.Cleanup.CloseJob {
		t.Fatalf("the plan closed a job that never owned the process: %+v", failure.Cleanup)
	}
}

// TestEveryFailureThatCreatedAProcessWaitsForIt pins the reporting rule: a launch may report
// failure only after the process is actually gone, not while it is still dying.
func TestEveryFailureThatCreatedAProcessWaitsForIt(t *testing.T) {
	for _, step := range []LaunchStep{StepAssign, StepResume} {
		failure := planLaunchFailure(step, true, true)
		if !failure.Cleanup.WaitForExit {
			t.Fatalf("step %q reported failure without waiting for the process: %+v", step, failure.Cleanup)
		}
	}
	// Create made nothing, so there is nothing to wait for.
	if planLaunchFailure(StepCreate, false, false).Cleanup.WaitForExit {
		t.Fatalf("a create failure waited for a process that does not exist")
	}
}
