package agent

// The plan/registration pairing, testable on every platform because the defect it guards
// was never platform specific.
//
// The previous shape registered a job in the planner AND again in the runner, so one call
// created two jobs and the id it reported was the one it discarded. These cases assert on
// the registry itself: how many jobs exist, and whether the plan carries the one that does.

import (
	"context"
	"testing"
)

// newPlanExecutor builds an executor with a real registry and a workspace.
func newPlanExecutor(t *testing.T) (*ToolExecutor, string) {
	t.Helper()
	return newToolTestExecutor(t)
}

// TestPlanPwshExecutionRegistersExactlyOneJob is the duplication gate.
func TestPlanPwshExecutionRegistersExactlyOneJob(t *testing.T) {
	executor, root := newPlanExecutor(t)
	inv := ToolInvocation{SessionID: "plan-one", Cwd: root}

	plan, err := executor.planPwshExecution(context.Background(), inv, "Get-Date", true)
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	if plan.Kind != "background" {
		t.Fatalf("kind = %q, want background", plan.Kind)
	}
	jobs := executor.jobs.list("session-plan-one")
	if len(jobs) != 1 {
		t.Fatalf("the plan created %d jobs, want exactly 1", len(jobs))
	}
	if plan.Job == nil || plan.Job.id != jobs[0].id {
		t.Fatalf("the plan does not carry the registered job")
	}
}

// TestPlanPwshExecutionForegroundRegistersOneJobToo keeps the foreground-job path honest:
// it is the path that makes a running command visible and killable, so it must register.
func TestPlanPwshExecutionForegroundRegistersOneJobToo(t *testing.T) {
	executor, root := newPlanExecutor(t)
	inv := ToolInvocation{SessionID: "plan-fg", Cwd: root}

	plan, err := executor.planPwshExecution(context.Background(), inv, "Get-Date", false)
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	if plan.Kind != "foreground-job" {
		t.Fatalf("kind = %q, want foreground-job", plan.Kind)
	}
	if jobs := executor.jobs.list("session-plan-fg"); len(jobs) != 1 {
		t.Fatalf("the foreground plan created %d jobs, want 1", len(jobs))
	}
}

// TestPlanPwshExecutionWithoutARegistryStillRuns pins the degraded path: a composition with
// no jobs still runs the command, under the deadline kill, and says so.
func TestPlanPwshExecutionWithoutARegistryStillRuns(t *testing.T) {
	executor, root := newPlanExecutor(t)
	executor.jobs = nil
	inv := ToolInvocation{SessionID: "plan-none", Cwd: root}

	plan, err := executor.planPwshExecution(context.Background(), inv, "Get-Date", false)
	if err != nil {
		t.Fatalf("a foreground call with no registry was refused: %v", err)
	}
	if plan.Kind != "foreground" || plan.Job != nil {
		t.Fatalf("plan = %+v, want a plain foreground plan", plan)
	}
	if plan.Warning == "" {
		t.Fatalf("the degraded path was not reported")
	}
}

// TestPlanPwshExecutionRefusesAbortedBackground pins the fail-closed precheck: an aborted
// background call registers nothing, so nothing can be started later.
func TestPlanPwshExecutionRefusesAbortedBackground(t *testing.T) {
	executor, root := newPlanExecutor(t)
	inv := ToolInvocation{SessionID: "plan-abort", Cwd: root}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := executor.planPwshExecution(ctx, inv, "Get-Date", true)
	if err == nil {
		t.Fatalf("an aborted background call was planned")
	}
	if jobs := executor.jobs.list("session-plan-abort"); len(jobs) != 0 {
		t.Fatalf("an aborted call registered %d jobs", len(jobs))
	}
}

// TestPlanPwshExecutionBackgroundWithoutRegistryIsRefused pins the other side: background is
// impossible without a registry, and it is reported rather than silently downgraded.
func TestPlanPwshExecutionBackgroundWithoutRegistryIsRefused(t *testing.T) {
	executor, root := newPlanExecutor(t)
	executor.jobs = nil
	inv := ToolInvocation{SessionID: "plan-bg-none", Cwd: root}

	_, err := executor.planPwshExecution(context.Background(), inv, "Get-Date", true)
	if err == nil {
		t.Fatalf("a background call with no registry was planned")
	}
}
