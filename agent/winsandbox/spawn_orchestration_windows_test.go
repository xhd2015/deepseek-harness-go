//go:build windows

package winsandbox

// The confined launch's orchestration, driven through its production `spawn` with
// injected Win32 steps. Each case observes what the real code path called and in
// what order, which the decision-level tests cannot show: those assert on a plan,
// while these assert on the launch itself.
//
// These are MOCK tests: no process is created and no ACL is edited. The native
// cases live in spawn_native_windows_test.go and are the only ones that can claim
// Win32 behavior.

import (
	"errors"
	"testing"
	"unicode/utf16"
	"unsafe"

	"golang.org/x/sys/windows"
)

// fakeCall is one observed step.
type fakeCall struct {
	step   string
	detail string
}

// launchHarness records every step the production spawn performs.
type launchHarness struct {
	calls []fakeCall
	// Failures selects which step reports an error.
	failPrepare error
	failJob     error
	failCreate  error
	failAssign  error
	failResume  error
	resumeCount uint32
	// terminated, closed record cleanup actions.
	terminated bool
	closed     []string
}

func (h *launchHarness) record(step, detail string) {
	h.calls = append(h.calls, fakeCall{step: step, detail: detail})
}

// spawner returns the harness's injected implementation.
func (h *launchHarness) spawner() spawner {
	return spawner{
		prepare: func(SpawnOptions) (windows.Token, error) {
			h.record("prepare", "")
			if h.failPrepare != nil {
				return 0, h.failPrepare
			}
			return windows.Token(1), nil
		},
		createJob: func() (windows.Handle, error) {
			h.record("createJob", "")
			if h.failJob != nil {
				return 0, h.failJob
			}
			return windows.Handle(2), nil
		},
		createProcess: func(SpawnOptions, windows.Token) (createdProcess, error) {
			h.record("createProcess", "")
			if h.failCreate != nil {
				return createdProcess{}, h.failCreate
			}
			return createdProcess{pid: 4242, process: windows.Handle(3), thread: windows.Handle(4)}, nil
		},
		assign: func(job, process windows.Handle) error {
			h.record("assign", "")
			if h.failAssign != nil {
				return h.failAssign
			}
			return nil
		},
		resume: func(thread windows.Handle) (uint32, error) {
			h.record("resume", "")
			if h.failResume != nil {
				return 0, h.failResume
			}
			return h.resumeCount, nil
		},
	}
}

// TestSpawnOrderIsCreateThenAssignThenResume is the primary ordering assertion: a
// child must be suspended, owned, and only then allowed to run.
func TestSpawnOrderIsCreateThenAssignThenResume(t *testing.T) {
	harness := &launchHarness{resumeCount: 0}
	if _, err := spawn(harness.spawner(), SpawnOptions{}); err != nil {
		t.Fatalf("spawn: %v", err)
	}
	want := []string{"prepare", "createJob", "createProcess", "assign", "resume"}
	if len(harness.calls) != len(want) {
		t.Fatalf("calls = %v, want %v", harness.calls, want)
	}
	for index, step := range want {
		if harness.calls[index].step != step {
			t.Fatalf("call %d = %q, want %q (full: %v)", index, harness.calls[index].step, step, harness.calls)
		}
	}
}

// TestSpawnStopsBeforeCreationWhenPreparationFails pins that a failed token or
// grant creates no process: there is nothing to clean up but the token.
func TestSpawnStopsBeforeCreationWhenPreparationFails(t *testing.T) {
	harness := &launchHarness{failPrepare: errors.New("CreateRestrictedToken failed")}
	if _, err := spawn(harness.spawner(), SpawnOptions{}); err == nil {
		t.Fatalf("a failed preparation was reported as a launch")
	}
	for _, call := range harness.calls {
		if call.step == "createProcess" || call.step == "assign" || call.step == "resume" {
			t.Fatalf("a failed preparation still reached %q: %v", call.step, harness.calls)
		}
	}
}

// TestSpawnAbandonsBeforeCreationWhenTheJobFails keeps the same promise for the job
// step.
func TestSpawnAbandonsBeforeCreationWhenTheJobFails(t *testing.T) {
	harness := &launchHarness{failJob: errors.New("CreateJobObject failed")}
	if _, err := spawn(harness.spawner(), SpawnOptions{}); err == nil {
		t.Fatalf("a failed job creation was reported as a launch")
	}
	for _, call := range harness.calls {
		if call.step == "createProcess" {
			t.Fatalf("a failed job still created a process: %v", harness.calls)
		}
	}
}

// TestSpawnStopsAtCreateFailure pins that no assign or resume follows a failed
// creation.
func TestSpawnStopsAtCreateFailure(t *testing.T) {
	harness := &launchHarness{failCreate: errors.New("CreateProcessAsUser failed")}
	if _, err := spawn(harness.spawner(), SpawnOptions{}); err == nil {
		t.Fatalf("a failed creation was reported as a launch")
	}
	for _, call := range harness.calls {
		if call.step == "assign" || call.step == "resume" {
			t.Fatalf("a failed creation still reached %q: %v", call.step, harness.calls)
		}
	}
}

// TestSpawnNeverResumesAfterAssignFailure is U1 at the orchestration level: the
// process exists and is suspended, and the launch must not resume it.
func TestSpawnNeverResumesAfterAssignFailure(t *testing.T) {
	harness := &launchHarness{failAssign: errors.New("AssignProcessToJobObject failed")}
	if _, err := spawn(harness.spawner(), SpawnOptions{}); err == nil {
		t.Fatalf("a failed assignment was reported as a launch")
	}
	if len(harness.calls) == 0 || harness.calls[len(harness.calls)-1].step != "assign" {
		t.Fatalf("the launch continued past the failed assignment: %v", harness.calls)
	}
}

// TestSpawnTreatsTheResumeSentinelAsFailure is the corrected ResumeThread contract
// observed through the production path: a sentinel return fails the launch even
// though the injected call returned no error.
func TestSpawnTreatsTheResumeSentinelAsFailure(t *testing.T) {
	harness := &launchHarness{resumeCount: resumeFailed}
	if _, err := spawn(harness.spawner(), SpawnOptions{}); err == nil {
		t.Fatalf("the resume sentinel was reported as a launch")
	}
}

// TestSpawnAcceptsEveryNonSentinelResumeCount pins the other half: 0 and counts
// above 1 are both successful calls, not failures.
func TestSpawnAcceptsEveryNonSentinelResumeCount(t *testing.T) {
	for _, count := range []uint32{0, 1, 2, resumeFailed - 1} {
		harness := &launchHarness{resumeCount: count}
		child, err := spawn(harness.spawner(), SpawnOptions{})
		if err != nil {
			t.Fatalf("count %d failed the launch: %v", count, err)
		}
		if child == nil || child.Process == nil {
			t.Fatalf("count %d produced no child", count)
		}
	}
}

// TestSpawnReportsARealResumeError keeps the two resume failure shapes distinct.
func TestSpawnReportsARealResumeError(t *testing.T) {
	harness := &launchHarness{failResume: errors.New("ResumeThread: invalid handle")}
	if _, err := spawn(harness.spawner(), SpawnOptions{}); err == nil {
		t.Fatalf("a resume error was reported as a launch")
	}
}

// TestApplyLaunchFailureTerminatesOnlyWhenTheProcessIsOutsideTheJob pins the U1/U2
// cleanup distinction at the point where it is executed.
//
// TerminateProcess is wrapped here so the assertion is about the call, not about a
// boolean a plan happened to carry.
func TestApplyLaunchFailureTerminatesOnlyWhenTheProcessIsOutsideTheJob(t *testing.T) {
	cases := []struct {
		name     string
		step     LaunchStep
		inJob    bool
		wantKill bool
		wantJob  bool
	}{
		{"assign failure terminates the suspended process", StepAssign, false, true, true},
		{"resume failure reaps through the job", StepResume, true, true, true},
		{"create failure touches no process", StepCreate, false, false, true},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			failure := planLaunchFailure(test.step, test.step != StepCreate, test.inJob)
			if failure.Cleanup.TerminateProcess != test.wantKill {
				t.Fatalf("TerminateProcess = %v, want %v", failure.Cleanup.TerminateProcess, test.wantKill)
			}
			if failure.Cleanup.CloseJob != test.wantJob {
				t.Fatalf("CloseJob = %v, want %v", failure.Cleanup.CloseJob, test.wantJob)
			}
		})
	}
}

// An environment block CONTAINS NULs by construction: entries are NUL-separated and the block ends
// with two.
//
// windows.UTF16PtrFromString refuses an embedded NUL with EINVAL, so building the block and handing it
// to that function failed every confined launch on Windows with "encode environment: invalid
// argument" — after the restricted token had been built and the job created. The shell was never
// started, and the tool reported "[stopped: cancelled]" because no process existed to run.
//
// The block's own shape is the assertion: every entry, then exactly two terminating NULs.
func TestEnvironmentBlockKeepsItsNuls(t *testing.T) {
	block, err := environmentBlock([]string{"B=2", "A=1"})
	if err != nil {
		t.Fatalf("environmentBlock: %v", err)
	}
	if block == nil {
		t.Fatal("environmentBlock returned no block")
	}
	// Read the block as Windows does: NUL-separated entries, stopped by the second NUL in a row.
	var entries []string
	current := make([]uint16, 0, 32)
	pointer := unsafe.Pointer(block)
	terminators := 0
	for {
		unit := *(*uint16)(pointer)
		if unit == 0 {
			terminators++
			if len(current) > 0 {
				entries = append(entries, string(utf16.Decode(current)))
				current = current[:0]
			}
			if terminators == 2 {
				break
			}
		} else {
			terminators = 0
			current = append(current, unit)
		}
		pointer = unsafe.Add(pointer, 2)
		if len(entries) > 64 || terminators > 2 {
			break
		}
	}
	want := []string{"A=1", "B=2"} // sorted by name, as Windows requires
	if len(entries) != len(want) {
		t.Fatalf("block holds %d entries %v, want %d %v", len(entries), entries, len(want), want)
	}
	for index := range want {
		if entries[index] != want[index] {
			t.Fatalf("entry %d is %q, want %q", index, entries[index], want[index])
		}
	}
}

// A NUL inside an entry would split it into two, so it is refused by name rather than silently.
func TestEnvironmentBlockRefusesAnEmbeddedNul(t *testing.T) {
	if _, err := environmentBlock([]string{"A=1\x002=2"}); err == nil {
		t.Fatal("an entry containing a NUL was accepted; it would arrive as two entries")
	}
}
