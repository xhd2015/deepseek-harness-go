package winsandbox

// The spawn contract, independent of the platform that implements it.
//
// These types live here so the execution controller that consumes them can be compiled and
// its state machine TESTED on any host. The lifecycle rules — which cancellation outcome
// applies at which state, when a promotion is honest, what cleanup a failed launch owes —
// are Go logic, not Win32 logic, and a rule that can only be tested on Windows is a rule that
// will be wrong for months.

import (
	"os"
	"sync"
)

// SpawnOptions describes one confined command.
type SpawnOptions struct {
	// Argv is the complete command line; Argv[0] is the program.
	Argv []string
	// Dir is the child's working directory.
	Dir string
	// Env is the complete child environment as "NAME=value" entries.
	Env []string
	// WorkspaceRoot is the granted workspace, canonical.
	WorkspaceRoot string
	// TempDir is this session's private temp directory, canonical. It must be disjoint from
	// WorkspaceRoot and is granted under its own capability SID.
	TempDir string
	// Mode selects the restricting list.
	Mode Mode
	// Stdout and Stderr receive the child's output; nil discards it.
	Stdout, Stderr *os.File
	// Stdin, when non-nil, is the child's input.
	Stdin *os.File
	// BeforeResume, when set, runs after the process is created and assigned but BEFORE its
	// thread is resumed. A non-nil error abandons the launch without ever running a single
	// instruction.
	//
	// This is the only correct place to honour a cancellation that arrives while the sandbox
	// is being prepared: the child exists but has executed nothing, so abandoning it is safe,
	// whereas checking the deadline before creating it would let a slow preparation resume a
	// process whose caller already gave up.
	BeforeResume func() error
}

// Child is one running confined process.
//
// The handle fields are guarded by `mu` because Kill and Close are called from different
// goroutines — a job's cancel goroutine and the settle path — and an unsynchronised read of `Job`
// racing a write of zero is a data race on a live kernel handle. It is also a correctness bug,
// not only a race-detector complaint: a Kill that read the handle just before Close zeroed it
// would call TerminateJobObject on a closed handle, and a Close that ran twice would close it
// twice.
//
// Ownership is single-shot: whatever calls Close first owns the release, and every later Close
// reports that it already happened instead of touching the handle again.
type Child struct {
	// Process is the started process, or nil when the platform does not expose one.
	Process *os.Process

	mu       sync.Mutex
	job      Handle
	token    Handle
	closed   bool
	released bool
}

// Handle is an opaque platform resource owned by a Child.
type Handle uintptr

// setJob records the job handle.
func (c *Child) setJob(job Handle) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.job = job
}

// setToken records the token handle.
func (c *Child) setToken(token Handle) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.token = token
}

// withJob runs one call against the job handle while HOLDING the lock.
//
// Returning the handle and releasing the lock would be a snapshot, and a snapshot is not ownership:
// Close could close the handle between the read and the syscall, so TerminateJobObject would run
// against a closed — or, worse, a REUSED — handle. The lock is therefore held across the call, which
// makes the close wait instead of racing.
func (c *Child) withJob(call func(Handle) error) (called bool, err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.job == 0 {
		return false, nil
	}
	return true, call(c.job)
}

// markClosed reports whether this call is the one that closes the child.
//
// The handles are zeroed under the same lock, so a concurrent Kill cannot observe a handle this
// function is about to release.
func (c *Child) markClosed() (job, token Handle, owner bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return 0, 0, false
	}
	c.closed = true
	job, token = c.job, c.token
	c.job, c.token = 0, 0
	return job, token, true
}
