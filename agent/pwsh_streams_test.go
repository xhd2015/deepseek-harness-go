package agent

// The capture's own lifecycle, tested on every platform because the defects it guards
// against are Go-visible: a double close panics anywhere, and a leaked write end hangs
// anywhere.
//
// These are real pipes and real goroutines: no mock stands in for the thing that used to
// crash.

import (
	"os"
	"strings"
	"sync"
	"testing"
	"time"
)

// TestChildStreamsSurviveBothStreamsClosing proves the panic is gone: two drains used to
// close one shared channel, so the second close panicked in EVERY outcome.
func TestChildStreamsSurviveBothStreamsClosing(t *testing.T) {
	dir := t.TempDir()
	streams, err := openChildStreams(dir, 1024)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer streams.Close()

	stdout, stderr := streams.WriteEnds()
	// Write to both, then close both: the exact sequence that used to panic.
	if _, err := stdout.WriteString("out-line\n"); err != nil {
		t.Fatalf("write stdout: %v", err)
	}
	if _, err := stderr.WriteString("err-line\n"); err != nil {
		t.Fatalf("write stderr: %v", err)
	}
	if err := streams.Finish(); err != nil {
		t.Fatalf("finish: %v", err)
	}
	if got := streams.stdout.text(); !strings.Contains(got, "out-line") {
		t.Fatalf("stdout tail = %q", got)
	}
	if got := streams.stderr.text(); !strings.Contains(got, "err-line") {
		t.Fatalf("stderr tail = %q", got)
	}
}

// TestChildStreamsFinishIsIdempotent pins that the success and failure paths can share one
// cleanup without a second close.
func TestChildStreamsFinishIsIdempotent(t *testing.T) {
	streams, err := openChildStreams(t.TempDir(), 1024)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer streams.Close()
	stdout, stderr := streams.WriteEnds()
	_, _ = stdout.WriteString("x")
	_, _ = stderr.WriteString("y")
	if err := streams.Finish(); err != nil {
		t.Fatalf("first finish: %v", err)
	}
	// A second Finish must not panic, must not block, and must report the same state.
	done := make(chan error, 1)
	go func() { done <- streams.Finish() }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("second finish: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("the second Finish blocked")
	}
}

// TestChildStreamsReleaseOnSpawnFailureWouldHang proves the failure path is reachable:
// without closing the parent's write ends, Finish waits forever because no child ever
// closes them.
func TestChildStreamsReleaseOnSpawnFailureWouldHang(t *testing.T) {
	streams, err := openChildStreams(t.TempDir(), 1024)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer streams.Close()
	// Nothing writes: this is a spawn that failed before the child existed.
	done := make(chan error, 1)
	go func() { done <- streams.Finish() }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("finish after a failed spawn: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("a failed spawn left the drains blocked: the write ends were never closed")
	}
}

// TestChildStreamsHandleLongStdoutAndStderrTogether is the case the reviewer named: both
// streams long at once, which must not deadlock.
func TestChildStreamsHandleLongStdoutAndStderrTogether(t *testing.T) {
	const payload = 256 * 1024
	streams, err := openChildStreams(t.TempDir(), 4096)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer streams.Close()
	stdout, stderr := streams.WriteEnds()

	var writes sync.WaitGroup
	writes.Add(2)
	go func() {
		defer writes.Done()
		// Interleave so neither drain can finish before the other starts.
		for written := 0; written < payload; written += 1024 {
			if _, err := stdout.Write(make([]byte, 1024)); err != nil {
				return
			}
		}
	}()
	go func() {
		defer writes.Done()
		for written := 0; written < payload; written += 1024 {
			if _, err := stderr.Write(make([]byte, 1024)); err != nil {
				return
			}
		}
	}()

	// The pipes must drain WHILE the writers run, or a full buffer would block them.
	waited := make(chan struct{})
	go func() { writes.Wait(); close(waited) }()
	select {
	case <-waited:
	case <-time.After(30 * time.Second):
		t.Fatalf("writing to both streams deadlocked")
	}
	if err := streams.Finish(); err != nil {
		t.Fatalf("finish: %v", err)
	}
	// Both tails are bounded and both spills hold the whole stream.
	for name, sink := range map[string]*streamSink{"stdout": streams.stdout, "stderr": streams.stderr} {
		if len(sink.text()) > 4096 {
			t.Fatalf("%s tail is %d bytes, over the 4096 limit", name, len(sink.text()))
		}
		if !sink.isTruncated() {
			t.Fatalf("%s did not report truncation", name)
		}
		full, err := os.ReadFile(sink.path())
		if err != nil {
			t.Fatalf("read %s spill: %v", name, err)
		}
		if len(full) != payload {
			t.Fatalf("%s spill holds %d bytes, want %d", name, len(full), payload)
		}
	}
}

// TestStreamSinkNeverFailsTheDrain is the anti-stall rule: a sink error must not reach
// io.Copy, because a returning sink stops the drain and blocks the child in Write.
func TestStreamSinkNeverFailsTheDrain(t *testing.T) {
	// A directory that does not exist forces the spill open to fail.
	sink := newStreamSink("/nonexistent-directory-for-capture", "stdout.txt", 8)
	defer sink.Close()
	for _, chunk := range []string{"aaaa", "bbbb", "cccc"} {
		written, err := sink.Write([]byte(chunk))
		if err != nil {
			t.Fatalf("the sink returned an error, which would stall the drain: %v", err)
		}
		if written != len(chunk) {
			t.Fatalf("the sink reported a short write: %d of %d", written, len(chunk))
		}
	}
	// The failure is REPORTED, so the result can say the capture is degraded.
	if sink.err() == nil {
		t.Fatalf("a failed spill was not reported")
	}
	// The tail is still real output.
	if sink.text() != "bbbbcccc" {
		t.Fatalf("tail = %q, want the last 8 bytes", sink.text())
	}
}

// TestStreamSinkCapsTheSpill pins the disk bound: an uncapped spill turns one chatty
// command into an unbounded write.
func TestStreamSinkCapsTheSpill(t *testing.T) {
	sink := newStreamSink(t.TempDir(), "stdout.txt", 16)
	defer sink.Close()
	sink.spillCap = 32
	// Write far more than the cap in one chunk.
	if _, err := sink.Write(make([]byte, 100)); err != nil {
		t.Fatalf("write: %v", err)
	}
	if !sink.spillWasCapped() {
		t.Fatalf("the spill did not report reaching its cap")
	}
	info, err := os.Stat(sink.path())
	if err != nil {
		t.Fatalf("stat spill: %v", err)
	}
	if info.Size() > 32 {
		t.Fatalf("the spill grew to %d bytes, over the 32-byte cap", info.Size())
	}
}
