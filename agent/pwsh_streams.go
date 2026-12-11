package agent

// Capture: two pipes, two drains, one owner.
//
// This file is deliberately NOT Windows-only. Nothing in it is Win32: it is pipes,
// goroutines and file closes, and the defects it exists to prevent — a double close and a
// leaked write end — are Go defects that must be testable on the host doing the work.
//
// Three rules, and each exists because breaking it is a crash or a hang rather than a
// cosmetic bug:
//
//   - EACH stream signals its own completion. Two goroutines closing one shared channel
//     panics on the second close, in every outcome, success or failure.
//   - The PARENT write ends are closed exactly once, on every path including spawn
//     failure. A leaked write end means the drain never sees EOF, so Wait blocks forever
//     on a process that already exited.
//   - A write FAILURE NEVER STOPS THE DRAIN. If the sink returned an error,
//     `io.Copy` would stop reading, the pipe buffer would fill, and the child would block
//     in Write with nobody to reap it. The sink degrades instead: it reports the failure
//     and keeps accepting bytes.

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// spillCapBytes bounds the spill file. The reference caps what a job keeps; an
// uncapped spill turns one chatty command into an unbounded disk write, which is the
// same failure the in-memory bound exists to prevent, moved to the filesystem.
const spillCapBytes = 64 << 20

// streamSink keeps a tail in memory and the complete text on disk, bounded in both.
type streamSink struct {
	mu        sync.Mutex
	tail      []byte
	limit     int
	truncated bool
	// spillPath is the complete stream, when the spill is open or was written.
	spillPath string
	spill     *os.File
	// spillCap is how many bytes the spill accepts.
	spillCap int
	// spillWritten counts bytes actually written.
	spillWritten int
	// spillFull reports that the cap was reached; further bytes are dropped from the
	// spill and the notice says so.
	spillFull bool
	// writeErr is the first spill write failure. It is REPORTED, never returned: a
	// returning sink would stall the drain.
	writeErr error
}

// newStreamSink creates a bounded sink writing its spill into dir.
func newStreamSink(dir, name string, limit int) *streamSink {
	sink := &streamSink{limit: limit, spillCap: spillCapBytes}
	if strings.TrimSpace(dir) == "" {
		return sink
	}
	spillDir := filepath.Join(dir, "spill")
	if err := os.MkdirAll(spillDir, 0o755); err != nil {
		// No spill directory is a degraded capture, not a failed call: the tail is still
		// real output.
		sink.writeErr = fmt.Errorf("create spill directory: %w", err)
		return sink
	}
	path := filepath.Join(spillDir, fmt.Sprintf("%d-%s", time.Now().UnixNano(), name))
	file, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		sink.writeErr = fmt.Errorf("open spill: %w", err)
		return sink
	}
	sink.spill = file
	sink.spillPath = path
	return sink
}

// Write retains the tail and spills what the cap allows.
//
// It ALWAYS reports a full write. A partial count or an error would make `io.Copy` stop
// draining and block the child.
func (s *streamSink) Write(data []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.spillLocked(data)
	s.tailLocked(data)
	return len(data), nil
}

// spillLocked appends to the spill file within its cap, recording failures.
func (s *streamSink) spillLocked(data []byte) {
	if s.spill == nil || s.spillFull {
		return
	}
	remaining := s.spillCap - s.spillWritten
	if remaining <= 0 {
		s.spillFull = true
		return
	}
	chunk := data
	if len(chunk) > remaining {
		chunk = chunk[:remaining]
		s.spillFull = true
	}
	if _, err := s.spill.Write(chunk); err != nil {
		// Reported, not returned: the drain continues and the tail stays real.
		if s.writeErr == nil {
			s.writeErr = fmt.Errorf("write spill: %w", err)
		}
		s.spillFull = true
		return
	}
	s.spillWritten += len(chunk)
}

// tailLocked keeps the newest bytes up to the limit.
func (s *streamSink) tailLocked(data []byte) {
	if len(data) >= s.limit {
		s.tail = append(s.tail[:0], data[len(data)-s.limit:]...)
		s.truncated = true
		return
	}
	if overflow := len(s.tail) + len(data) - s.limit; overflow > 0 {
		s.tail = append(s.tail[:0], s.tail[overflow:]...)
		s.truncated = true
	}
	s.tail = append(s.tail, data...)
}

// text is the retained tail.
func (s *streamSink) text() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return string(s.tail)
}

// isTruncated reports whether earlier bytes were dropped from memory.
func (s *streamSink) isTruncated() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.truncated
}

// path is the spill file, when one was written.
func (s *streamSink) path() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.spillPath
}

// spillWasCapped reports that the spill dropped bytes.
func (s *streamSink) spillWasCapped() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.spillFull
}

// err is the first capture failure, for the result to mention.
func (s *streamSink) err() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.writeErr
}

// Close releases the spill file.
func (s *streamSink) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.spill != nil {
		err := s.spill.Close()
		s.spill = nil
		return err
	}
	return nil
}

// childStreams owns both captured streams for one child.
//
// The ownership is the point: one Close for the write ends, one Wait for the drains, and
// each drain signals itself.
type childStreams struct {
	dir    string
	limit  int
	stdout *streamSink
	stderr *streamSink

	stdoutRead  *os.File
	stdoutWrite *os.File
	stderrRead  *os.File
	stderrWrite *os.File

	// stdoutTee and stderrTee receive a copy of each stream, when set.
	stdoutTee io.Writer
	stderrTee io.Writer

	// drains tracks the two goroutines.
	drains sync.WaitGroup
	// endsOnce makes the write-end close idempotent.
	endsOnce sync.Once
	// endsErr is the first failure while creating or closing the ends.
	endsErr error
	// drainErrs collects a copy failure per stream.
	drainMu   sync.Mutex
	drainErrs []error
}

// openChildStreams creates both pipes and starts their drains.
func openChildStreams(dir string, limit int) (*childStreams, error) {
	return openChildStreamsTee(dir, limit, nil, nil)
}

// openChildStreamsTee also mirrors each stream into an extra writer.
//
// The tee is what lets one read serve two readers: the job's ring buffer is job_output's
// cursor and must not be consumed by this call's own classification, so the diagnosis reads a
// separate bounded copy. A nil tee writes only to the sink.
func openChildStreamsTee(dir string, limit int, stdoutTee, stderrTee io.Writer) (*childStreams, error) {
	streams := &childStreams{
		dir:       dir,
		limit:     limit,
		stdout:    newStreamSink(dir, "pwsh-stdout.txt", limit),
		stderr:    newStreamSink(dir, "pwsh-stderr.txt", limit),
		stdoutTee: stdoutTee,
		stderrTee: stderrTee,
	}
	if err := streams.open(); err != nil {
		streams.Close()
		return nil, err
	}
	return streams, nil
}

// open creates the pipes and starts one drain per stream.
func (c *childStreams) open() error {
	var err error
	if c.stdoutRead, c.stdoutWrite, err = os.Pipe(); err != nil {
		return fmt.Errorf("stdout pipe: %w", err)
	}
	if c.stderrRead, c.stderrWrite, err = os.Pipe(); err != nil {
		return fmt.Errorf("stderr pipe: %w", err)
	}
	// Each drain signals itself: two goroutines must never close one shared channel.
	c.drains.Add(2)
	go c.drain("stdout", c.stdoutRead, c.stdout, c.stdoutTee)
	go c.drain("stderr", c.stderrRead, c.stderr, c.stderrTee)
	return nil
}

// drain copies one pipe into its sink to EOF.
func (c *childStreams) drain(name string, source *os.File, sink *streamSink, tee io.Writer) {
	defer c.drains.Done()
	target := io.Writer(sink)
	if tee != nil {
		// The tee never returns an error either: a failing mirror must not stall the drain.
		target = io.MultiWriter(sink, tolerantWriter{tee})
	}
	// io.Copy stops on a nil error only when the source reaches EOF, which requires the
	// parent write end to be closed. The sink never returns an error, so a full pipe can
	// never stall here.
	if _, err := io.Copy(target, source); err != nil {
		c.drainMu.Lock()
		c.drainErrs = append(c.drainErrs, fmt.Errorf("copy %s: %w", name, err))
		c.drainMu.Unlock()
	}
}

// WriteEnds is the pair the child inherits.
func (c *childStreams) WriteEnds() (stdout, stderr *os.File) {
	return c.stdoutWrite, c.stderrWrite
}

// CloseWriteEnds closes the parent's write ends exactly once.
//
// It must run on EVERY path, including a failed spawn: until both are closed the drains
// cannot see EOF, so Wait would block on a process that is already gone.
func (c *childStreams) CloseWriteEnds() error {
	c.endsOnce.Do(func() {
		var failures []error
		if c.stdoutWrite != nil {
			if err := c.stdoutWrite.Close(); err != nil {
				failures = append(failures, fmt.Errorf("close stdout write end: %w", err))
			}
			c.stdoutWrite = nil
		}
		if c.stderrWrite != nil {
			if err := c.stderrWrite.Close(); err != nil {
				failures = append(failures, fmt.Errorf("close stderr write end: %w", err))
			}
			c.stderrWrite = nil
		}
		c.endsErr = errors.Join(failures...)
	})
	return c.endsErr
}

// Finish closes the write ends and waits for both drains to complete.
//
// The order matters: closing first is what lets the drains reach EOF. Calling Finish
// twice is safe and returns the same answer, which is what lets the success and failure
// paths share one cleanup.
func (c *childStreams) Finish() error {
	closeErr := c.CloseWriteEnds()
	c.drains.Wait()
	return errors.Join(closeErr, errors.Join(c.drainErrors()...))
}

// drainErrors returns the recorded copy failures.
func (c *childStreams) drainErrors() []error {
	c.drainMu.Lock()
	defer c.drainMu.Unlock()
	return append([]error(nil), c.drainErrs...)
}

// Close releases every file the capture owns.
func (c *childStreams) Close() {
	if c == nil {
		return
	}
	_ = c.CloseWriteEnds()
	for _, file := range []*os.File{c.stdoutRead, c.stderrRead} {
		if file != nil {
			_ = file.Close()
		}
	}
	if c.stdout != nil {
		_ = c.stdout.Close()
	}
	if c.stderr != nil {
		_ = c.stderr.Close()
	}
}

// tolerantWriter swallows a mirror's error so a broken tee cannot stop the drain.
type tolerantWriter struct{ inner io.Writer }

// Write forwards a write and always reports success.
func (t tolerantWriter) Write(p []byte) (int, error) {
	_, _ = t.inner.Write(p)
	return len(p), nil
}
