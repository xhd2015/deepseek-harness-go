//go:build windows

package session

import (
	"errors"
	"os"

	"golang.org/x/sys/windows"
)

// tryLockExclusive attempts a non-blocking exclusive lock on the session's lease
// file. Windows has no flock: a LockFileEx on the same byte range is the
// equivalent kernel arbiter, and the lock is released when the handle closes,
// including on process death.
//
// This must be a real lock. Answering "locked" without one lets two processes on
// one session root hold the same session's write lease, and the last writer wins
// over a conversation the other process is still appending to.
func tryLockExclusive(file *os.File) (bool, error) {
	var overlapped windows.Overlapped
	err := windows.LockFileEx(
		windows.Handle(file.Fd()),
		windows.LOCKFILE_EXCLUSIVE_LOCK|windows.LOCKFILE_FAIL_IMMEDIATELY,
		0, 1, 0, &overlapped,
	)
	switch {
	case err == nil:
		return true, nil
	case errors.Is(err, windows.ERROR_LOCK_VIOLATION):
		return false, nil
	default:
		return false, err
	}
}
