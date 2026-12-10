//go:build !windows

package agent

// The fake child needs its own descriptor for the pipe, exactly as a spawned process receives its
// inherited handles. Without the duplicate the "child" would write through the parent's file, so
// closing the parent's copy after the spawn would break a promoted child's output — a property
// of the fake, not of the controller.

import (
	"os"
	"syscall"
)

// duplicateFile returns a second descriptor for the same pipe.
func duplicateFile(file *os.File) (*os.File, error) {
	fd, err := syscall.Dup(int(file.Fd()))
	if err != nil {
		return nil, err
	}
	return os.NewFile(uintptr(fd), file.Name()+"-child"), nil
}
