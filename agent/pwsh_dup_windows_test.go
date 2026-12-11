//go:build windows

package agent

// The Windows form of the fake child's descriptor duplicate.
//
// syscall.Dup does not exist on Windows, so the handle is duplicated with the Win32 call the
// platform actually provides. The semantics the test needs are the same: a second handle that
// keeps the pipe open until the child closes it.

import (
	"os"

	"golang.org/x/sys/windows"
)

// duplicateFile returns an inheritable duplicate of the pipe handle.
func duplicateFile(file *os.File) (*os.File, error) {
	process := windows.CurrentProcess()
	var duplicate windows.Handle
	if err := windows.DuplicateHandle(process, windows.Handle(file.Fd()), process,
		&duplicate, 0, true, windows.DUPLICATE_SAME_ACCESS); err != nil {
		return nil, err
	}
	return os.NewFile(uintptr(duplicate), file.Name()+"-child"), nil
}
