// Package sessiontransfer implements dsh-go's file-level session transfer
// operations: export a session into one complete tar.gz archive file, import a
// session from one complete archive file, and delete a session.
//
// It is the single implementation behind both entry points — the HTTP unary
// methods (api/session_transfer.go) and the `dsh-go session` command line
// (run/session.go). Neither entry re-implements a rule: the archive format, cwd
// rewriting, the context message, attachment placement, path validation and
// error classification all live here.
//
// Deliberately NOT in this package: chunking, progress, cross-server transfer
// state and idempotent retry. dsh-go's unit is the complete .tar.gz file; the
// agent-pro adapter turns it into a stream, chunks it, records progress and
// retries by its own operation id.
package sessiontransfer

import (
	"errors"
	"fmt"

	"github.com/xhd2015/deepseek-harness-go/session"
)

var (
	// ErrNotFound reports a session id the store does not hold.
	ErrNotFound = errors.New("sessiontransfer: session not found")
	// ErrSessionActive reports a session that is running or whose write lease
	// another process holds.
	ErrSessionActive = errors.New("sessiontransfer: session is running or in use")
	// ErrSessionExists reports an import target id that is already taken.
	ErrSessionExists = errors.New("sessiontransfer: session already exists")
	// ErrArchiveInvalid reports an archive that is incomplete, unreadable or
	// whose content does not match its manifest.
	ErrArchiveInvalid = errors.New("sessiontransfer: archive is invalid")
	// ErrCwdMissing reports an import target directory that does not exist and
	// was not asked to be created.
	ErrCwdMissing = errors.New("sessiontransfer: cwd does not exist")
	// ErrCwdInvalid reports an import target cwd that is not an absolute path.
	ErrCwdInvalid = errors.New("sessiontransfer: cwd must be an absolute path")
	// ErrPathInvalid reports an archive or export path that is not usable.
	ErrPathInvalid = errors.New("sessiontransfer: path is invalid")
	// ErrInvalidRequest reports a missing or malformed request field.
	ErrInvalidRequest = errors.New("sessiontransfer: invalid request")
)

// mapStoreError translates the session store's sentinels into this package's
// vocabulary, so an entry layer maps one set of errors.
func mapStoreError(err error) error {
	if err == nil {
		return nil
	}
	switch {
	case errors.Is(err, session.ErrNotFound):
		return fmt.Errorf("%w: %v", ErrNotFound, err)
	case errors.Is(err, session.ErrAlreadyOwned):
		return fmt.Errorf("%w: %v", ErrSessionActive, err)
	case errors.Is(err, session.ErrSessionExists):
		return fmt.Errorf("%w: %v", ErrSessionExists, err)
	case errors.Is(err, session.ErrCwdMissing):
		return fmt.Errorf("%w: %v", ErrCwdMissing, err)
	case errors.Is(err, session.ErrCwdInvalid):
		return fmt.Errorf("%w: %v", ErrCwdInvalid, err)
	default:
		return err
	}
}
