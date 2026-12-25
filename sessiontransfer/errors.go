// Package sessiontransfer is dsh-go's thin file-level session transfer entry:
// it adapts *session.Store to the shared transfer core
// (agent-pro/agent/sessiontransfer), keeps dsh-go's data-dir sidecar records in
// step on delete, and re-exports the request/result types and error sentinels
// the HTTP handlers (api/session_transfer.go) and the `dsh-go session` command
// line (run/session.go) speak.
//
// The rules — the deterministic dsh-session-archive/v1 container, the DSH log
// identity/cwd rewrite, the context system/message, attachment placement, path
// validation — live in the shared core, so a Node deepseek-harness adapter can
// reuse them with its own Store implementation.
package sessiontransfer

import (
	"errors"
	"fmt"

	core "github.com/xhd2015/agent-pro/agent/sessiontransfer"
	"github.com/xhd2015/deepseek-harness-go/session"
)

var (
	// ErrNotFound reports a session id the store does not hold.
	ErrNotFound = core.ErrNotFound
	// ErrSessionActive reports a session that is running or whose write lease
	// another process holds.
	ErrSessionActive = core.ErrSessionActive
	// ErrSessionExists reports an import target id that is already taken.
	ErrSessionExists = core.ErrSessionExists
	// ErrArchiveInvalid reports an archive that is incomplete, unreadable or
	// whose content does not match its manifest.
	ErrArchiveInvalid = core.ErrArchiveInvalid
	// ErrCwdMissing reports an import target directory that does not exist and
	// was not asked to be created.
	ErrCwdMissing = core.ErrCwdMissing
	// ErrCwdInvalid reports an import target cwd that is not an absolute path.
	ErrCwdInvalid = core.ErrCwdInvalid
	// ErrPathInvalid reports an archive or export path that is not usable.
	ErrPathInvalid = core.ErrPathInvalid
	// ErrInvalidRequest reports a missing or malformed request field.
	ErrInvalidRequest = core.ErrInvalidRequest
)

// mapStoreError translates the session store's sentinels into the transfer
// core's vocabulary, so an entry layer maps one set of errors.
func mapStoreError(err error) error {
	if err == nil {
		return nil
	}
	switch {
	case errors.Is(err, session.ErrNotFound):
		return fmt.Errorf("%w: %v", core.ErrNotFound, err)
	case errors.Is(err, session.ErrAlreadyOwned):
		return fmt.Errorf("%w: %v", core.ErrSessionActive, err)
	case errors.Is(err, session.ErrSessionExists):
		return fmt.Errorf("%w: %v", core.ErrSessionExists, err)
	case errors.Is(err, session.ErrCwdMissing):
		return fmt.Errorf("%w: %v", core.ErrCwdMissing, err)
	case errors.Is(err, session.ErrCwdInvalid):
		return fmt.Errorf("%w: %v", core.ErrCwdInvalid, err)
	default:
		return err
	}
}
