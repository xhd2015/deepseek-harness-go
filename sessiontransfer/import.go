package sessiontransfer

import (
	"context"

	core "github.com/xhd2015/agent-pro/agent/sessiontransfer"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// ImportRequest is one complete archive file to materialize as a session.
type ImportRequest = core.ImportRequest

// ImportResult reports the session that was created.
type ImportResult = core.ImportResult

// Import creates one session from one complete archive file.
//
// The shared core owns the archive validation, the cwd rewrite and context
// system/message, attachment placement and the pinned-id retry hook; the
// dshStore adapter owns the store (atomic publish under the session id's lock).
func Import(ctx context.Context, st *session.Store, home string, req ImportRequest) (ImportResult, error) {
	return core.Import(ctx, newStoreAdapter(st), attachmentHome(home), req)
}

// DefaultImportCwd returns the source cwd an archive records, so a command line
// can default its --cwd to the directory the session came from. ok is false when
// the archive records no cwd.
func DefaultImportCwd(archivePath string) (cwd string, ok bool, err error) {
	return core.DefaultImportCwd(archivePath)
}
