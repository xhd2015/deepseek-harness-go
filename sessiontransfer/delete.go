package sessiontransfer

import (
	"context"

	core "github.com/xhd2015/agent-pro/agent/sessiontransfer"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// DeleteRequest names one session to remove.
type DeleteRequest = core.DeleteRequest

// DeleteResult reports whether the session was there to remove. A session that
// is already absent is a successful delete (AlreadyAbsent), so a retry after a
// lost answer is safe.
type DeleteResult = core.DeleteResult

// Delete removes one session's files and the data-dir records keyed by its id:
// the content-addressed attachments are shared and stay, while the archive set
// entry and the composer draft belong to this session alone and are cleared.
//
// The store removal is the shared core's (the dshStore adapter keeps the
// lease/trash rules); the sidecar records are dsh-go's own data-dir state.
func Delete(ctx context.Context, st *session.Store, home string, req DeleteRequest) (DeleteResult, error) {
	result, err := core.Delete(ctx, newStoreAdapter(st), req)
	if err != nil {
		return DeleteResult{}, err
	}
	pruneArchivedSet(home, result.SessionID)
	removeComposerDraft(home, result.SessionID)
	return result, nil
}
