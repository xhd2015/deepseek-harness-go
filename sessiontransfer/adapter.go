package sessiontransfer

import (
	"context"

	core "github.com/xhd2015/agent-pro/agent/sessiontransfer"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// dshStore adapts one dsh-go session.Store to the shared transfer core's Store:
// read under the store's write lease, publish atomically, delete with the
// store's lease/trash rules. Everything else (the archive, the log rewrite,
// the context event, attachments, path checks) is the core's.
type dshStore struct {
	st *session.Store
}

func newStoreAdapter(st *session.Store) dshStore { return dshStore{st: st} }

func (a dshStore) ReadArtifact(ctx context.Context, sessionID string) ([]byte, string, error) {
	snapshot, err := a.st.ExportSnapshot(ctx, sessionID)
	if err != nil {
		return nil, "", mapStoreError(err)
	}
	return snapshot.Log, string(snapshot.Encoding), nil
}

func (a dshStore) PublishSession(ctx context.Context, spec core.PublishSpec) error {
	return mapStoreError(a.st.PublishImported(ctx, session.ImportedSpec{
		ID:       spec.ID,
		Cwd:      spec.Cwd,
		Encoding: session.Compression(spec.Encoding),
		Log:      spec.Log,
	}))
}

func (a dshStore) DeleteSession(ctx context.Context, sessionID string) (bool, error) {
	deleted, err := a.st.DeleteSession(ctx, sessionID)
	if err != nil {
		return false, mapStoreError(err)
	}
	return deleted, nil
}
