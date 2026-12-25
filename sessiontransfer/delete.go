package sessiontransfer

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// DeleteRequest names one session to remove.
type DeleteRequest struct {
	SessionID string `json:"sessionId"`
}

// DeleteResult reports whether the session was there to remove. A session that
// is already absent is a successful delete (AlreadyAbsent), so a retry after a
// lost answer is safe.
type DeleteResult struct {
	SessionID     string `json:"sessionId"`
	Deleted       bool   `json:"deleted"`
	AlreadyAbsent bool   `json:"alreadyAbsent"`
}

// Delete removes one session's files and the data-dir records keyed by its id:
// the content-addressed attachments are shared and stay, while the archive set
// entry and the composer draft belong to this session alone and are cleared.
//
// A session this process has open is closed first; a session running in this
// process is refused by the HTTP entry, and a lease held by another process is
// ErrSessionActive here.
func Delete(ctx context.Context, st *session.Store, home string, req DeleteRequest) (DeleteResult, error) {
	id := strings.TrimSpace(req.SessionID)
	if id == "" {
		return DeleteResult{}, fmt.Errorf("%w: sessionId is required", ErrInvalidRequest)
	}
	normalized := session.NormalizeSessionID(id)
	deleted, err := st.DeleteSession(ctx, normalized)
	if err != nil {
		return DeleteResult{}, mapStoreError(err)
	}
	pruneArchivedSet(home, normalized)
	removeComposerDraft(home, normalized)
	return DeleteResult{SessionID: normalized, Deleted: deleted, AlreadyAbsent: !deleted}, nil
}

const (
	archivedSetFileName = "archived-sessions.json"
	draftsDirPath       = "storages/session_composer_drafts/drafts"
)

// pruneArchivedSet drops one session id from the data dir's archive set. The
// file is best-effort: a missing or unreadable set leaves nothing to prune, and
// dsh-go's own archive read prunes a stale id when it meets one.
func pruneArchivedSet(home, sessionID string) {
	if strings.TrimSpace(home) == "" {
		return
	}
	path := filepath.Join(home, archivedSetFileName)
	raw, err := os.ReadFile(path)
	if err != nil {
		return
	}
	var file struct {
		ArchivedSessionIDs []string `json:"archivedSessionIds"`
	}
	if err := json.Unmarshal(raw, &file); err != nil {
		return
	}
	kept := make([]string, 0, len(file.ArchivedSessionIDs))
	seen := map[string]bool{}
	changed := false
	for _, id := range file.ArchivedSessionIDs {
		if id == sessionID || seen[id] {
			changed = true
			continue
		}
		seen[id] = true
		kept = append(kept, id)
	}
	if !changed {
		return
	}
	sort.Strings(kept)
	body, err := json.MarshalIndent(map[string]any{"archivedSessionIds": kept}, "", "  ")
	if err != nil {
		return
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, append(body, '\n'), 0o644); err != nil {
		return
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
	}
}

// removeComposerDraft drops the composer draft file saved for a session id.
func removeComposerDraft(home, sessionID string) {
	if strings.TrimSpace(home) == "" {
		return
	}
	path := filepath.Join(home, filepath.FromSlash(draftsDirPath), sessionID+".json")
	_ = os.Remove(path)
}
