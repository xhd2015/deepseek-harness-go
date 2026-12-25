package sessiontransfer

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// The dsh-go data directory keeps two records keyed by a session id that belong
// to that session alone: the archive set (archived-sessions.json) and the
// composer draft. Deleting a session clears them so a later id reuse cannot
// open onto the deleted conversation's records. They are dsh-go's own state, not
// session storage, so the shared transfer core does not know about them.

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
