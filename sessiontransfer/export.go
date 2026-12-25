package sessiontransfer

import (
	"context"
	"os"
	"path/filepath"
	"strings"

	core "github.com/xhd2015/agent-pro/agent/sessiontransfer"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// ExportRequest is one session to write as one archive file.
type ExportRequest = core.ExportRequest

// ExportSummary describes the archive that was written: its path, format, size
// and sha256, how many attachments are inside and which referenced ones were
// missing from this home.
type ExportSummary = core.ExportSummary

// Export writes one complete archive of the session to req.Path.
//
// The rules (the deterministic dsh-session-archive/v1 container, path
// validation, attachment collection, missing-attachment accounting) are the
// shared core's; this only hands it the dsh-go store adapter. A turn running in
// this process is refused by the HTTP entry before this is called; a write lease
// held by another process is ErrSessionActive from the store.
func Export(ctx context.Context, st *session.Store, home string, req ExportRequest) (ExportSummary, error) {
	return core.Export(ctx, newStoreAdapter(st), attachmentHome(home), req)
}

// attachmentHome is the DSH home attachments are read from and written to:
// dsh-go defaults an empty home to ~/.dsh-go.
func attachmentHome(home string) string {
	home = strings.TrimSpace(home)
	if home != "" {
		return home
	}
	userHome, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(userHome, ".dsh-go")
}
