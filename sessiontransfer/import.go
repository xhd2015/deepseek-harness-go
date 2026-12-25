package sessiontransfer

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// ImportRequest is one complete archive file to materialize as a session.
type ImportRequest struct {
	// Path is the archive file on this machine.
	Path string `json:"path"`
	// Cwd is the working directory the imported session runs in; absolute.
	Cwd string `json:"cwd"`
	// CreateCwd asks for Cwd to be created (MkdirAll) when it does not exist.
	CreateCwd bool `json:"createCwd,omitempty"`
	// SessionID pins the new session id (an idempotent-retry hook for the
	// caller). Empty lets dsh-go mint one.
	SessionID string `json:"sessionId,omitempty"`
}

// ImportResult reports the session that was created.
type ImportResult struct {
	SessionID          string `json:"sessionId"`
	Cwd                string `json:"cwd"`
	CwdChanged         bool   `json:"cwdChanged"`
	ContextInjected    bool   `json:"contextInjected"`
	AttachmentsWritten int    `json:"attachmentsWritten"`
	AttachmentsReused  int    `json:"attachmentsReused"`
	LastSeq            int64  `json:"lastSeq"`
}

// Import creates one session from one complete archive file.
//
// The archive is validated in full before anything is written. Attachments are
// placed into this home's content-addressed store first (storing them is
// harmless if the session creation then fails: a retry reuses them). The session
// directory is published by one rename, so an interrupted import is invisible.
//
// When Cwd differs from the archive's source cwd, the log's cwd fields are
// rewritten and a system/message context event states the move:
//
//	session transferred, cwd changed from <source> to <target>
func Import(ctx context.Context, st *session.Store, home string, req ImportRequest) (ImportResult, error) {
	path := strings.TrimSpace(req.Path)
	if path == "" || !filepath.IsAbs(path) {
		return ImportResult{}, fmt.Errorf("%w: archive path must be absolute", ErrPathInvalid)
	}
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() {
		return ImportResult{}, fmt.Errorf("%w: archive %q is not a readable file", ErrPathInvalid, path)
	}
	cwd := strings.TrimSpace(req.Cwd)
	if cwd == "" || !filepath.IsAbs(cwd) {
		return ImportResult{}, fmt.Errorf("%w: %q", ErrCwdInvalid, req.Cwd)
	}
	cwd = filepath.Clean(cwd)
	if cwdInfo, statErr := os.Stat(cwd); statErr != nil {
		if !os.IsNotExist(statErr) {
			return ImportResult{}, fmt.Errorf("sessiontransfer: inspect cwd: %w", statErr)
		}
		if !req.CreateCwd {
			return ImportResult{}, fmt.Errorf("%w: %s", ErrCwdMissing, cwd)
		}
	} else if !cwdInfo.IsDir() {
		return ImportResult{}, fmt.Errorf("%w: %s is not a directory", ErrCwdInvalid, cwd)
	}

	file, err := os.Open(path)
	if err != nil {
		return ImportResult{}, fmt.Errorf("%w: %v", ErrPathInvalid, err)
	}
	archive, err := DecodeArchive(file)
	_ = file.Close()
	if err != nil {
		return ImportResult{}, err
	}
	header, err := archive.Manifest.HeaderValue()
	if err != nil {
		return ImportResult{}, err
	}
	encoding := session.Compression(archive.Manifest.Encoding)
	sourceCwd := archive.Manifest.SourceCwd
	if sourceCwd == "" {
		sourceCwd = header.Cwd
	}
	newID := ""
	if pinned := strings.TrimSpace(req.SessionID); pinned != "" {
		newID = session.NormalizeSessionID(pinned)
		if newID == "" {
			return ImportResult{}, fmt.Errorf("%w: sessionId is not a valid session id", ErrInvalidRequest)
		}
	}
	if newID == "" {
		newID = session.NormalizeSessionID(session.NewID())
	}
	rewritten, err := session.RewriteLogIdentity(session.RewriteInput{
		Encoding: encoding,
		Header:   header,
		Cwd:      sourceCwd,
		Log:      archive.Log,
		LastSeq:  archive.Manifest.LastSeq,
	}, newID, cwd)
	if err != nil {
		return ImportResult{}, mapStoreError(err)
	}

	written, reused := 0, 0
	for _, attachment := range archive.Attachments {
		id, wrote, storeErr := agent.SaveStoredAttachment(home, attachment.Data)
		if storeErr != nil {
			return ImportResult{}, fmt.Errorf("sessiontransfer: store attachment %s: %w", attachment.ID, storeErr)
		}
		if id != attachment.ID {
			return ImportResult{}, fmt.Errorf("%w: attachment %s hashes to %s", ErrArchiveInvalid, attachment.ID, id)
		}
		if wrote {
			written++
		} else {
			reused++
		}
	}

	contextNote := ""
	if rewritten.CwdChanged {
		from := rewritten.SourceCwd
		if from == "" {
			from = "(none)"
		}
		contextNote = fmt.Sprintf("session transferred, cwd changed from %s to %s", from, cwd)
	}
	opened, err := st.CreateImported(ctx, session.ImportSpec{
		ID:             newID,
		Cwd:            cwd,
		CreateCwd:      req.CreateCwd,
		Encoding:       encoding,
		Header:         rewritten.Header,
		Log:            rewritten.Log,
		ContextMessage: contextNote,
	})
	if err != nil {
		return ImportResult{}, mapStoreError(err)
	}
	lastSeq := opened.LastSeq()
	if err := opened.Close(); err != nil {
		return ImportResult{}, fmt.Errorf("sessiontransfer: close imported session: %w", err)
	}
	st.Forget(newID)
	return ImportResult{
		SessionID:          newID,
		Cwd:                cwd,
		CwdChanged:         rewritten.CwdChanged,
		ContextInjected:    contextNote != "",
		AttachmentsWritten: written,
		AttachmentsReused:  reused,
		LastSeq:            lastSeq,
	}, nil
}

// DefaultImportCwd returns the source cwd an archive records, so a command line
// can default its --cwd to the directory the session came from. ok is false when
// the archive records no cwd.
func DefaultImportCwd(archivePath string) (cwd string, ok bool, err error) {
	manifest, err := ReadManifest(strings.TrimSpace(archivePath))
	if err != nil {
		return "", false, err
	}
	cwd = strings.TrimSpace(manifest.SourceCwd)
	if cwd == "" {
		return "", false, nil
	}
	return cwd, true, nil
}
