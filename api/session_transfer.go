package api

import (
	"context"
	"encoding/json"
	"errors"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/mux"
	"github.com/xhd2015/deepseek-harness-go/sessiontransfer"
)

// Session transfer: the three file-level methods a session travels by.
//
// dsh-go's unit of transfer is one complete .tar.gz file on this machine. The
// agent-pro adapter on the other side turns the file into a stream, chunks it,
// records progress and retries by its own operation id; none of that is
// dsh-go's concern. The handlers here only adapt JSON arguments to the
// sessiontransfer package and map its errors to gateway codes.

const (
	// CodeSessionExists is the refusal for importing onto a taken session id.
	CodeSessionExists = "session/already-exists"
	// CodeArchiveInvalid is the refusal for an archive that does not validate.
	CodeArchiveInvalid = "session/import-archive-invalid"
	// CodeCwdMissing is the refusal for an import target directory that does
	// not exist when the caller did not ask to create it.
	CodeCwdMissing = "session/cwd-missing"
	// CodeCwdInvalid is the refusal for a cwd that is not an absolute directory.
	CodeCwdInvalid = "session/cwd-invalid"
	// CodePathInvalid is the refusal for an archive or export path that cannot
	// be used.
	CodePathInvalid = "session/path-invalid"
)

// exportSession answers session/export: write one complete archive of the
// session to the given absolute path and answer its descriptor.
func (s *Service) exportSession(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
		Path      string `json:"path"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	sessionID := strings.TrimSpace(request.SessionID)
	if sessionID == "" {
		return nil, fail(CodeBadRequest, "sessionId is required")
	}
	if busy := s.sessionBusyFailure(sessionID); busy != nil {
		return nil, busy
	}
	summary, err := sessiontransfer.Export(context.Background(), s.cfg.Store, s.transferHome(), sessiontransfer.ExportRequest{
		SessionID: sessionID,
		Path:      request.Path,
	})
	if err != nil {
		return nil, transferFailure(err)
	}
	return summary, nil
}

// importSession answers session/import: materialize one session from one
// complete archive file.
func (s *Service) importSession(args json.RawMessage) (any, error) {
	if s.draining() {
		return nil, fail(CodeShuttingDown, "server is shutting down; no new sessions until it restarts")
	}
	var request struct {
		Path      string `json:"path"`
		Cwd       string `json:"cwd"`
		CreateCwd bool   `json:"createCwd"`
		SessionID string `json:"sessionId"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	result, err := sessiontransfer.Import(context.Background(), s.cfg.Store, s.transferHome(), sessiontransfer.ImportRequest{
		Path:      request.Path,
		Cwd:       request.Cwd,
		CreateCwd: request.CreateCwd,
		SessionID: request.SessionID,
	})
	if err != nil {
		return nil, transferFailure(err)
	}
	return result, nil
}

// deleteSession answers session/delete: remove one session's files.
func (s *Service) deleteSession(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	sessionID := strings.TrimSpace(request.SessionID)
	if sessionID == "" {
		return nil, fail(CodeBadRequest, "sessionId is required")
	}
	if busy := s.sessionBusyFailure(sessionID); busy != nil {
		return nil, busy
	}
	result, err := sessiontransfer.Delete(context.Background(), s.cfg.Store, s.transferHome(), sessiontransfer.DeleteRequest{SessionID: sessionID})
	if err != nil {
		return nil, transferFailure(err)
	}
	// The core already wrote the sidecar files; keep this process's own caches
	// of them in step, because they are the only in-memory copies.
	if s.archived != nil && s.archived.contains(result.SessionID) {
		_ = s.archived.remove(result.SessionID)
	}
	s.drafts.Delete(result.SessionID)
	return result, nil
}

// transferHome is the data directory the file-level transfer reads and writes:
// attachments and the sidecar records (archive set, drafts) live under the
// harness home the runner was given.
func (s *Service) transferHome() string {
	if home := strings.TrimSpace(s.cfg.DSHHome); home != "" {
		return home
	}
	return strings.TrimSpace(s.cfg.DataDir)
}

// sessionBusyFailure is the refusal for a session with a turn in flight, in the
// same shape workspace/archiveSession answers.
func (s *Service) sessionBusyFailure(sessionID string) error {
	if s.cfg.Runner == nil || !s.cfg.Runner.Busy(sessionID) {
		return nil
	}
	return &mux.Failure{
		Code:    CodeSessionActive,
		Message: "session is running; wait for it to finish or ask it to stop",
		Details: map[string]any{
			"sessionId": sessionID,
			"activity":  []string{"working"},
		},
	}
}

// transferFailure maps sessiontransfer's sentinels onto gateway codes.
func transferFailure(err error) error {
	switch {
	case err == nil:
		return nil
	case errors.Is(err, sessiontransfer.ErrNotFound):
		return fail(CodeNotFound, err.Error())
	case errors.Is(err, sessiontransfer.ErrSessionActive):
		return &mux.Failure{
			Code:    CodeSessionActive,
			Message: err.Error(),
			Details: map[string]any{"activity": []string{"working"}},
		}
	case errors.Is(err, sessiontransfer.ErrSessionExists):
		return fail(CodeSessionExists, err.Error())
	case errors.Is(err, sessiontransfer.ErrArchiveInvalid):
		return fail(CodeArchiveInvalid, err.Error())
	case errors.Is(err, sessiontransfer.ErrCwdMissing):
		return fail(CodeCwdMissing, err.Error())
	case errors.Is(err, sessiontransfer.ErrCwdInvalid):
		return fail(CodeCwdInvalid, err.Error())
	case errors.Is(err, sessiontransfer.ErrPathInvalid):
		return fail(CodePathInvalid, err.Error())
	case errors.Is(err, sessiontransfer.ErrInvalidRequest):
		return fail(CodeBadRequest, err.Error())
	default:
		return fail(CodeInternal, err.Error())
	}
}
