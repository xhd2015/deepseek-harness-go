package sessiontransfer

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// ExportRequest is one session to write as one archive file.
type ExportRequest struct {
	SessionID string `json:"sessionId"`
	Path      string `json:"path"`
}

// ExportSummary describes the archive that was written: its path, format, size
// and sha256, how many attachments are inside and which referenced ones were
// missing from this home.
type ExportSummary struct {
	SessionID          string   `json:"sessionId"`
	Path               string   `json:"path"`
	Format             string   `json:"format"`
	Compression        string   `json:"compression"`
	Size               int64    `json:"size"`
	SHA256             string   `json:"sha256"`
	Attachments        int      `json:"attachments"`
	MissingAttachments []string `json:"missingAttachments"`
}

// Export writes one complete archive of the session to req.Path.
//
// It rewrites an existing file atomically (temp file in the same directory, then
// rename) and accepts any absolute path whose parent directory exists. A turn
// running in this process is refused by the HTTP entry before this is called; a
// write lease held by another process is ErrSessionActive from the store.
func Export(ctx context.Context, st *session.Store, home string, req ExportRequest) (ExportSummary, error) {
	id := strings.TrimSpace(req.SessionID)
	if id == "" {
		return ExportSummary{}, fmt.Errorf("%w: sessionId is required", ErrInvalidRequest)
	}
	path, err := cleanExportPath(req.Path)
	if err != nil {
		return ExportSummary{}, err
	}
	snapshot, err := st.ExportSnapshot(ctx, id)
	if err != nil {
		return ExportSummary{}, mapStoreError(err)
	}
	headerLine, err := session.EncodeHeader(snapshot.Header)
	if err != nil {
		return ExportSummary{}, fmt.Errorf("sessiontransfer: encode header: %w", err)
	}
	manifest := Manifest{
		Format:          FormatV1,
		Compression:     CompressionGzip,
		Encoding:        string(snapshot.Encoding),
		SourceSessionID: snapshot.ID,
		SourceCwd:       snapshot.Cwd,
		LastSeq:         snapshot.LastSeq,
		Header:          headerLine,
		Attachments:     []Attachment{},
	}
	var objects []AttachmentObject
	for _, attachmentID := range AttachmentIDs(snapshot.Events) {
		data, loadErr := agent.LoadStoredAttachment(home, attachmentID)
		if loadErr == nil {
			sum := sha256.Sum256(data)
			if "sha256:"+hex.EncodeToString(sum[:]) != attachmentID {
				loadErr = fmt.Errorf("object content does not match its id")
			}
		}
		if loadErr != nil {
			manifest.MissingAttachments = append(manifest.MissingAttachments, attachmentID)
			continue
		}
		manifest.Attachments = append(manifest.Attachments, Attachment{ID: attachmentID, Size: int64(len(data))})
		objects = append(objects, AttachmentObject{ID: attachmentID, Data: data})
	}
	sort.Strings(manifest.MissingAttachments)

	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, ".dsh-export-*")
	if err != nil {
		return ExportSummary{}, fmt.Errorf("%w: %v", ErrPathInvalid, err)
	}
	tmpName := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}
	size, digest, err := EncodeArchive(tmp, manifest, snapshot.Log, objects)
	if err != nil {
		cleanup()
		return ExportSummary{}, err
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return ExportSummary{}, fmt.Errorf("sessiontransfer: sync archive: %w", err)
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return ExportSummary{}, fmt.Errorf("sessiontransfer: close archive: %w", err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return ExportSummary{}, fmt.Errorf("%w: publish archive: %v", ErrPathInvalid, err)
	}
	missing := manifest.MissingAttachments
	if missing == nil {
		missing = []string{}
	}
	return ExportSummary{
		SessionID:          snapshot.ID,
		Path:               path,
		Format:             FormatV1,
		Compression:        CompressionGzip,
		Size:               size,
		SHA256:             digest,
		Attachments:        len(objects),
		MissingAttachments: missing,
	}, nil
}

// cleanExportPath validates an export target: absolute, a parent directory that
// exists, and not itself a directory.
func cleanExportPath(raw string) (string, error) {
	path := strings.TrimSpace(raw)
	if path == "" || !filepath.IsAbs(path) {
		return "", fmt.Errorf("%w: export path must be absolute", ErrPathInvalid)
	}
	dir := filepath.Dir(path)
	if info, err := os.Stat(dir); err != nil || !info.IsDir() {
		return "", fmt.Errorf("%w: export directory does not exist: %s", ErrPathInvalid, dir)
	}
	if info, err := os.Stat(path); err == nil && info.IsDir() {
		return "", fmt.Errorf("%w: export path is a directory: %s", ErrPathInvalid, path)
	}
	return path, nil
}
