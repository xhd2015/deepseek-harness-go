package api

// Prompt images travel as bytes from the caller and land in the log as an
// attachment reference.
//
// The shape is DSH's (packages/llm/llm-deepseek/src/images.ts): the durable
// history holds `{type:"image", attachment:{attachmentId, mediaType, name}}`,
// the bytes live once in the content-addressed store, and the request is built
// from those references. Inlining base64 instead would grow the log by one copy
// of the image per turn AND re-send every past image on every request, because
// the history is rebuilt from these same events.

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// maxPromptImageBytes bounds one inline image. Generous for a screenshot and
// small enough that a mis-typed base64 blob cannot fill the store.
const maxPromptImageBytes = 20 << 20

// maxPromptImagesPerMessage bounds how many images one prompt may carry.
//
// The history is rebuilt per request and every retained image is read back, so an
// unbounded count turns one send into an N-image request plus N reads on every
// later turn. The same two bounds DSH applies to a request apply here, at the
// point where the images enter the log.
const maxPromptImagesPerMessage = 10

// storePromptImage validates one image part, writes its bytes to the attachment
// store and returns the reference that belongs in the log.
func (s *Service) storePromptImage(part agent.ContentPart) (agent.ContentPart, error) {
	data, mediaType, err := decodePromptImage(part)
	if err != nil {
		return agent.ContentPart{}, err
	}
	attachmentID, err := s.storeAttachment(data)
	if err != nil {
		return agent.ContentPart{}, fail(CodeInternal, fmt.Sprintf("store prompt image: %v", err))
	}
	return agent.ContentPart{
		Type:      "image",
		MediaType: mediaType,
		Name:      strings.TrimSpace(part.Name),
		// The bytes are gone from the log from here on; the attachment is what
		// the next turn reads. agent/history.go turns this back into llm.Image.
		AttachmentID: attachmentID,
	}, nil
}

// decodePromptImage accepts either a `data:` URL or a bare base64 payload, which
// is what the two callers of this RPC already send.
func decodePromptImage(part agent.ContentPart) ([]byte, string, error) {
	raw := strings.TrimSpace(part.Data)
	if raw == "" {
		return nil, "", fail(CodeBadRequest, "image part needs data")
	}
	mediaType := strings.ToLower(strings.TrimSpace(part.MediaType))
	if strings.HasPrefix(raw, "data:") {
		comma := strings.Index(raw, ",")
		if comma < 0 {
			return nil, "", fail(CodeBadRequest, "image data URL has no payload")
		}
		header := raw[len("data:"):comma]
		raw = raw[comma+1:]
		if semi := strings.Index(header, ";"); semi >= 0 {
			header = header[:semi]
		}
		if mediaType == "" {
			mediaType = strings.ToLower(header)
		}
	}
	data, err := base64.StdEncoding.DecodeString(raw)
	if err != nil {
		return nil, "", fail(CodeBadRequest, "image data is not valid base64")
	}
	if len(data) == 0 {
		return nil, "", fail(CodeBadRequest, "image data is empty")
	}
	if len(data) > maxPromptImageBytes {
		return nil, "", fail(CodeBadRequest, fmt.Sprintf(
			"image is %d bytes; the limit is %d", len(data), maxPromptImageBytes))
	}
	// The bytes decide, not the claim. A caller that mislabels a PDF as image/png
	// would otherwise get it into the history, where every later turn reads it
	// back and hands it to a model that cannot decode it. The sniffed type wins
	// over the stated one.
	sniffed := sniffImageMediaType(data)
	if sniffed == "" {
		return nil, "", fail(CodeBadRequest,
			"image data is not a decodable image (png, jpeg, gif or webp)")
	}
	return data, sniffed, nil
}

// storeAttachment writes bytes to the content-addressed store and returns the
// attachment id the log records.
//
// It mirrors agent.ToolExecutor's writer rather than calling it: that one hangs
// off a session's tool executor, and a prompt has no session tools yet.
func (s *Service) storeAttachment(data []byte) (string, error) {
	home := strings.TrimSpace(s.cfg.DSHHome)
	if home == "" {
		home = strings.TrimSpace(s.cfg.DataDir)
	}
	if home == "" {
		userHome, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		home = filepath.Join(userHome, ".dsh-go")
	}
	digest := sha256.Sum256(data)
	encoded := hex.EncodeToString(digest[:])
	dir := filepath.Join(home, "attachments", "v1", "objects", encoded[:2])
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	path := filepath.Join(dir, encoded)
	// Content addressing makes a repeat write a no-op, which is the dedup the
	// store is for: the same screenshot sent twice is one object.
	if existing, err := os.ReadFile(path); err == nil && bytes.Equal(existing, data) {
		return "sha256:" + encoded, nil
	}
	tmp, err := os.CreateTemp(dir, ".tmp-*")
	if err != nil {
		return "", err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return "", err
	}
	if err := tmp.Close(); err != nil {
		return "", err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return "", err
	}
	return "sha256:" + encoded, nil
}

// sniffImageMediaType reports the image type of a blob, or "" when it is not an
// image this backend can hand to a model.
func sniffImageMediaType(data []byte) string {
	// http.DetectContentType is already a dependency of this package's peers and
	// answers exactly this question for the four types a model accepts.
	switch http.DetectContentType(data) {
	case "image/png":
		return "image/png"
	case "image/jpeg":
		return "image/jpeg"
	case "image/gif":
		return "image/gif"
	case "image/webp":
		return "image/webp"
	}
	return ""
}

// sessionRoute resolves the model route a session will use, for the capability
// check. A missing catalog or an unresolvable pick reports !ok: the prompt then
// proceeds and the provider answers, which is what happened before this check
// existed.
func (s *Service) sessionRoute(sessionID string) (modelconfig.Route, bool) {
	runner := s.cfg.Runner
	if runner == nil {
		return modelconfig.Route{}, false
	}
	catalog := runner.Catalog()
	if catalog == nil {
		return modelconfig.Route{}, false
	}
	// The session's own pick, not the catalog default: a text-only model chosen
	// for one conversation must refuse an image even when the default route can
	// read one. The pick is the newest selection event, the same rule the runner
	// applies when it starts a turn.
	selection := catalog.Default
	if sess, err := s.cfg.Store.Open(sessionID); err == nil && sess != nil {
		if picked, ok := lastModelSelection(sess.Events(session.EventModelSelection)); ok {
			if _, err := catalog.Resolve(picked); err == nil {
				selection = picked
			}
		}
	}
	route, err := catalog.Resolve(selection)
	if err != nil {
		return modelconfig.Route{}, false
	}
	return route, true
}

// lastModelSelection is the newest selection the log recorded.
func lastModelSelection(events []session.Event) (modelconfig.Selection, bool) {
	var (
		selection modelconfig.Selection
		seq       int64 = -1
		found     bool
	)
	for _, event := range events {
		if event.Type != session.EventModelSelection || event.Seq <= seq {
			continue
		}
		var stored session.ModelSelection
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			continue
		}
		selection = modelconfig.Selection{
			Provider:        stored.Provider,
			Model:           stored.Model,
			ReasoningEffort: stored.ReasoningEffort,
		}
		seq = event.Seq
		found = true
	}
	return selection, found
}
