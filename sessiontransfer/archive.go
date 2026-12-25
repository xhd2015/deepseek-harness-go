package sessiontransfer

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// One session travels as one complete gzip-compressed tar (.tar.gz):
//
//	manifest.json        this package's Manifest
//	session.log          the exact session artifact bytes (zstd frames or jsonl)
//	attachments/<hex>    the raw bytes of every attachment the log references
//
// The archive is deterministic: the same manifest, log and attachments always
// encode to the same bytes (sorted names, zero timestamps, no gzip header time
// or filename), so sha256 identifies one snapshot of one session.
const (
	// FormatV1 names the archive format this package writes and reads.
	FormatV1 = "dsh-session-archive/v1"
	// CompressionGzip is the container encoding recorded in the manifest.
	CompressionGzip = "gzip"

	manifestName   = "manifest.json"
	logName        = "session.log"
	attachmentsDir = "attachments/"
)

const (
	maxManifestBytes   = 4 << 20
	maxAttachmentBytes = 256 << 20
	maxLogBytes        = 2 << 30
)

// Attachment is one referenced attachment recorded in the manifest. Its ID is
// "sha256:<hex>" and its Size is the raw object's byte length.
type Attachment struct {
	ID   string `json:"id"`
	Size int64  `json:"size"`
}

// Manifest is manifest.json inside an archive. Header is the source session's
// header line, kept as encoded JSON so the session package's own validation
// (HeaderValue) accepts exactly what the store would accept.
type Manifest struct {
	Format             string          `json:"format"`
	Compression        string          `json:"compression"`
	Encoding           string          `json:"encoding"`
	SourceSessionID    string          `json:"sourceSessionId"`
	SourceCwd          string          `json:"sourceCwd,omitempty"`
	LastSeq            int64           `json:"lastSeq"`
	Header             json.RawMessage `json:"header"`
	Attachments        []Attachment    `json:"attachments"`
	MissingAttachments []string        `json:"missingAttachments,omitempty"`
}

// HeaderValue decodes the manifest's header through the session package's own
// validation, so an archive cannot carry a header the store would refuse.
func (m Manifest) HeaderValue() (session.Header, error) {
	if len(bytes.TrimSpace(m.Header)) == 0 {
		return session.Header{}, fmt.Errorf("%w: manifest has no header", ErrArchiveInvalid)
	}
	header, err := session.DecodeHeader(m.Header)
	if err != nil {
		return session.Header{}, fmt.Errorf("%w: manifest header: %v", ErrArchiveInvalid, err)
	}
	return header, nil
}

// AttachmentObject is one attachment's bytes carried inside an archive.
type AttachmentObject struct {
	ID   string // "sha256:<hex>"
	Data []byte
}

// Archive is one decoded archive.
type Archive struct {
	Manifest    Manifest
	Log         []byte
	Attachments []AttachmentObject
}

var (
	hexDigestPattern = regexp.MustCompile(`^[0-9a-f]{64}$`)
	// attachmentIDPattern finds every content-addressed attachment reference
	// inside event data. Matching the serialized JSON keeps the scan independent
	// of each event type's schema.
	attachmentIDPattern = regexp.MustCompile(`sha256:[0-9a-f]{64}`)
)

// AttachmentIDs returns the distinct attachment ids referenced by the session's
// events, sorted.
func AttachmentIDs(events []session.Event) []string {
	seen := map[string]struct{}{}
	for _, event := range events {
		for _, id := range attachmentIDPattern.FindAllString(string(event.Data), -1) {
			seen[id] = struct{}{}
		}
	}
	ids := make([]string, 0, len(seen))
	for id := range seen {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

// attachmentHex validates one attachment id and returns its 64-digit hex.
func attachmentHex(id string) (string, error) {
	if !strings.HasPrefix(id, "sha256:") {
		return "", fmt.Errorf("%w: attachment id %q is not content-addressed", ErrArchiveInvalid, id)
	}
	digest := strings.TrimPrefix(id, "sha256:")
	if !hexDigestPattern.MatchString(digest) {
		return "", fmt.Errorf("%w: attachment id %q is not a sha256 digest", ErrArchiveInvalid, id)
	}
	return digest, nil
}

// countWriter counts the bytes written through it.
type countWriter struct{ n int64 }

func (c *countWriter) Write(p []byte) (int, error) {
	c.n += int64(len(p))
	return len(p), nil
}

// EncodeArchive writes one archive as a deterministic gzip-compressed tar to w
// and returns the number of bytes written and their sha256 hex digest.
func EncodeArchive(w io.Writer, manifest Manifest, log []byte, attachments []AttachmentObject) (int64, string, error) {
	manifest.Attachments = append([]Attachment(nil), manifest.Attachments...)
	sort.Slice(manifest.Attachments, func(i, j int) bool { return manifest.Attachments[i].ID < manifest.Attachments[j].ID })
	objects := append([]AttachmentObject(nil), attachments...)
	sort.Slice(objects, func(i, j int) bool { return objects[i].ID < objects[j].ID })
	if manifest.Attachments == nil {
		manifest.Attachments = []Attachment{}
	}
	manifestBytes, err := json.Marshal(manifest)
	if err != nil {
		return 0, "", fmt.Errorf("sessiontransfer: encode manifest: %w", err)
	}
	digest := sha256.New()
	counter := &countWriter{}
	mw := io.MultiWriter(w, digest, counter)
	gz, err := gzip.NewWriterLevel(mw, gzip.BestCompression)
	if err != nil {
		return 0, "", err
	}
	tw := tar.NewWriter(gz)
	writeEntry := func(name string, data []byte) error {
		header := &tar.Header{
			Name:     name,
			Mode:     0o600,
			Size:     int64(len(data)),
			ModTime:  time.Time{},
			Typeflag: tar.TypeReg,
			Format:   tar.FormatUSTAR,
		}
		if err := tw.WriteHeader(header); err != nil {
			return err
		}
		if _, err := tw.Write(data); err != nil {
			return err
		}
		return nil
	}
	if err := writeEntry(manifestName, manifestBytes); err != nil {
		return 0, "", fmt.Errorf("sessiontransfer: write manifest: %w", err)
	}
	if err := writeEntry(logName, log); err != nil {
		return 0, "", fmt.Errorf("sessiontransfer: write log: %w", err)
	}
	for _, object := range objects {
		hexID, err := attachmentHex(object.ID)
		if err != nil {
			return 0, "", err
		}
		if err := writeEntry(attachmentsDir+hexID, object.Data); err != nil {
			return 0, "", fmt.Errorf("sessiontransfer: write attachment %s: %w", object.ID, err)
		}
	}
	if err := tw.Close(); err != nil {
		return 0, "", fmt.Errorf("sessiontransfer: close archive: %w", err)
	}
	if err := gz.Close(); err != nil {
		return 0, "", fmt.Errorf("sessiontransfer: close archive: %w", err)
	}
	return counter.n, hex.EncodeToString(digest.Sum(nil)), nil
}

// readEntry reads one tar entry, refusing anything past limit bytes.
func readEntry(r io.Reader, limit int64) ([]byte, error) {
	data, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, fmt.Errorf("%w: read entry: %v", ErrArchiveInvalid, err)
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("%w: entry exceeds %d bytes", ErrArchiveInvalid, limit)
	}
	return data, nil
}

// parseManifest validates every field of a manifest that the import depends on.
func parseManifest(raw []byte) (Manifest, error) {
	var manifest Manifest
	if err := json.Unmarshal(raw, &manifest); err != nil {
		return Manifest{}, fmt.Errorf("%w: manifest: %v", ErrArchiveInvalid, err)
	}
	if manifest.Format != FormatV1 {
		return Manifest{}, fmt.Errorf("%w: manifest format %q is not %q", ErrArchiveInvalid, manifest.Format, FormatV1)
	}
	if manifest.Compression != CompressionGzip {
		return Manifest{}, fmt.Errorf("%w: manifest compression %q is not %q", ErrArchiveInvalid, manifest.Compression, CompressionGzip)
	}
	switch session.Compression(manifest.Encoding) {
	case session.CompressionZstd, session.CompressionNone:
	default:
		return Manifest{}, fmt.Errorf("%w: manifest encoding %q is not a session encoding", ErrArchiveInvalid, manifest.Encoding)
	}
	if strings.TrimSpace(manifest.SourceSessionID) == "" {
		return Manifest{}, fmt.Errorf("%w: manifest has no source session id", ErrArchiveInvalid)
	}
	header, err := manifest.HeaderValue()
	if err != nil {
		return Manifest{}, err
	}
	if session.NormalizeSessionID(header.ID) != session.NormalizeSessionID(manifest.SourceSessionID) {
		return Manifest{}, fmt.Errorf("%w: manifest header id %q does not match source session %q", ErrArchiveInvalid, header.ID, manifest.SourceSessionID)
	}
	if manifest.SourceCwd != "" && !filepath.IsAbs(manifest.SourceCwd) {
		return Manifest{}, fmt.Errorf("%w: manifest source cwd %q is not absolute", ErrArchiveInvalid, manifest.SourceCwd)
	}
	seen := map[string]bool{}
	for _, attachment := range manifest.Attachments {
		if _, err := attachmentHex(attachment.ID); err != nil {
			return Manifest{}, err
		}
		if seen[attachment.ID] {
			return Manifest{}, fmt.Errorf("%w: manifest lists attachment %s twice", ErrArchiveInvalid, attachment.ID)
		}
		if attachment.Size < 0 {
			return Manifest{}, fmt.Errorf("%w: manifest attachment %s has a negative size", ErrArchiveInvalid, attachment.ID)
		}
		seen[attachment.ID] = true
	}
	for _, id := range manifest.MissingAttachments {
		if _, err := attachmentHex(id); err != nil {
			return Manifest{}, err
		}
		if seen[id] {
			return Manifest{}, fmt.Errorf("%w: attachment %s is listed both present and missing", ErrArchiveInvalid, id)
		}
	}
	if manifest.Attachments == nil {
		manifest.Attachments = []Attachment{}
	}
	return manifest, nil
}

// DecodeArchive reads and validates one complete archive. The container, the
// manifest, the entry names, every attachment content digest and the agreement
// between the manifest's attachment list and the carried objects are all
// checked; anything off is ErrArchiveInvalid.
func DecodeArchive(r io.Reader) (Archive, error) {
	gz, err := gzip.NewReader(r)
	if err != nil {
		return Archive{}, fmt.Errorf("%w: %v", ErrArchiveInvalid, err)
	}
	defer gz.Close()
	tr := tar.NewReader(gz)
	var (
		haveManifest bool
		haveLog      bool
		manifestRaw  []byte
		logBytes     []byte
		entries      = map[string][]byte{}
	)
	for {
		header, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return Archive{}, fmt.Errorf("%w: %v", ErrArchiveInvalid, err)
		}
		if header.Typeflag != tar.TypeReg && header.Typeflag != tar.TypeRegA {
			return Archive{}, fmt.Errorf("%w: entry %q is not a regular file", ErrArchiveInvalid, header.Name)
		}
		name := header.Name
		switch {
		case name == manifestName:
			if haveManifest {
				return Archive{}, fmt.Errorf("%w: duplicate %s", ErrArchiveInvalid, manifestName)
			}
			data, err := readEntry(tr, maxManifestBytes)
			if err != nil {
				return Archive{}, err
			}
			manifestRaw = data
			haveManifest = true
		case name == logName:
			if haveLog {
				return Archive{}, fmt.Errorf("%w: duplicate %s", ErrArchiveInvalid, logName)
			}
			data, err := readEntry(tr, maxLogBytes)
			if err != nil {
				return Archive{}, err
			}
			logBytes = data
			haveLog = true
		case strings.HasPrefix(name, attachmentsDir):
			digest := strings.TrimPrefix(name, attachmentsDir)
			if !hexDigestPattern.MatchString(digest) {
				return Archive{}, fmt.Errorf("%w: attachment entry %q is not named by its sha256", ErrArchiveInvalid, name)
			}
			if _, dup := entries[digest]; dup {
				return Archive{}, fmt.Errorf("%w: duplicate attachment %s", ErrArchiveInvalid, digest)
			}
			data, err := readEntry(tr, maxAttachmentBytes)
			if err != nil {
				return Archive{}, err
			}
			entries[digest] = data
		default:
			return Archive{}, fmt.Errorf("%w: unexpected entry %q", ErrArchiveInvalid, name)
		}
	}
	if !haveManifest {
		return Archive{}, fmt.Errorf("%w: archive has no %s", ErrArchiveInvalid, manifestName)
	}
	if !haveLog {
		return Archive{}, fmt.Errorf("%w: archive has no %s", ErrArchiveInvalid, logName)
	}
	manifest, err := parseManifest(manifestRaw)
	if err != nil {
		return Archive{}, err
	}
	objects := make([]AttachmentObject, 0, len(manifest.Attachments))
	for _, attachment := range manifest.Attachments {
		digest, err := attachmentHex(attachment.ID)
		if err != nil {
			return Archive{}, err
		}
		data, ok := entries[digest]
		if !ok {
			return Archive{}, fmt.Errorf("%w: attachment %s is listed but not in the archive", ErrArchiveInvalid, attachment.ID)
		}
		sum := sha256.Sum256(data)
		if hex.EncodeToString(sum[:]) != digest {
			return Archive{}, fmt.Errorf("%w: attachment %s content does not match its id", ErrArchiveInvalid, attachment.ID)
		}
		if int64(len(data)) != attachment.Size {
			return Archive{}, fmt.Errorf("%w: attachment %s size %d does not match the manifest's %d", ErrArchiveInvalid, attachment.ID, len(data), attachment.Size)
		}
		delete(entries, digest)
		objects = append(objects, AttachmentObject{ID: attachment.ID, Data: data})
	}
	for digest := range entries {
		return Archive{}, fmt.Errorf("%w: attachment %s is in the archive but not listed in the manifest", ErrArchiveInvalid, digest)
	}
	return Archive{Manifest: manifest, Log: logBytes, Attachments: objects}, nil
}

// ReadManifest reads just the manifest of an archive file, without decoding or
// verifying the rest of it. It exists for callers that need a default (the CLI's
// default import cwd).
func ReadManifest(path string) (Manifest, error) {
	file, err := os.Open(path)
	if err != nil {
		return Manifest{}, fmt.Errorf("%w: %v", ErrPathInvalid, err)
	}
	defer file.Close()
	gz, err := gzip.NewReader(file)
	if err != nil {
		return Manifest{}, fmt.Errorf("%w: %v", ErrArchiveInvalid, err)
	}
	defer gz.Close()
	tr := tar.NewReader(gz)
	for {
		header, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return Manifest{}, fmt.Errorf("%w: %v", ErrArchiveInvalid, err)
		}
		if header.Name != manifestName {
			continue
		}
		data, err := readEntry(tr, maxManifestBytes)
		if err != nil {
			return Manifest{}, err
		}
		return parseManifest(data)
	}
	return Manifest{}, fmt.Errorf("%w: archive has no %s", ErrArchiveInvalid, manifestName)
}
