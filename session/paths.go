package session

import "github.com/xhd2015/agent-pro/agent/dsh/sessionlayout"

// The DSH session layout knowledge (compression names, generation file names,
// project keys, session dirs and id normalization) lives in the shared
// session layout core (agent-pro/agent/dsh/sessionlayout). These aliases and
// delegates keep this package's API unchanged.

// Compression is the physical encoding of a session artifact.
type Compression = sessionlayout.Compression

const (
	// CompressionZstd is the DeepSeek Harness default: concatenated,
	// checksummed Zstandard frames named session.vN.jsonl.zstd.
	CompressionZstd = sessionlayout.CompressionZstd
	// CompressionNone is plain JSONL named session.vN.jsonl.
	CompressionNone = sessionlayout.CompressionNone
)

const (
	// FormatVersion is the generation this store writes.
	FormatVersion = sessionlayout.FormatVersion
	// MinReadableVersion is the oldest generation this store reads.
	MinReadableVersion = sessionlayout.MinReadableVersion
	// SessionPrefix starts every canonical DeepSeek Harness session id.
	SessionPrefix = sessionlayout.SessionPrefix
	// NoCwdDir groups sessions whose header has no working directory.
	NoCwdDir = sessionlayout.NoCwdDir
	// MaxProjectSlug bounds the readable project directory component.
	MaxProjectSlug = sessionlayout.MaxProjectSlug
)

func encodeSegment(raw string) (string, error) { return sessionlayout.EncodeSegment(raw) }

// ProjectKey renders a working directory as DSH's project directory name.
func ProjectKey(cwd string) string { return sessionlayout.ProjectKey(cwd) }

func normalizeCwd(cwd string) string { return sessionlayout.NormalizeCwd(cwd) }

func sameCwd(a, b string) bool { return sessionlayout.SameCwd(a, b) }

// Slug is kept for callers that only need the project directory component.
func Slug(cwd string) string { return sessionlayout.Slug(cwd) }

// SessionDir returns the directory that owns one session id.
func SessionDir(root, cwd, id string) (string, error) {
	return sessionlayout.SessionDir(root, cwd, id)
}

// GenerationName returns the canonical filename for one generation.
func GenerationName(version int, compression Compression) string {
	return sessionlayout.GenerationName(version, compression)
}

// ParseGenerationName parses one canonical generation filename.
func ParseGenerationName(name string) (version int, compression Compression, ok bool) {
	return sessionlayout.ParseGenerationName(name)
}

// NormalizeSessionID prefixes a bare UUID the way DSH mints ids.
func NormalizeSessionID(id string) string { return sessionlayout.NormalizeSessionID(id) }
