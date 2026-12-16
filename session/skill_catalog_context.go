package session

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"strings"
)

// SkillCatalogSourceKind identifies durable skill catalog messages.
const SkillCatalogSourceKind = "skill-catalog"

// SkillCatalogEntry is one name and description shown to the model.
type SkillCatalogEntry struct {
	Name        string `json:"name"`
	Description string `json:"description"`
}

func recordedSkillCatalogDigest(source map[string]json.RawMessage) string {
	var entries []SkillCatalogEntry
	if json.Unmarshal(source["entries"], &entries) != nil {
		return ""
	}
	for _, entry := range entries {
		if strings.TrimSpace(entry.Name) == "" {
			return ""
		}
	}
	var incomplete bool
	_ = json.Unmarshal(source["incomplete"], &incomplete)
	return SkillCatalogDigest(entries, incomplete)
}

// SkillCatalogContext identifies the latest valid catalog, including one replaced by compaction.
type SkillCatalogContext struct {
	Published bool
	Visible   bool
	Digest    string
}

// ReadSkillCatalogContext returns the latest valid catalog's digest and visibility.
func (s *Session) ReadSkillCatalogContext(ctx context.Context) (SkillCatalogContext, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var state SkillCatalogContext
	if err := s.syncContextInjectionLocked(ctx); err != nil {
		return state, err
	}
	err := s.index.db.QueryRowContext(ctx, `SELECT m.catalog_digest,e.context_order IS NOT NULL
		FROM context_message_source m JOIN event e ON e.seq=m.seq WHERE m.kind=? AND m.catalog_digest<>''
		ORDER BY m.seq DESC LIMIT 1`, SkillCatalogSourceKind).Scan(&state.Digest, &state.Visible)
	if err == sql.ErrNoRows {
		return state, nil
	}
	state.Published = err == nil
	return state, err
}

// SkillCatalogDigest is the identity of one catalog.
//
// It is built from JSON per entry rather than a separator character, because
// every separator is itself a legal description character and only quoting makes
// the boundary exact (packages/skill/tool-skill/src/index.ts:357).
func SkillCatalogDigest(entries []SkillCatalogEntry, incomplete bool) string {
	hash := sha256.New()
	if incomplete {
		hash.Write([]byte("incomplete\n"))
	}
	for index, entry := range entries {
		if index > 0 {
			hash.Write([]byte("\n"))
		}
		hash.Write([]byte(jsonPair(entry.Name, entry.Description)))
	}
	return hex.EncodeToString(hash.Sum(nil))
}

// jsonPair encodes two strings as a JSON array without HTML escaping, matching
// the canonical form the digest is defined over.
func jsonPair(left, right string) string {
	var buffer strings.Builder
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode([]string{left, right}); err != nil {
		return `["",""]`
	}
	return strings.TrimSuffix(buffer.String(), "\n")
}
