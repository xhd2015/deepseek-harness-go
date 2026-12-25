package agent

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// SaveStoredAttachment writes data into a DSH home's content-addressed attachment
// store and returns its id ("sha256:<hex>"). wrote reports whether a new object
// was created; identical bytes already stored are reused.
//
// It is the one writer of that store: the prompt image path, a session's tool
// images and a session import all go through here, so the object layout and the
// dedup rule cannot drift between them.
func SaveStoredAttachment(home string, data []byte) (id string, wrote bool, err error) {
	home = strings.TrimSpace(home)
	if home == "" {
		userHome, err := os.UserHomeDir()
		if err != nil {
			return "", false, err
		}
		home = filepath.Join(userHome, ".dsh-go")
	}
	digest := sha256.Sum256(data)
	encoded := hex.EncodeToString(digest[:])
	dir := filepath.Join(home, "attachments", "v1", "objects", encoded[:2])
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", false, err
	}
	path := filepath.Join(dir, encoded)
	// Content addressing makes a repeat write a no-op, which is the dedup the
	// store is for: the same screenshot sent twice is one object.
	if existing, readErr := os.ReadFile(path); readErr == nil && bytes.Equal(existing, data) {
		return "sha256:" + encoded, false, nil
	}
	tmp, err := os.CreateTemp(dir, ".tmp-*")
	if err != nil {
		return "", false, err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return "", false, err
	}
	if err := tmp.Close(); err != nil {
		return "", false, err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return "", false, fmt.Errorf("agent: store attachment: %w", err)
	}
	return "sha256:" + encoded, true, nil
}
