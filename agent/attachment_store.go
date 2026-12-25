package agent

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/xhd2015/agent-pro/agent/sessiontransfer"
)

// SaveStoredAttachment writes data into a DSH home's content-addressed attachment
// store and returns its id ("sha256:<hex>"). wrote reports whether a new object
// was created; identical bytes already stored are reused.
//
// The store layout and dedup rule are the shared DSH transfer core's; this only
// defaults dsh-go's empty home to its own data dir.
func SaveStoredAttachment(home string, data []byte) (id string, wrote bool, err error) {
	home, err = defaultAttachmentHome(home)
	if err != nil {
		return "", false, err
	}
	return sessiontransfer.SaveAttachment(home, data)
}

// defaultAttachmentHome is the DSH home an empty home falls back to: dsh-go's
// own data dir.
func defaultAttachmentHome(home string) (string, error) {
	home = strings.TrimSpace(home)
	if home != "" {
		return home, nil
	}
	userHome, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(userHome, ".dsh-go"), nil
}
