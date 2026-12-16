//go:build !darwin && !linux

package agent

import "os"

// Other platforms use a content hash when a portable file identity and change
// timestamp are unavailable.
func attachmentFileStamp(os.FileInfo) string { return "" }
