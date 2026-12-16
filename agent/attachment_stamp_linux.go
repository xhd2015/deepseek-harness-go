package agent

import (
	"os"
	"strconv"
	"syscall"
)

func attachmentFileStamp(info os.FileInfo) string {
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return ""
	}
	return strconv.FormatUint(uint64(stat.Dev), 10) + ":" + strconv.FormatUint(stat.Ino, 10) + ":" + strconv.FormatInt(stat.Ctim.Nano(), 10)
}
