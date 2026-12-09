//go:build windows

package agent

// shellToolsSupported reports whether this build can run the bash tool. Native
// Windows has no bash, and the tool's write sandbox recognizes only POSIX
// commands and absolute paths, so running it there would silently turn the
// workspace-write check into a no-op. It is disabled until both are implemented.
func shellToolsSupported() bool { return false }

// shellToolUnavailable is the answer the executor gives a caller that names the
// bash tool on Windows: plain, and early enough that nothing is executed.
const shellToolUnavailable = "the bash tool is not available in this Windows build: " +
	"eluc-packed for Windows runs chat without shell commands"
