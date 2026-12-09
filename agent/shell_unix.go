//go:build !windows

package agent

// shellToolsSupported reports whether this build can run the bash tool.
func shellToolsSupported() bool { return true }

// shellToolUnavailable is the answer the executor gives a caller that names the
// bash tool on a platform where it is disabled. Empty here: the tool runs.
const shellToolUnavailable = ""
