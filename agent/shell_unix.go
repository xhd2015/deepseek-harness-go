//go:build !windows

package agent

// shellAvailabilityFor is the POSIX answer: bash, with the static command-text
// write check sandbox.go has always applied.
//
// Confinement is reported as available because the tool layer needs one answer, but
// the POSIX enforcement is a command-text heuristic, not a kernel runner. The
// difference is recorded in the tool's own description rather than hidden here.
func shellAvailabilityFor() shellAvailability {
	return shellAvailability{Kind: shellKindBash, Confinement: true}
}

// shellToolsSupported reports whether this build can run a shell tool at all.
func shellToolsSupported() bool { return shellAvailabilityFor().Kind != shellKindNone }

// shellToolUnavailable is the sentence a caller gets when it names a shell tool this
// build does not offer. Empty here: the tool runs.
func shellToolUnavailable() string { return "" }
