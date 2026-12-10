//go:build windows

package agent

import (
	"sync"

	"github.com/xhd2015/deepseek-harness-go/agent/winsandbox"
)

// The Windows answer: pwsh, but only when this host can actually confine it.
//
// There is no unconfined fallback. If the restricted-token surface is unavailable —
// an API missing, a policy that forbids the token, a probe that fails — the shell
// tool is not offered at all, and a caller that names it anyway is told why. The
// alternative would be a `pwsh` that runs commands with the harness's full file
// authority while the session believes it holds workspace-write, which is the exact
// silent downgrade this backend must never perform.
//
// The probe runs once per process and is cached: it makes real Win32 calls, and a
// tool-definition read happens on every request.

// windowsConfinement is the memoized probe result.
var windowsConfinement struct {
	once sync.Once
	// ok reports whether the confined executors can be built.
	ok bool
	// reason explains a failure, for the unavailable sentence.
	reason string
}

// windowsConfinementAvailable probes the Win32 surface once.
func windowsConfinementAvailable() (bool, string) {
	windowsConfinement.once.Do(func() {
		probe := winsandbox.Probe()
		if probe.OK() {
			windowsConfinement.ok = true
			return
		}
		windowsConfinement.reason = probe.Summary()
	})
	return windowsConfinement.ok, windowsConfinement.reason
}

// shellAvailabilityFor is the Windows answer.
func shellAvailabilityFor() shellAvailability {
	ok, reason := windowsConfinementAvailable()
	if !ok {
		return shellAvailability{
			Kind:        shellKindNone,
			Confinement: false,
			Unavailable: "the pwsh tool is not available in this Windows build: the file sandbox " +
				"cannot be established on this host (" + reason + "), and running commands " +
				"without it would not honor the session's file policy",
		}
	}
	return shellAvailability{Kind: shellKindPwsh, Confinement: true}
}

// shellToolsSupported reports whether this build can run a shell tool.
func shellToolsSupported() bool { return shellAvailabilityFor().Kind != shellKindNone }

// shellToolUnavailable is the sentence a caller gets when it names a shell tool this
// build does not offer. A host that cannot confine gets the specific reason rather
// than a generic refusal, so an operator learns what to fix.
func shellToolUnavailable() string { return shellAvailabilityFor().Unavailable }
