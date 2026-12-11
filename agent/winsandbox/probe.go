package winsandbox

// The probe's public shape, so the tool layer can gate on this package without
// knowing the Win32 surface.
//
// A build that cannot confine must not offer the shell tool at all. The probe is
// the one place that decides, and it decides by CALLING: a definition read happens
// on every request, so the answer is computed once and cached by the caller.

import "strings"

// ProbeResult reports which parts of the Win32 surface work on this host.
type ProbeResult struct {
	// TokenRoundTrip, JobObject and IntegrityLevel are the three capabilities a
	// confined launch needs.
	TokenRoundTrip bool
	// WriteRestrictedToken is the token a workspace-write launch really builds: four restricting
	// SIDs. It is separate from TokenRoundTrip because a host can accept the empty-SID call and
	// refuse the real one, and then every command fails after the probe has said "available".
	WriteRestrictedToken bool
	JobObject            bool
	IntegrityLevel       bool
	// Failures names each failed call with its API and code.
	Failures []string
}

// OK reports whether a confined launch can be attempted at all.
func (p ProbeResult) OK() bool {
	return p.TokenRoundTrip && p.WriteRestrictedToken && p.JobObject && p.IntegrityLevel && len(p.Failures) == 0
}

// Summary is a one-line explanation for an operator, used in the refusal sentence.
func (p ProbeResult) Summary() string {
	if len(p.Failures) == 0 {
		return "no failure recorded"
	}
	return strings.Join(p.Failures, "; ")
}
