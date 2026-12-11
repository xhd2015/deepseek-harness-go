package agent

// Which shell tool this build offers, and whether it can confine.
//
// The two facts are separate on purpose. A platform can have a shell without a
// sandbox backend (the shell still runs, under whatever policy the deployment
// chose), and a build can have neither. The tool layer must not ADVERTISE a
// confined surface it cannot back: a `sandbox_permissions` field on a tool whose
// executor cannot confine tells the model to retry a denial that will never be
// enforced, and a `pwsh` that falls back to unconstrained execution while claiming
// workspace-write is worse than no pwsh at all.

// shellKind names the one-shot shell a platform provides.
type shellKind string

const (
	// shellKindNone means this build offers no shell tool.
	shellKindNone shellKind = ""
	// shellKindBash is the POSIX one-shot shell.
	shellKindBash shellKind = "bash"
	// shellKindPwsh is the Windows one-shot shell.
	shellKindPwsh shellKind = "pwsh"
)

// shellAvailability is one build's answer.
type shellAvailability struct {
	Kind shellKind
	// Confinement reports whether this build can enforce a file-effect policy for
	// the shell. False means the tool must not advertise escalation fields.
	Confinement bool
	// Unavailable is the sentence a caller gets when it names the tool anyway —
	// a stale definition, a resumed transcript, or a hand-written RPC.
	Unavailable string
}
