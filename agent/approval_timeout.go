package agent

import (
	"fmt"
	"strings"
	"time"
)

// ApprovalTimeout is the deployment's approval wait policy: the source default
// and the per-session overrides, in one value.
//
// Zero waits indefinitely, which is DSH's behaviour and the default: a question
// a person has not answered yet is still theirs when they come back to the page.
// A positive window is an opt-in setting; when it ends, the call fails closed
// with `unavailable` and the audit pair records that nobody decided.
type ApprovalTimeout struct {
	// Default is the window every session follows unless it has an override.
	// Zero waits indefinitely.
	Default time.Duration
	// Sessions overrides the window for one session id. A zero entry means that
	// session waits indefinitely even when the default is set.
	Sessions map[string]time.Duration
}

// ValidateApprovalTimeout refuses a policy that cannot be honoured: a negative
// window (there is no such thing as "expire before asking") or an override with
// no session id to attach to.
func ValidateApprovalTimeout(policy ApprovalTimeout) error {
	if policy.Default < 0 {
		return fmt.Errorf("agent: approval timeout default must not be negative: %s", policy.Default)
	}
	for id, window := range policy.Sessions {
		if strings.TrimSpace(id) == "" {
			return fmt.Errorf("agent: approval timeout session id must not be empty")
		}
		if window < 0 {
			return fmt.Errorf("agent: approval timeout for session %s must not be negative: %s", id, window)
		}
	}
	return nil
}

// Effective answers the window one session waits: its own override when it has
// one, else the source default.
func (p ApprovalTimeout) Effective(sessionID string) time.Duration {
	if window, ok := p.Sessions[strings.TrimSpace(sessionID)]; ok {
		return window
	}
	return p.Default
}

// Empty reports whether the policy sets nothing, which is the shipped default:
// approval waits are unbounded.
func (p ApprovalTimeout) Empty() bool {
	return p.Default == 0 && len(p.Sessions) == 0
}
