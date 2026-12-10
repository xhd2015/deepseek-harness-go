package agent

// Which execution shape a pwsh call takes, and the ONE registration that goes with it.
//
// This lives outside the platform files because the bug it prevents was not platform
// specific: the planner and the runner each registered a job, so a single call created two
// and the id it reported was the one it discarded. The fix is that the DECISION and the
// REGISTRATION happen together, once, in `planPwshExecution`.

import (
	"context"
	"fmt"
)

// pwshExecutionPlan is the resolved shape of one call.
type pwshExecutionPlan struct {
	// Kind is "foreground", "foreground-job", or "background".
	Kind string
	// Job is the registered job, or nil when none was admitted.
	Job *backgroundJob
	// Warning records a degraded path: the call runs, but not as the caller asked.
	Warning string
}

// planPwshExecution decides the shape and performs the single registration.
//
// The decisions themselves are `planPwshCall`'s, which is table-tested. What this adds is
// the ordering the tables cannot express: the register callback it passes DOES the
// registration, and the job it returns is the job the caller keeps. Two separate
// registrations become impossible because there is one call site.
func (e *ToolExecutor) planPwshExecution(ctx context.Context, inv ToolInvocation, command string, background bool) (pwshExecutionPlan, error) {
	var registered *backgroundJob
	var registerErr error
	plan, err := planPwshCall(pwshLifecycleInput{
		Background:        background,
		JobsComposed:      e.jobs != nil,
		BackgroundEnabled: true,
		PromoteOnTimeout:  true,
		CallerAborted:     ctx.Err() != nil,
		RegisterJob: func() error {
			if e.jobs == nil {
				registerErr = fmt.Errorf("background jobs unavailable")
				return registerErr
			}
			registered, registerErr = e.jobs.register(inv, "pwsh", command)
			return registerErr
		},
	})
	if err != nil {
		return pwshExecutionPlan{}, err
	}
	switch plan.Kind {
	case "background":
		// planPwshCall only returns this when its registration succeeded.
		if registered == nil {
			return pwshExecutionPlan{}, fmt.Errorf("the background plan admitted no job")
		}
		return pwshExecutionPlan{Kind: "background", Job: registered}, nil
	case "foreground-job":
		if registered == nil {
			// A registration that reported success but produced nothing is a bug in the
			// registry, not a reason to run unregistered silently.
			return pwshExecutionPlan{Kind: "foreground", Warning: "job registration reported success without a job"}, nil
		}
		return pwshExecutionPlan{Kind: "foreground-job", Job: registered}, nil
	default:
		// foreground-deadline, or no registry at all: the command still runs, under the
		// deadline kill, exactly as a composition without a registry does.
		warning := ""
		if registerErr != nil {
			warning = "job registration was refused, so the call runs under the deadline kill: " + registerErr.Error()
		} else if e.jobs == nil {
			// The planner never called back because it knew no registry exists. That is still a
			// degraded path, and a caller that expects to promote at the deadline deserves to
			// know the promotion cannot be read.
			warning = "no job registry answered, so the call runs under the deadline kill and cannot be promoted to a readable job"
		}
		return pwshExecutionPlan{Kind: "foreground", Warning: warning}, nil
	}
}
