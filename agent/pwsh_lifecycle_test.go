package agent

import (
	"errors"
	"strings"
	"testing"
)

// okRegister is a job registration that is admitted.
func okRegister() error { return nil }

// limitRegister is a registration refused by the owner's live-job limit.
func limitRegister() error {
	return errors.New("background job limit reached for this owner (limit: 10)")
}

// TestPlanPwshCallBackgroundRequiresRegistry pins the missing-registry refusal,
// which is an argument-shaped failure the model can act on rather than a crash.
func TestPlanPwshCallBackgroundRequiresRegistry(t *testing.T) {
	_, err := planPwshCall(pwshLifecycleInput{
		Background: true, JobsComposed: false, BackgroundEnabled: true, PromoteOnTimeout: true,
		RegisterJob: okRegister,
	})
	if err == nil || !strings.Contains(err.Error(), "background jobs unavailable") {
		t.Fatalf("err = %v, want the unavailable message", err)
	}
}

// TestPlanPwshCallBackgroundRejectsAbortedBeforeRegistering pins the ordering:
// an already-aborted call must not create a job, and therefore must not create
// a process. This is the difference between "the call is over" and "a command
// outlived the call".
func TestPlanPwshCallBackgroundRejectsAbortedBeforeRegistering(t *testing.T) {
	registered := false
	_, err := planPwshCall(pwshLifecycleInput{
		Background: true, JobsComposed: true, BackgroundEnabled: true, PromoteOnTimeout: true,
		CallerAborted: true,
		RegisterJob:   func() error { registered = true; return nil },
	})
	if err == nil {
		t.Fatalf("an aborted background call did not fail")
	}
	if !errors.Is(err, errToolAborted) {
		t.Fatalf("err = %v, want the tool-aborted error", err)
	}
	if registered {
		t.Fatalf("an aborted background call registered a job")
	}
}

// TestPlanPwshCallBackgroundPublications pins the admitted background path.
func TestPlanPwshCallBackgroundPublications(t *testing.T) {
	plan, err := planPwshCall(pwshLifecycleInput{
		Background: true, JobsComposed: true, BackgroundEnabled: true, PromoteOnTimeout: true,
		RegisterJob: okRegister,
	})
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	if plan.Kind != "background" {
		t.Fatalf("kind = %q, want background", plan.Kind)
	}
}

// TestPlanPwshCallPromptGate pins that disabling the background surface also
// disables promotion: keeping a timed-out command needs the job tools to collect
// and stop it, and a composition without them has no way to reach it.
func TestPlanPwshCallPromptGate(t *testing.T) {
	cases := []struct {
		name     string
		enabled  bool
		promote  bool
		wantKind string
	}{
		{"both on registers a job", true, true, "foreground-job"},
		{"promotion off runs under the deadline", true, false, "foreground-deadline"},
		{"background surface off also disables promotion", false, true, "foreground-deadline"},
		{"both off runs under the deadline", false, false, "foreground-deadline"},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			plan, err := planPwshCall(pwshLifecycleInput{
				JobsComposed: true, BackgroundEnabled: test.enabled, PromoteOnTimeout: test.promote,
				RegisterJob: okRegister,
			})
			if err != nil {
				t.Fatalf("plan: %v", err)
			}
			if plan.Kind != test.wantKind {
				t.Fatalf("kind = %q, want %q", plan.Kind, test.wantKind)
			}
		})
	}
}

// TestPlanPwshCallRegistrationRefusalFallsBack pins that a refused registration
// is survived rather than fatal: the command still runs, under the deadline
// kill, and the refusal is recorded as a warning.
func TestPlanPwshCallRegistrationRefusalFallsBack(t *testing.T) {
	plan, err := planPwshCall(pwshLifecycleInput{
		JobsComposed: true, BackgroundEnabled: true, PromoteOnTimeout: true,
		RegisterJob: limitRegister,
	})
	if err != nil {
		t.Fatalf("a refused registration failed the call: %v", err)
	}
	if plan.Kind != "foreground-deadline" {
		t.Fatalf("kind = %q, want the deadline path", plan.Kind)
	}
	if !strings.Contains(plan.Warning, "job registration refused") {
		t.Fatalf("warning = %q, want the refusal recorded", plan.Warning)
	}
}

// TestDecidePwshWaitPreparationTimeoutCancels is the case the reviewer required:
// a deadline that expires before the process exists cancels preparation instead
// of promoting, so nothing is kept running and no late spawn can start a command
// whose caller already gave up.
func TestDecidePwshWaitPreparationTimeoutCancels(t *testing.T) {
	outcome := decidePwshWait(true, false)
	if outcome.Kind != "preparation-timeout" {
		t.Fatalf("kind = %q, want preparation-timeout (never promoted)", outcome.Kind)
	}
	if outcome.StopReason != "timed out during preparation" {
		t.Fatalf("stop reason = %q", outcome.StopReason)
	}
}

// TestDecidePwshWaitPromotesOnlyAPublishedProcess pins the other arm.
func TestDecidePwshWaitPromotesOnlyAPublishedProcess(t *testing.T) {
	if got := decidePwshWait(true, true); got.Kind != "promoted" {
		t.Fatalf("kind = %q, want promoted", got.Kind)
	}
	if got := decidePwshWait(false, true); got.Kind != "settled" {
		t.Fatalf("kind = %q, want settled", got.Kind)
	}
	if got := decidePwshWait(false, false); got.Kind != "settled" {
		t.Fatalf("kind = %q, want settled", got.Kind)
	}
}

// TestValidateEscalationSameModeIsNotAnError pins the reference's early return:
// an ask naming the call's own mode passes without a justification and without
// being reported as ignored.
func TestValidateEscalationSameModeIsNotAnError(t *testing.T) {
	verdict, err := validateEscalationArgsForPwsh("workspace-write", "", true, false, "workspace-write")
	if err != nil {
		t.Fatalf("same-mode ask failed: %v", err)
	}
	if verdict != "" {
		t.Fatalf("same-mode ask = %q, want no verdict", verdict)
	}
}

// TestValidateEscalationTable pins the remaining argument rules.
func TestValidateEscalationTable(t *testing.T) {
	cases := []struct {
		name        string
		requested   string
		justify     string
		hasRequest  bool
		hasJustify  bool
		effective   string
		wantVerdict string
		wantError   string
	}{
		{
			name:      "a blank justification is no justification",
			requested: "danger-full-access", justify: "   ",
			hasRequest: true, hasJustify: true, effective: "workspace-write",
			wantError: "invalid justification",
		},
		{
			name:       "an ask with no reason is refused",
			requested:  "danger-full-access",
			hasRequest: true, hasJustify: false, effective: "workspace-write",
			wantError: "requires a justification",
		},
		{
			name:       "a reason driving nothing is refused",
			justify:    "   ",
			hasRequest: false, hasJustify: true, effective: "workspace-write",
			wantError: "invalid escalation",
		},
		{
			name:       "a non-blank reason with no ask is refused",
			justify:    "why",
			hasRequest: false, hasJustify: true, effective: "workspace-write",
			wantError: "invalid escalation",
		},
		{
			name:      "a weaker mode is ignored, not refused",
			requested: "read-only", justify: "why",
			hasRequest: true, hasJustify: true, effective: "workspace-write",
			wantVerdict: "ignored",
		},
		{
			name:      "an unknown effective mode makes every ask ignorable",
			requested: "workspace-write", justify: "why",
			hasRequest: true, hasJustify: true, effective: "unknown-mode",
			wantVerdict: "ignored",
		},
		{
			name:      "a strictly wider ask with a reason passes",
			requested: "danger-full-access", justify: "why",
			hasRequest: true, hasJustify: true, effective: "workspace-write",
			wantVerdict: "",
		},
		{
			name:       "no ask and no reason is a plain call",
			hasRequest: false, hasJustify: false, effective: "workspace-write",
			wantVerdict: "",
		},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			verdict, err := validateEscalationArgsForPwsh(
				test.requested, test.justify, test.hasRequest, test.hasJustify, test.effective)
			if test.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), test.wantError) {
					t.Fatalf("err = %v, want one containing %q", err, test.wantError)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if verdict != test.wantVerdict {
				t.Fatalf("verdict = %q, want %q", verdict, test.wantVerdict)
			}
		})
	}
}

// TestPwshWiderTableMatchesTheReference pins the closed table itself, including
// the fact that read-only escalates to both wider modes while workspace-write
// escalates only to full access.
func TestPwshWiderTableMatchesTheReference(t *testing.T) {
	cases := []struct {
		from, to string
		want     bool
	}{
		{"read-only", "workspace-write", true},
		{"read-only", "danger-full-access", true},
		{"workspace-write", "danger-full-access", true},
		{"workspace-write", "workspace-write", false},
		{"danger-full-access", "workspace-write", false},
		{"unknown-mode", "workspace-write", false},
		{"unknown-mode", "danger-full-access", false},
	}
	for _, test := range cases {
		if got := pwshIsStrictlyWider(test.to, test.from); got != test.want {
			t.Errorf("from %q to %q = %v, want %v", test.from, test.to, got, test.want)
		}
	}
}
