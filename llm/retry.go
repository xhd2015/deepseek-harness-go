package llm

// How a failed request is retried, and how long the caller waits first.
//
// This mirrors DSH's provider retry policy
// (packages/llm/llm/src/retry-policy.ts): the numbers below are its defaults, and
// the delay rule is its rule -- bounded exponential backoff with symmetric jitter.
// The policy lives here rather than in the loop because it is a property of the
// provider call, and the loop only decides whether the failure is worth reporting.

import (
	"math"
	"math/rand"
	"strings"
	"time"
)

const codeInvalidToolArguments = "INVALID_TOOL_ARGUMENTS"

// Defaults DSH ships for every provider unless a provider overrides them.
const (
	DefaultMaxRetries     = 5
	DefaultInitialDelayMs = 500
	DefaultMaxDelayMs     = 10_000
	DefaultJitterRatio    = 0.1
)

// DefaultRetryableCodes is the failure set DSH retries by default.
var DefaultRetryableCodes = []string{
	"EMPTY_RESPONSE",
	codeInvalidToolArguments,
	"RATE_LIMIT",
	"SERVER",
	"TIMEOUT",
	"TRANSPORT",
}

// Declared reports whether any field names an override, so a zero value means
// "inherit the deployment policy" rather than "retry nothing".
func (p RetryPolicy) Declared() bool {
	return p.Mode != "" || p.MaxRetries > 0 || p.InitialDelayMs > 0 ||
		p.MaxDelayMs > 0 || p.JitterRatio > 0 || len(p.RetryableCodes) > 0
}

// RetryPolicy is one provider's retry policy.
type RetryPolicy struct {
	// Mode is "normal" (a bounded number of retries) or "always" (retry while the
	// provider asks for it). Empty means normal.
	Mode string
	// MaxRetries bounds the retries in normal mode.
	MaxRetries int
	// InitialDelayMs is the first wait; each retry doubles it.
	InitialDelayMs int
	// MaxDelayMs caps both the local delay and the provider's Retry-After.
	MaxDelayMs int
	// JitterRatio spreads each delay symmetrically: 0.1 means +/-10%.
	JitterRatio float64
	// RetryableCodes are the failure codes worth another attempt.
	RetryableCodes []string
}

// DefaultRetryPolicy returns DSH's defaults.
func DefaultRetryPolicy() RetryPolicy {
	return RetryPolicy{
		Mode:           "normal",
		MaxRetries:     DefaultMaxRetries,
		InitialDelayMs: DefaultInitialDelayMs,
		MaxDelayMs:     DefaultMaxDelayMs,
		JitterRatio:    DefaultJitterRatio,
		RetryableCodes: append([]string(nil), DefaultRetryableCodes...),
	}
}

// WithDefaults fills every unset field, so a caller can override one value.
func (p RetryPolicy) WithDefaults() RetryPolicy {
	d := DefaultRetryPolicy()
	if strings.TrimSpace(p.Mode) != "" {
		d.Mode = p.Mode
	}
	if p.MaxRetries > 0 {
		d.MaxRetries = p.MaxRetries
	}
	if p.InitialDelayMs > 0 {
		d.InitialDelayMs = p.InitialDelayMs
	}
	if p.MaxDelayMs > 0 {
		d.MaxDelayMs = p.MaxDelayMs
	}
	if p.JitterRatio > 0 {
		d.JitterRatio = p.JitterRatio
	}
	if len(p.RetryableCodes) > 0 {
		d.RetryableCodes = append([]string(nil), p.RetryableCodes...)
	}
	return d
}

// Retryable reports whether a failure code may be retried.
func (p RetryPolicy) Retryable(code string) bool {
	if p.Mode == "always" {
		return true
	}
	for _, retryable := range p.RetryableCodes {
		if strings.EqualFold(retryable, code) {
			return true
		}
	}
	return false
}

// Retryable reports whether the policy admits this failure, by its canonical
// code or by the provider's own code when a policy names that explicitly.
func (f *Failure) Retryable(p RetryPolicy) bool {
	if f == nil {
		return false
	}
	if p.Retryable(f.Code) {
		return true
	}
	return f.ProviderCode != "" && p.Retryable(f.ProviderCode)
}

// Allowed reports whether retry number `retry` (1 for the first retry) is within
// the policy's budget.
func (p RetryPolicy) Allowed(retry int) bool {
	if p.Mode == "always" {
		return true
	}
	return retry <= p.MaxRetries
}

// Delay is the wait before retry number `retry`: initial * 2^(retry-1), capped,
// then jittered down/up by JitterRatio and capped again.
//
// A provider that named its own wait wins when it is inside the cap; asking for
// longer than the cap ends the retries in normal mode, because waiting past the
// policy's ceiling is the policy's own definition of "not worth it".
func (p RetryPolicy) Delay(retry int, providerRetryAfterMs int64, jitter float64) (time.Duration, bool) {
	if providerRetryAfterMs > 0 {
		if providerRetryAfterMs > int64(p.MaxDelayMs) {
			if p.Mode == "normal" {
				return 0, false
			}
			// always mode ignores the oversized hint and backs off locally.
		} else {
			return time.Duration(providerRetryAfterMs) * time.Millisecond, true
		}
	}
	exponent := retry - 1
	if exponent < 0 {
		exponent = 0
	}
	if exponent > 1024 {
		exponent = 1024
	}
	exponential := math.Min(
		float64(p.InitialDelayMs)*math.Pow(2, float64(exponent)),
		float64(p.MaxDelayMs),
	)
	ratio := p.JitterRatio
	factor := 1 - ratio + 2*ratio*jitter
	delay := math.Min(exponential*factor, float64(p.MaxDelayMs))
	return time.Duration(delay * float64(time.Millisecond)), true
}

// SampleJitter draws the jitter sample the delay rule expects: [0, 1].
func SampleJitter() float64 { return rand.Float64() }
