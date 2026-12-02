package agent

// Retrying one request attempt.
//
// The policy lives in llm (llm/retry.go) because it describes the provider call.
// The loop lives here because a retry is a fact about the turn: DSH records it in
// the session (`llm/retry`, then `llm/retry-started`) before the next attempt
// starts, and a reader must be able to answer "how many times did this step call
// the model, and why" from the log alone. Retrying inside the client made that
// impossible: the log showed one call and one answer.

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// streamWithRetry makes the step's model call under the provider's retry policy.
//
// A retry is only available while nothing has been delivered: once the model has
// started answering, repeating the call would duplicate text the reader already
// saw. That is the same guard the single-attempt client had, kept because it is
// about the stream, not about the policy.
func (r *Runner) streamWithRetry(
	ctx context.Context,
	sess *session.Session,
	turn, step int,
	route modelconfig.Route,
	client *llm.Client,
	request llm.Request,
	deliver func(llm.Chunk) error,
) (llm.Completion, error) {
	policy := r.cfg.RetryPolicy.WithDefaults()
	emitted := 0
	push := func(chunk llm.Chunk) error {
		emitted++
		if deliver == nil {
			return nil
		}
		return deliver(chunk)
	}
	for retry := 0; ; retry++ {
		emitted = 0
		completion, err := client.Stream(ctx, request, push)
		if err == nil {
			return completion, nil
		}
		if ctx.Err() != nil {
			return completion, err
		}
		// A turn that already streamed content cannot be replayed from the top.
		if emitted > 0 {
			return completion, err
		}
		// A provider that refuses the request until some images are gone is not a
		// failed attempt: repairing the surface and resending spends no retry budget,
		// which is what DSH's image-offload reaction does.
		if failure, ok := err.(*llm.Failure); ok && failure != nil &&
			failure.Code == "IMAGE_OFFLOAD_REQUIRED" && failure.OffloadImages > 0 {
			dropped, offloadErr := r.offloadImagesForFailure(sess, failure)
			if offloadErr != nil {
				return completion, err
			}
			if dropped > 0 {
				r.logf("session %s: offloaded %d images on the provider's demand", sess.ID(), dropped)
				continue
			}
		}
		code := failureCodeOf(err)
		if !policy.Retryable(code) || !policy.Allowed(retry+1) {
			return completion, err
		}
		delay, ok := policy.Delay(retry+1, providerRetryAfterMs(err), llm.SampleJitter())
		if !ok {
			return completion, err
		}
		retryID := retryIDOf(sess)
		if _, logErr := sess.Append(session.EventLlmRetry, map[string]any{
			"retryId":    retryID,
			"turn":       turn,
			"step":       step,
			"provider":   route.Provider,
			"mode":       policyMode(policy),
			"policyKey":  policyKey(policy),
			"retry":      retry + 1,
			"maxRetries": policy.MaxRetries,
			"delayMs":    delay.Milliseconds(),
			"failure":    map[string]any{"code": code, "message": failureMessageOf(err)},
		}); logErr != nil {
			r.logf("session %s: retry record: %v", sess.ID(), logErr)
			return completion, err
		}
		select {
		case <-ctx.Done():
			return completion, err
		case <-time.After(delay):
		}
		if _, logErr := sess.Append(session.EventLlmRetryStarted, map[string]any{
			"retryId": retryID,
			"turn":    turn,
			"step":    step,
			"retry":   retry + 1,
		}); logErr != nil {
			r.logf("session %s: retry-started record: %v", sess.ID(), logErr)
			return completion, err
		}
	}
}

// retryIDOf reuses the session's open retry group so one step's retries share an
// id, the way DSH keeps a retryId per (provider, policy) until it succeeds.
func retryIDOf(sess *session.Session) string {
	events := sess.Events()
	for i := len(events) - 1; i >= 0; i-- {
		event := events[i]
		if event.Type != session.EventLlmRetry && event.Type != session.EventLlmRetryStarted {
			continue
		}
		var stored struct {
			RetryID string `json:"retryId"`
		}
		if err := json.Unmarshal(event.Data, &stored); err == nil && stored.RetryID != "" {
			return stored.RetryID
		}
	}
	raw := make([]byte, 16)
	_, _ = rand.Read(raw)
	return "retry-" + hex.EncodeToString(raw)
}

func policyMode(policy llm.RetryPolicy) string {
	if policy.Mode == "" {
		return "normal"
	}
	return policy.Mode
}

// policyKey names the policy in the log, so a retry recorded under one policy is
// not counted against another after a config change.
func policyKey(policy llm.RetryPolicy) string {
	codes := append([]string(nil), policy.RetryableCodes...)
	return fmt.Sprintf("%s|%d|%s|%d|%d|%g",
		policyMode(policy), policy.MaxRetries, strings.Join(codes, ","),
		policy.InitialDelayMs, policy.MaxDelayMs, policy.JitterRatio)
}

func failureCodeOf(err error) string {
	var failure *llm.Failure
	if errors.As(err, &failure) && failure != nil && failure.Code != "" {
		return failure.Code
	}
	return "UNKNOWN"
}

func failureMessageOf(err error) string {
	var failure *llm.Failure
	if errors.As(err, &failure) && failure != nil && failure.Message != "" {
		return failure.Message
	}
	return err.Error()
}

func providerRetryAfterMs(err error) int64 {
	var failure *llm.Failure
	if errors.As(err, &failure) && failure != nil {
		return failure.RetryAfterMs
	}
	return 0
}
