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
// A retry discards whatever the failed attempt streamed: the attempt is settled as
// assistant/attempt and abandoned, so repeating the call cannot duplicate text in
// the transcript. DSH retries a failed step the same way, whether or not the model
// had started answering, and the retry row tells the reader what happened.
func (r *Runner) streamWithRetry(
	ctx context.Context,
	sess *session.Session,
	turn, step int,
	route modelconfig.Route,
	client *llm.Client,
	request llm.Request,
	begin func() *session.AssistantAttempt,
	settle func(*session.AssistantAttempt),
) (llm.Completion, *session.AssistantAttempt, string, error) {
	// A route may declare its own retry policy (DSH reads one from the model);
	// without one the deployment default applies.
	policy := r.cfg.RetryPolicy
	if route.RetryPolicy.Declared() {
		policy = route.RetryPolicy
	}
	policy = policy.WithDefaults()
	// DSH gives context overflow its own bounded recovery: prune, compact while
	// ignoring the threshold, and resend the request
	// (compaction-basic/src/index.ts, agent/request-error). Its budget is separate
	// from the provider retry policy because it is a change to the prompt, not a
	// second attempt at the same one.
	overflowRetries := 0
	var prepared *modelRequestContext
	refresh := func() error {
		if prepared != nil {
			prepared.close()
			prepared = nil
		}
		frame, err := r.prepareModelRequest(ctx, sess, request.Tools, route.Protocol == llm.ProtocolAnthropicMessages)
		if err != nil {
			return err
		}
		prepared = frame
		request.ModelMaxTokens = int(clampOutputToContext(int64(route.MaxTokens),
			prepared.tokens+estimateTokens(prepared.system)+estimateTokens(string(prepared.tools)), int64(route.ContextWindow)))
		return nil
	}
	defer func() {
		if prepared != nil {
			prepared.close()
		}
	}()
	if err := refresh(); err != nil {
		return llm.Completion{}, nil, "", err
	}
	// Every attempt gets its own accumulator: a retry that reused the previous one
	// would record two streams as one message, and the failed attempt's rows would be
	// attributed to the answer that replaced it. DSH settles each attempt separately
	// (assistant-stream.ts) and writes assistant/attempt for the failed ones.
	var attempt *session.AssistantAttempt
	push := func(chunk llm.Chunk) error {
		if attempt == nil {
			return nil
		}
		return attempt.Push(chunk)
	}
	for retry := 0; ; retry++ {
		attempt = begin()
		completion, err := client.StreamSource(ctx, request, prepared.wireSystem, prepared.source, push)
		if err == nil {
			return completion, attempt, prepared.digest, nil
		}
		if ctx.Err() != nil {
			return completion, attempt, prepared.digest, err
		}
		// A provider that refuses the request until some images are gone is not a
		// failed attempt: repairing the surface and resending spends no retry budget,
		// which is what DSH's image-offload reaction does.
		if failure, ok := err.(*llm.Failure); ok && failure != nil &&
			failure.Code == "IMAGE_OFFLOAD_REQUIRED" && failure.OffloadImages > 0 {
			dropped, offloadErr := r.offloadImagesForFailure(sess, failure)
			if offloadErr != nil {
				return completion, attempt, prepared.digest, err
			}
			if dropped > 0 {
				attempt.Abandon()
				if err := refresh(); err != nil {
					return completion, nil, "", err
				}
				r.logf("session %s: offloaded %d images on the provider's demand", sess.ID(), dropped)
				continue
			}
		}
		code := failureCodeOf(err)
		if code == llm.CodeContextWindowExceeded {
			route, routeErr := r.compactionChoice(sess, nil)
			if routeErr != nil {
				return completion, attempt, prepared.digest, fmt.Errorf("%w: %v", ErrCompactionSummary, routeErr)
			}
			budget := r.compactionBudgetFor(sess, route)
			if overflowRetries >= maxOverflowRetries || budget == nil {
				return completion, attempt, prepared.digest, err
			}
			overflowRetries++
			pruned, pruneErr := r.PruneSession(sess)
			if pruneErr != nil {
				return completion, attempt, prepared.digest, fmt.Errorf("%w: prune tool results: %v", ErrCompactionSummary, pruneErr)
			}
			if pruned.Pruned > 0 {
				r.logf("session %s: overflow prune removed %d tool results", sess.ID(), pruned.Pruned)
			}
			budget.RetainTokens = r.summarizerRetainFor(sess, budget, route)
			stepTurn := int64(turn)
			compacted, compactErr := r.compactSurfaceWithRoute(ctx, sess, budget, &stepTurn, "", route)
			if compactErr != nil {
				return completion, attempt, prepared.digest, compactErr
			}
			if !compacted && pruned.Pruned == 0 {
				return completion, attempt, prepared.digest, err
			}
			settle(attempt)
			if historyErr := refresh(); historyErr != nil {
				return completion, nil, "", historyErr
			}
			continue
		}
		if !failureRetryable(policy, err) || !policy.Allowed(retry+1) {
			return completion, attempt, prepared.digest, err
		}
		delay, ok := policy.Delay(retry+1, providerRetryAfterMs(err), llm.SampleJitter())
		if !ok {
			return completion, attempt, prepared.digest, err
		}
		// The failed attempt becomes a durable record before the retry starts, the way
		// DSH writes assistant/attempt ahead of the next request.
		settle(attempt)
		retryID := retryIDOf(sess)
		failureRecord := map[string]any{"code": code, "message": failureMessageOf(err)}
		if providerCode := failureProviderCodeOf(err); providerCode != "" {
			failureRecord["providerCode"] = providerCode
		}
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
			"failure":    failureRecord,
		}); logErr != nil {
			r.logf("session %s: retry record: %v", sess.ID(), logErr)
			return completion, attempt, prepared.digest, err
		}
		select {
		case <-ctx.Done():
			return completion, attempt, prepared.digest, err
		case <-time.After(delay):
		}
		if _, logErr := sess.Append(session.EventLlmRetryStarted, map[string]any{
			"retryId": retryID,
			"turn":    turn,
			"step":    step,
			"retry":   retry + 1,
		}); logErr != nil {
			r.logf("session %s: retry-started record: %v", sess.ID(), logErr)
			return completion, attempt, prepared.digest, err
		}
	}
}

// retryIDOf reuses the session's open retry group so one step's retries share an
// id, the way DSH keeps a retryId per (provider, policy) until it succeeds.
func retryIDOf(sess *session.Session) string {
	events := sess.Events(session.EventLlmRetry, session.EventLlmRetryStarted)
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

func failureRetryable(policy llm.RetryPolicy, err error) bool {
	var failure *llm.Failure
	if errors.As(err, &failure) && failure != nil {
		return failure.Retryable(policy)
	}
	return false
}

func failureProviderCodeOf(err error) string {
	var failure *llm.Failure
	if errors.As(err, &failure) && failure != nil {
		return failure.ProviderCode
	}
	return ""
}

func failureDiagnosticCodeOf(err error) string {
	if providerCode := failureProviderCodeOf(err); providerCode != "" {
		return providerCode
	}
	return failureCodeOf(err)
}

func providerRetryAfterMs(err error) int64 {
	var failure *llm.Failure
	if errors.As(err, &failure) && failure != nil {
		return failure.RetryAfterMs
	}
	return 0
}
