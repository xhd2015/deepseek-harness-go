package agent

import (
	"context"
	"math"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// Version the cached estimates separately from the provider's recorded digest.
const requestMeasurementVersion = "2:"

func (s *modelRequestContext) measureRequest(ctx context.Context, anthropic bool) error {
	initialDigest := s.prefixSeed
	seed := requestMeasurementVersion + initialDigest
	plan, err := s.planRequestAttachments(ctx)
	if err != nil {
		return err
	}
	s.attachmentVersions = plan.versions
	start, err := plan.checkpoint(ctx, s.snapshot, seed, s.openToolOrder)
	if err != nil {
		return err
	}
	digest := start.Digest
	s.replayCheckpoint = nil
	if start.Order < 0 {
		digest = initialDigest
	} else {
		s.replayCheckpoint = &start
	}
	s.tokens, s.digest = start.Tokens, digest

	last := start
	beforeAssistant := start
	reusable := true
	ranges := plan.ranges
	for len(ranges) > 0 && ranges[0].firstOrder <= start.Order {
		ranges = ranges[1:]
	}
	var checkpoints []session.ModelRequestCheckpoint
	var keptSignatures []int64
	if err := s.walkHistory(ctx, digest, start.Order, math.MaxInt64, nil, func(item session.ModelContextItem, message llm.Message, nextDigest string, external bool) error {
		s.tokens += estimateMessageTokens(message)
		s.digest = nextDigest
		reusable = reusable && !external && item.Order < plan.stop
		if !reusable {
			return nil
		}
		if item.SignedCandidate && signedReasoning(message) {
			// Bound the per-request list even during a cold history walk.
			if len(keptSignatures) >= llm.RequestBufferLimit/16 {
				reusable = false
				return nil
			}
			keptSignatures = append(keptSignatures, item.Order)
		}
		if message.Role == "assistant" {
			// A later tool result can change whether this assistant's signed
			// thinking is replayed. Keep the position before it as well.
			beforeAssistant = last
		}
		if len(ranges) > 0 && ranges[0].firstOrder <= item.Order {
			if last.Order > start.Order {
				checkpoints = append(checkpoints, last)
			}
			for len(ranges) > 0 && ranges[0].firstOrder <= item.Order {
				last.AttachmentKey = ranges[0].key
				ranges = ranges[1:]
			}
		}
		last.Order = item.Order
		last.Digest = nextDigest
		last.Tokens = s.tokens
		if item.Order == s.openToolOrder {
			last.OpenToolOrder = s.openToolOrder
		}
		return nil
	}); err != nil {
		return err
	}
	if anthropic {
		if err := s.measureWireSystem(ctx); err != nil {
			return err
		}
	}
	if err := s.validateRequestAttachments(ctx); err != nil {
		return err
	}
	if last.Order > start.Order {
		checkpoints = append(checkpoints, last)
		if beforeAssistant.Order > start.Order {
			checkpoints = append(checkpoints, beforeAssistant)
		}
		if err := s.snapshot.SaveRequestCheckpoints(ctx, seed, start, checkpoints, keptSignatures); err != nil {
			s.runner.logf("save model request measurement: %v", err)
		}
	}
	return ctx.Err()
}

func (s *modelRequestContext) measureWireSystem(ctx context.Context) error {
	var system strings.Builder
	if err := appendWireSystem(&system, llm.Message{Role: "system", Content: s.system}); err != nil {
		return err
	}
	// Compaction summaries are the persisted messages modelMessage emits
	// with a system role. Merge them without loading other message bodies.
	if err := s.snapshot.WalkSummaries(ctx, func(item session.ModelContextItem) error {
		message, ok, _ := s.contextMessage(item, s.runner.tools.loadAttachment)
		if !ok {
			return nil
		}
		return appendWireSystem(&system, message)
	}); err != nil {
		return err
	}
	s.wireSystem = system.String()
	return nil
}
