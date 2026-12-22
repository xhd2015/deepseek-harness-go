package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// modelRequestContext retains one stable view for preflight and every retry of
// the same request. The actual messages are visited one at a time.
type modelRequestContext struct {
	runner             *Runner
	sess               *session.Session
	snapshot           *session.ModelContextSnapshot
	tools              json.RawMessage
	system             string
	wireSystem         string
	instruction        string
	span               session.SeqRange
	tokens             int64
	digest             string
	openToolOrder      int64
	lastSignedOrder    int64
	replayCheckpoint   *session.ModelRequestCheckpoint
	prefixSeed         string
	attachmentVersions map[string]requestAttachmentVersion
}

func (r *Runner) openRequestContext(ctx context.Context, sess *session.Session, prompt string, tools []llm.ToolDef, span session.SeqRange, instruction string) (*modelRequestContext, error) {
	var schema json.RawMessage
	if instruction != "" || r.tools != nil || len(tools) != 0 {
		var err error
		schema, err = json.Marshal(tools)
		if err != nil {
			return nil, err
		}
	}
	snapshot, err := sess.OpenModelContext(ctx)
	if err != nil {
		return nil, err
	}
	req := &modelRequestContext{runner: r, sess: sess, system: prompt, span: span, instruction: instruction,
		snapshot: snapshot, tools: schema, openToolOrder: -1}
	if instruction == "" {
		req.openToolOrder, err = snapshot.OpenToolAssistantOrder(ctx)
		if err != nil {
			req.close()
			return nil, err
		}
	}
	req.lastSignedOrder, err = snapshot.LastSignedReplayOrder(ctx, span, req.openToolOrder)
	if err != nil {
		req.close()
		return nil, err
	}
	req.prefixSeed = historyPrefixSeed(&req.system, req.tools)
	return req, nil
}

func (r *Runner) prepareModelRequest(ctx context.Context, sess *session.Session, tools []llm.ToolDef, anthropic bool) (*modelRequestContext, error) {
	req, err := r.openRequestContext(ctx, sess, r.systemPromptFor(sess), tools, session.SeqRange{}, "")
	if err != nil {
		return nil, err
	}
	if err := req.measureRequest(ctx, anthropic); err != nil {
		req.close()
		return nil, err
	}
	return req, nil
}

func (s *modelRequestContext) measure(ctx context.Context, anthropic bool, price func(int64, int64)) error {
	var system strings.Builder
	err := s.walk(ctx, func(seq int64, message llm.Message) error {
		if seq >= 0 {
			tokens := estimateMessageTokens(message)
			s.tokens += tokens
			if price != nil {
				price(seq, tokens)
			}
		}
		if anthropic {
			return appendWireSystem(&system, message)
		}
		return nil
	}, &s.digest)
	s.wireSystem = system.String()
	return err
}

func (s *modelRequestContext) close() { s.snapshot.Close() }

func (s *modelRequestContext) source(ctx context.Context, visit func(llm.Message) error) error {
	if err := s.validateRequestAttachments(ctx); err != nil {
		return err
	}
	if err := s.walk(ctx, func(_ int64, message llm.Message) error { return visit(message) }, nil); err != nil {
		return err
	}
	return s.validateRequestAttachments(ctx)
}

func (s *modelRequestContext) walk(ctx context.Context, visit func(int64, llm.Message) error, finalDigest *string) error {
	digest := s.prefixSeed
	digestUntil := s.lastSignedOrder
	replay := s.replayCheckpoint
	if finalDigest != nil {
		digestUntil = math.MaxInt64
		replay = nil
	}
	if err := visit(-1, llm.Message{Role: "system", Content: s.system}); err != nil {
		return err
	}
	err := s.walkHistory(ctx, digest, -1, digestUntil, replay, func(item session.ModelContextItem, message llm.Message, nextDigest string, _ bool) error {
		digest = nextDigest
		return visit(item.Event.Seq, message)
	})
	if err != nil {
		return err
	}
	if finalDigest != nil {
		*finalDigest = digest
	}
	if s.instruction != "" {
		return visit(-2, llm.Message{Role: "user", Content: s.instruction})
	}
	return nil
}

func appendWireSystem(system *strings.Builder, message llm.Message) error {
	if (message.Role != "system" && message.Role != "developer") || message.Content == "" {
		return nil
	}
	if system.Len()+len(message.Content)+2 > llm.RequestBufferLimit {
		return session.ErrReadBudget
	}
	if system.Len() > 0 {
		system.WriteString("\n\n")
	}
	system.WriteString(message.Content)
	return nil
}

func (s *modelRequestContext) walkHistory(ctx context.Context, digest string, afterOrder, digestUntil int64, replay *session.ModelRequestCheckpoint, visit func(session.ModelContextItem, llm.Message, string, bool) error) error {
	load := s.runner.tools.loadAttachment
	var changed *error
	var untracked *bool
	if len(s.attachmentVersions) != 0 {
		load, changed, untracked = s.requestAttachmentReader()
	}
	// Pending tool calls of the assistant message just visited: when a damaged
	// history leaves one unanswered, a synthetic result is visited right after
	// the assistant message (before the next user message), because providers
	// reject a tool_use that has no tool_result. Synthetic messages add no
	// prefix-digest entry: the checkpoint a replay agrees on was recorded
	// without them, and both measurement and this walk must agree on the digest.
	var pendingCalls []string
	var pendingItem session.ModelContextItem
	flushPending := func() error {
		if len(pendingCalls) == 0 {
			return nil
		}
		calls := pendingCalls
		pendingCalls = nil
		started := map[string]bool{}
		if s.sess != nil {
			found, err := s.sess.StartedToolCallIDs(ctx, calls)
			if err != nil {
				s.runner.logf("session %s: read started tool calls: %v", s.sess.ID(), err)
			} else {
				started = found
			}
		}
		for _, callID := range calls {
			message := syntheticToolResultMessage(callID, started[callID])
			item := session.ModelContextItem{
				Event: session.Event{Seq: pendingItem.Event.Seq, Type: session.EventToolResult},
				Order: pendingItem.Order,
			}
			if err := visit(item, message, digest, true); err != nil {
				return err
			}
		}
		return nil
	}
	walk := func(item session.ModelContextItem) error {
		if changed != nil {
			*changed, *untracked = nil, false
		}
		message, ok, external := s.contextMessage(item, load)
		if changed != nil && external {
			if *changed != nil {
				return *changed
			}
			external = *untracked
		}
		if !ok {
			return nil
		}
		if historyMessageBytes(message) > llm.RequestBufferLimit {
			return session.ErrReadBudget
		}
		switch message.Role {
		case "assistant":
			if err := flushPending(); err != nil {
				return err
			}
			pendingItem = item
			pendingCalls = toolCallIDsOf(message)
		case "tool":
			pendingCalls = removeToolCallID(pendingCalls, message.ToolCallID)
		default:
			if err := flushPending(); err != nil {
				return err
			}
		}
		needsSignatureCheck := message.Role == "assistant" && item.Order != s.openToolOrder && signedReasoning(message)
		if replay != nil {
			if item.Order <= replay.Order {
				if needsSignatureCheck {
					switch item.SignedDecision {
					case session.SignedReplayKeep:
					case session.SignedReplayDrop:
						message = withoutSignedReasoning(message)
					default:
						return fmt.Errorf("model request: missing signature decision at order %d", item.Order)
					}
				}
				return visit(item, message, digest, external)
			}
			digest = replay.Digest
			replay = nil
		}
		if needsSignatureCheck && message.PrefixDigest != digest {
			message = withoutSignedReasoning(message)
		}
		if item.Order < digestUntil {
			digest = chainPrefixDigest(digest, prefixMessageOf(message))
		}
		return visit(item, message, digest, external)
	}
	if s.span != (session.SeqRange{}) {
		if err := s.snapshot.Walk(ctx, s.span, walk); err != nil {
			return err
		}
		return nil
	}
	if err := s.snapshot.WalkAfter(ctx, afterOrder, walk); err != nil {
		return err
	}
	// A round still pending at the end of the walk is an open tool round (or a
	// handoff); the step has not closed it, so no synthetic answer is invented
	// here. Only a round closed by a following message is answered.
	return nil
}

func (s *modelRequestContext) contextMessage(item session.ModelContextItem, load func(string) ([]byte, error)) (llm.Message, bool, bool) {
	message, ok, external := s.runner.modelMessage(item.Event, item.Offloads, load)
	if item.Edit != nil {
		message.Content = *item.Edit
		message.Blocks = nil
		message.Images = nil
		external = false
	}
	return message, ok, external
}
