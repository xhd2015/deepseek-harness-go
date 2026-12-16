package agent

import (
	"context"
	"encoding/json"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// modelRequestContext retains one stable view for preflight and every retry of
// the same request. The actual messages are visited one at a time.
type modelRequestContext struct {
	runner      *Runner
	snapshot    *session.ModelContextSnapshot
	tools       json.RawMessage
	system      string
	wireSystem  string
	instruction string
	span        session.SeqRange
	tokens      int64
	digest      string
	openTool    int64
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
	req := &modelRequestContext{runner: r, system: prompt, span: span, instruction: instruction,
		snapshot: snapshot, tools: schema, openTool: -1}
	if instruction == "" {
		req.openTool, err = snapshot.OpenToolAssistant(ctx)
		if err != nil {
			req.close()
			return nil, err
		}
	}
	return req, nil
}

func (r *Runner) prepareModelRequest(ctx context.Context, sess *session.Session, tools []llm.ToolDef, anthropic bool) (*modelRequestContext, error) {
	req, err := r.openRequestContext(ctx, sess, r.systemPromptFor(sess), tools, session.SeqRange{}, "")
	if err != nil {
		return nil, err
	}
	if err := req.measure(ctx, anthropic, nil); err != nil {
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
		if anthropic && (message.Role == "system" || message.Role == "developer") && message.Content != "" {
			if system.Len()+len(message.Content)+2 > llm.RequestBufferLimit {
				return session.ErrReadBudget
			}
			if system.Len() > 0 {
				system.WriteString("\n\n")
			}
			system.WriteString(message.Content)
		}
		return nil
	}, &s.digest)
	s.wireSystem = system.String()
	return err
}

func (s *modelRequestContext) close() { s.snapshot.Close() }

func (s *modelRequestContext) source(ctx context.Context, visit func(llm.Message) error) error {
	return s.walk(ctx, func(_ int64, message llm.Message) error { return visit(message) }, nil)
}

func (s *modelRequestContext) walk(ctx context.Context, visit func(int64, llm.Message) error, finalDigest *string) error {
	digest := historyPrefixSeed(&s.system, s.tools)
	if err := visit(-1, llm.Message{Role: "system", Content: s.system}); err != nil {
		return err
	}
	err := s.snapshot.Walk(ctx, s.span, func(item session.ModelContextItem) error {
		message, ok := s.runner.modelMessage(item.Event, item.Offloads)
		if !ok {
			return nil
		}
		if item.Edit != nil {
			message.Content = *item.Edit
			message.Blocks = nil
			message.Images = nil
		}
		if historyMessageBytes(message) > llm.RequestBufferLimit {
			return session.ErrReadBudget
		}
		if message.Role == "assistant" && item.Event.Seq != s.openTool &&
			signedReasoning(message) && message.PrefixDigest != digest {
			message = withoutSignedReasoning(message)
		}
		digest = chainPrefixDigest(digest, prefixMessageOf(message))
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
