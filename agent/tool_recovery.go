package agent

import (
	"context"
	"encoding/json"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// stepToolRecovery tracks every tool-call block of one step's assistant message.
//
// DSH builds the same set from the session's own events (ToolCallRecovery): it
// observes assistant/message, then answers pending blocks when a step ends early.
// dsh-go seeds this before any tool/call row is appended, so a failed tool/call
// append cannot hide a block: the assistant message already committed the
// tool-call, and without a result every later request would carry a dangling
// tool_use the provider rejects.
type stepToolRecovery struct {
	blocks  []llm.ContentBlock
	seqs    map[string]int64 // call ID -> committed tool/call seq; absent = never started
	settled map[string]bool  // unanswered calls this recovery already wrote a result for
}

func newStepToolRecovery(blocks []llm.ContentBlock) *stepToolRecovery {
	recovery := &stepToolRecovery{seqs: map[string]int64{}, settled: map[string]bool{}}
	for _, block := range blocks {
		if block.Type != "tool-call" || block.ID == "" {
			continue
		}
		recovery.blocks = append(recovery.blocks, block)
	}
	return recovery
}

// markStarted records that a tool/call row was committed for this call.
func (r *stepToolRecovery) markStarted(callID string, seq int64) {
	if r == nil || callID == "" || seq <= 0 {
		return
	}
	r.seqs[callID] = seq
}

// empty reports whether the assistant message carried no tool-call blocks.
func (r *stepToolRecovery) empty() bool {
	return r == nil || len(r.blocks) == 0
}

// settle writes a result for every call in the assistant message that still has
// none. Calls with a committed tool/call row use the session's tool-result index
// and the "outcome unknown" wording; blocks whose tool/call row was never written
// are answered directly with the "not started" wording, because no result can
// exist for them yet.
//
// On error the caller must leave the step open: a step/end without the result
// would turn a transient write failure into a forever-unsendable history.
func (r *Runner) settleToolRecovery(sess *session.Session, turn, step int, recovery *stepToolRecovery) error {
	if recovery.empty() {
		return nil
	}
	// A handed-off question stays open for the next process.
	if r.handoffFor(sess.ID()) {
		return nil
	}
	var sequences []int64
	ids := make(map[int64]string)
	for _, block := range recovery.blocks {
		seq, started := recovery.seqs[block.ID]
		if !started {
			continue
		}
		sequences = append(sequences, seq)
		ids[seq] = block.ID
	}
	if err := sess.AppendMissingToolResults(context.Background(), sequences, func(seq int64) (json.RawMessage, error) {
		// An interrupted tool may already have had side effects. Mark the
		// outcome unknown so the model can check before it retries.
		text, code, name := session.CloserWording(session.CloseCauseInterrupted, true)
		return session.EncodeData(toolResultEventData(turn, step, ids[seq], text, code, name))
	}); err != nil {
		return err
	}
	for _, block := range recovery.blocks {
		if _, started := recovery.seqs[block.ID]; started {
			continue
		}
		if recovery.settled[block.ID] {
			continue
		}
		text, code, name := session.CloserWording(session.CloseCauseInterrupted, false)
		// No tool/call row exists, so there is no call seq to cite; the result is
		// still a surface event that answers the assistant's tool_use block.
		if _, err := sess.AppendSurface(session.EventToolResult, toolResultEventData(turn, step, block.ID, text, code, name)); err != nil {
			return err
		}
		recovery.settled[block.ID] = true
	}
	return nil
}

// toolResultEventData is the durable tool/result payload for a synthetic answer,
// matching the shape appendToolResult writes for an executed tool.
func toolResultEventData(turn, step int, callID, text, code, name string) map[string]any {
	return map[string]any{
		"turn": turn,
		"step": step,
		"message": map[string]any{
			"id":         session.NewID(),
			"role":       "tool",
			"toolCallId": callID,
			"content":    []any{map[string]any{"type": "text", "text": text}},
			"source":     map[string]any{"kind": "tool", "callId": callID},
			"isError":    true,
		},
		"error": map[string]any{"name": name, "code": code},
	}
}
