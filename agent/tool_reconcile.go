package agent

import (
	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// Synthesizing answers for tool calls a damaged history left unanswered.
//
// A log can hold an assistant message whose tool-call block has no tool/result:
// a failed tool/call or tool/result append can close the step before the answer
// lands, and older builds could close the turn the same way. Providers reject
// such a history outright ("tool result is missing for tool call ..."), which
// makes every later turn of the session fail. Append-only storage cannot insert
// the answer before the user messages that already follow, so the request path
// answers the block in memory, immediately after the assistant message, for as
// long as the damaged row is in the model context.

// toolCallIDsOf returns the tool-call block IDs of one assistant message, in
// the order the model wrote them.
func toolCallIDsOf(message llm.Message) []string {
	if message.Role != "assistant" {
		return nil
	}
	var ids []string
	for _, block := range message.Blocks {
		if block.Type == "tool-call" && block.ID != "" {
			ids = append(ids, block.ID)
		}
	}
	return ids
}

// removeToolCallID drops one answered call from the pending set.
func removeToolCallID(pending []string, callID string) []string {
	for index, id := range pending {
		if id == callID {
			return append(pending[:index], pending[index+1:]...)
		}
	}
	return pending
}

// syntheticToolResultMessage is the in-memory result for one unanswered call.
// The wording and error identity are the same ones the crash-tail repair writes,
// so the model reads one answer whether the repair was durable or in-memory.
func syntheticToolResultMessage(callID string, started bool) llm.Message {
	text, _, _ := session.CloserWording(session.CloseCauseInterrupted, started)
	return llm.Message{
		Role:       "tool",
		Content:    text,
		ToolCallID: callID,
		IsError:    true,
	}
}

// unansweredToolCallIDs lists the tool-call IDs of every assistant message that
// no following tool message answers before the next non-tool message (or the
// end of the stream), in assistant order.
func unansweredToolCallIDs(messages []llm.Message) []string {
	var pending []string
	var missing []string
	for _, message := range messages {
		switch message.Role {
		case "assistant":
			missing = append(missing, pending...)
			pending = toolCallIDsOf(message)
		case "tool":
			pending = removeToolCallID(pending, message.ToolCallID)
		default:
			missing = append(missing, pending...)
			pending = nil
		}
	}
	// A call at the end of the stream is an open tool round, not a damaged
	// closed one: the tool may still be running (a measurement or history read
	// during the step sees it this way). The next request is only built after
	// the step settles its results, so only a round closed by a following
	// message needs an answer here.
	return missing
}

// reconcileToolCallMessages inserts a synthetic tool result immediately after
// every assistant message whose tool-call blocks are unanswered. sources runs
// parallel to messages and gains the assistant message's seq for each inserted
// row, which keeps the "one source per message" invariant its consumers rely on.
func reconcileToolCallMessages(messages []llm.Message, sources []int64, started map[string]bool) ([]llm.Message, []int64) {
	out := make([]llm.Message, 0, len(messages))
	outSources := make([]int64, 0, len(sources))
	var pending []string
	pendingSource := int64(-1)
	flush := func() {
		for _, callID := range pending {
			out = append(out, syntheticToolResultMessage(callID, started[callID]))
			outSources = append(outSources, pendingSource)
		}
		pending = nil
	}
	for index, message := range messages {
		source := int64(-1)
		if index < len(sources) {
			source = sources[index]
		}
		switch message.Role {
		case "assistant":
			flush()
			pending = toolCallIDsOf(message)
			pendingSource = source
			out = append(out, message)
			outSources = append(outSources, source)
		case "tool":
			pending = removeToolCallID(pending, message.ToolCallID)
			out = append(out, message)
			outSources = append(outSources, source)
		default:
			flush()
			out = append(out, message)
			outSources = append(outSources, source)
		}
	}
	return out, outSources
}
