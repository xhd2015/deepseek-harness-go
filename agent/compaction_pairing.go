package agent

import (
	"encoding/json"

	"github.com/xhd2015/deepseek-harness-go/session"
)

type compactionNode struct {
	Seq        int64
	Type       string
	price      int64
	turn       int64
	step       int64
	calls      int
	checkpoint bool
}

func compactionNodeOf(event session.Event) compactionNode {
	node := compactionNode{Seq: event.Seq, Type: event.Type, price: eventTokens(event)}
	switch event.Type {
	case session.EventAssistantMessage, session.EventToolResult:
		node.turn = eventTurn(event)
		node.step = eventStep(event)
		if event.Type == session.EventAssistantMessage {
			node.calls = assistantToolCalls(event)
		}
	case session.EventUserMessage:
		var value struct {
			Source struct {
				Kind string `json:"kind"`
			} `json:"source"`
		}
		node.checkpoint = json.Unmarshal(event.Data, &value) == nil && value.Source.Kind == "compact-checkpoint"
	}
	return node
}

// balancedCuts reports whether each cut in a surface separates whole tool calls.
//
// cuts[i] is the cut before surface node i and cuts[len(surface)] the cut after
// the tail. A cut is balanced when every assistant tool-call before it has its
// tool/result there too.
//
// A step that already ended closes its own leftovers. A failed step can append
// tool-calls whose results never arrive, and without that closure one failed step
// freezes every later cut, so a compaction can only re-summarize the previous
// checkpoint (DSH's compaction/src/tool-pairing.ts: applyDelta and
// closeEndedStepsFromLog).
func balancedCuts(events []session.Event, surface []compactionNode) []bool {
	cuts := make([]bool, len(surface)+1)
	cuts[0] = true
	type stepKey = [2]int64
	ended := make(map[stepKey]bool)
	for _, event := range events {
		if event.Type == session.EventStepEnd {
			ended[stepKey{eventTurn(event), eventStep(event)}] = true
		}
	}
	lastNode := make(map[stepKey]int)
	for i, event := range surface {
		if event.Type == session.EventAssistantMessage || event.Type == session.EventToolResult {
			lastNode[stepKey{event.turn, event.step}] = i
		}
	}
	leftover := map[stepKey]int{}
	inProgress := 0
	for i, event := range surface {
		switch event.Type {
		case session.EventAssistantMessage, session.EventToolResult:
			key := stepKey{event.turn, event.step}
			if event.Type == session.EventAssistantMessage {
				calls := event.calls
				leftover[key] += calls
				inProgress += calls
			} else if leftover[key] > 0 {
				leftover[key]--
				inProgress--
			}
			if ended[key] && lastNode[key] == i {
				inProgress -= leftover[key]
				delete(leftover, key)
			}
		}
		cuts[i+1] = inProgress == 0
	}
	return cuts
}

// assistantToolCalls counts the tool-call blocks one assistant message carries.
func assistantToolCalls(event session.Event) int {
	var data struct {
		Message struct {
			Content []struct {
				Type string `json:"type"`
			} `json:"content"`
		} `json:"message"`
	}
	if json.Unmarshal(event.Data, &data) != nil {
		return 0
	}
	count := 0
	for _, block := range data.Message.Content {
		if block.Type == "tool-call" {
			count++
		}
	}
	return count
}
