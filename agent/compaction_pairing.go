package agent

import (
	"encoding/json"

	"github.com/xhd2015/deepseek-harness-go/session"
)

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
func balancedCuts(events []session.Event, surface []session.Event) []bool {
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
			lastNode[stepKey{eventTurn(event), eventStep(event)}] = i
		}
	}
	leftover := map[stepKey]int{}
	inProgress := 0
	for i, event := range surface {
		switch event.Type {
		case session.EventAssistantMessage, session.EventToolResult:
			key := stepKey{eventTurn(event), eventStep(event)}
			if event.Type == session.EventAssistantMessage {
				calls := assistantToolCalls(event)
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
