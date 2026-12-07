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
	position := make(map[int64]int, len(surface))
	for index, event := range surface {
		position[event.Seq] = index
	}
	leftover := map[[2]int64]int{}
	inProgress := 0
	last := -1
	for _, event := range events {
		if event.Type == session.EventStepEnd {
			key := [2]int64{eventTurn(event), eventStep(event)}
			if closed := leftover[key]; closed > 0 {
				inProgress -= closed
				leftover[key] = 0
				if last >= 0 {
					cuts[last+1] = inProgress == 0
				}
			}
			continue
		}
		index, ok := position[event.Seq]
		if !ok {
			continue
		}
		switch event.Type {
		case session.EventAssistantMessage:
			if calls := assistantToolCalls(event); calls > 0 {
				key := [2]int64{eventTurn(event), eventStep(event)}
				leftover[key] += calls
				inProgress += calls
			}
		case session.EventToolResult:
			// Only a result that answers an outstanding call closes it. DSH's
			// counter decrements unconditionally, which a log whose call rows are
			// absent (a hand-built or legacy surface) would drive negative and leave
			// every cut unbalanced -- compaction could never select a range again.
			key := [2]int64{eventTurn(event), eventStep(event)}
			if leftover[key] > 0 {
				leftover[key]--
				inProgress--
			}
		}
		cuts[index+1] = inProgress == 0
		last = index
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
