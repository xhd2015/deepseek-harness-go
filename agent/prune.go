package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// Pruning is the model-free half of keeping a session small.
//
// A long tool result is worth keeping in outline and worthless in full: the model
// already read it, and its middle is what it will never need again. Pruning cuts
// that middle and records the replacement the same way a compaction does — a
// `compaction/prune` shadow price followed immediately by the replacement — so a
// reader can subtract the old node's cost without keeping per-node prices.

// Prune defaults, matching DSH's compaction-tool-result-pruner.
const (
	// pruneThresholdChars is the size above which a result is worth cutting.
	pruneThresholdChars = 8192
	// pruneHeadChars is what stays from the start, where the shape of the output
	// usually lives.
	pruneHeadChars = 4096
	// pruneTailChars is what stays from the end, where the conclusion usually is.
	pruneTailChars = 1024
)

// PruneConfig is the pruner's policy. A zero field keeps the default, so a caller
// that only wants to move one number writes only that one.
type PruneConfig struct {
	ThresholdChars int
	HeadChars      int
	TailChars      int
}

// withDefaults fills the unset fields with DSH's values.
func (c PruneConfig) withDefaults() PruneConfig {
	out := c
	if out.ThresholdChars <= 0 {
		out.ThresholdChars = pruneThresholdChars
	}
	if out.HeadChars <= 0 {
		out.HeadChars = pruneHeadChars
	}
	if out.TailChars <= 0 {
		out.TailChars = pruneTailChars
	}
	return out
}

// pruneMarker is the text that marks the cut. It is deliberately loud: a model
// that reads a silently shortened result will assume nothing was removed.
const pruneMarker = "\n\n[... tool result middle pruned ...]\n\n"

// validate checks that a pruned result will fit on the next pass.
func (c PruneConfig) validate() error {
	available := c.ThresholdChars - utf8.RuneCountInString(pruneMarker)
	if c.HeadChars > available || c.TailChars > available-c.HeadChars {
		return fmt.Errorf("prune threshold %d cannot fit the head (%d), marker, and tail (%d)",
			c.ThresholdChars, c.HeadChars, c.TailChars)
	}
	return nil
}

// PruneResult reports one pass over a session.
type PruneResult struct {
	// Pruned is how many results were replaced.
	Pruned int
	// CharsRemoved is how much text the replacements saved.
	CharsRemoved int
}

// PruneSession cuts the over-budget tool results on the current surface.
//
// Only the surface is considered: a result an earlier compaction already replaced
// is not sent to the model, so cutting it again would spend writes on bytes nobody
// reads.
func (r *Runner) PruneSession(opened *session.Session) (PruneResult, error) {
	policy := r.cfg.Prune.withDefaults()
	if err := policy.validate(); err != nil {
		return PruneResult{}, err
	}
	result := PruneResult{}
	surface, err := opened.ReadModelContextEvents(context.Background(), session.SeqRange{}, session.EventToolResult)
	if err != nil {
		return result, err
	}
	for _, event := range surface {
		if event.Type != session.EventToolResult {
			continue
		}
		var payload struct {
			Message json.RawMessage `json:"message"`
		}
		if json.Unmarshal(event.Data, &payload) != nil {
			continue
		}
		var message map[string]any
		if json.Unmarshal(payload.Message, &message) != nil {
			continue
		}
		blocks, ok := message["content"].([]any)
		if !ok {
			continue
		}
		pruned, removed, err := pruneBlocksWith(blocks, policy)
		if err != nil {
			return result, err
		}
		if pruned == nil {
			continue
		}
		message["content"] = pruned
		// The shadow price first: the replacement must follow it immediately, so a
		// reader that walks the log prices the node it is about to replace.
		if _, err := opened.Append(session.EventCompactionPrune, map[string]any{
			"shadowedRange":      session.SeqRange{Start: event.Seq, End: event.Seq},
			"shadowedSeqs":       []int64{event.Seq},
			"shadowedTokenCount": estimateTokens(resultText(blocks)),
		}); err != nil {
			return result, err
		}
		raw, err := session.EncodeData(map[string]any{
			"turn":    eventTurn(event),
			"step":    eventStep(event),
			"message": message,
		})
		if err != nil {
			return result, err
		}
		if _, err := opened.AppendReplacing(session.EventToolResult, raw, session.SeqRange{
			Start: event.Seq,
			End:   event.Seq,
		}); err != nil {
			return result, err
		}
		result.Pruned++
		result.CharsRemoved += removed
	}
	return result, nil
}

// pruneBlocksWith cuts the text middle according to a validated policy.
func pruneBlocksWith(blocks []any, policy PruneConfig) ([]any, int, error) {
	total := countResultText(blocks)
	if total <= policy.ThresholdChars {
		return nil, 0, nil
	}
	removedStart := policy.HeadChars
	removedEnd := total - policy.TailChars
	pruned := make([]any, 0, len(blocks)+1)
	consumed := 0
	inserted := false
	for _, block := range blocks {
		record, text, ok := pruneTextBlock(block)
		if !ok {
			pruned = append(pruned, block)
			continue
		}
		points := []rune(text)
		blockStart := consumed
		blockEnd := blockStart + len(points)
		headEnd := min(len(points), max(0, removedStart-blockStart))
		tailStart := min(len(points), max(0, removedEnd-blockStart))
		intersects := blockStart < removedEnd && blockEnd > removedStart
		marker := ""
		if intersects && !inserted {
			marker = pruneMarker
			inserted = true
		}
		replacement := string(points[:headEnd]) + marker + string(points[tailStart:])
		if replacement != "" {
			updated := map[string]any{}
			for key, value := range record {
				updated[key] = value
			}
			updated["text"] = replacement
			pruned = append(pruned, updated)
		}
		consumed = blockEnd
	}
	if !inserted {
		return nil, 0, fmt.Errorf("tool result prune could not locate the text to remove")
	}
	after := countResultText(pruned)
	if after >= total || after > policy.ThresholdChars {
		return nil, 0, fmt.Errorf("tool result prune must shrink %d characters to at most %d; got %d",
			total, policy.ThresholdChars, after)
	}
	return pruned, total - after, nil
}

// pruneTextBlock checks the text fields read from a persisted content block.
func pruneTextBlock(block any) (map[string]any, string, bool) {
	record, ok := block.(map[string]any)
	if !ok || record["type"] != "text" {
		return nil, "", false
	}
	text, ok := record["text"].(string)
	return record, text, ok
}

// countResultText measures only text blocks in Unicode code points.
func countResultText(blocks []any) int {
	count := 0
	for _, block := range blocks {
		if _, text, ok := pruneTextBlock(block); ok {
			count += utf8.RuneCountInString(text)
		}
	}
	return count
}

// resultText concatenates a result's text blocks for pricing it.
func resultText(blocks []any) string {
	var combined strings.Builder
	for _, block := range blocks {
		if _, text, ok := pruneTextBlock(block); ok {
			combined.WriteString(text)
		}
	}
	return combined.String()
}

// eventTurn reads one event's turn, or zero.
func eventTurn(event session.Event) int64 { return eventNumber(event, "turn") }

// eventStep reads one event's step, or zero.
func eventStep(event session.Event) int64 { return eventNumber(event, "step") }

// eventNumber reads one integer field out of an event payload.
func eventNumber(event session.Event, field string) int64 {
	var payload map[string]any
	if json.Unmarshal(event.Data, &payload) != nil {
		return 0
	}
	value, ok := toInt(payload[field])
	if !ok {
		return 0
	}
	return value
}
