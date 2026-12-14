package agent

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestSummaryFallsBackWhenTheModelFails keeps a compaction working even when the
// summary call does not: refusing to compact would leave the session over its
// window and unable to run at all.
func TestSummaryFallsBackWhenTheModelFails(t *testing.T) {
	store := newTestStore(t)
	runner := New(Config{
		Catalog: budgetCatalog(), Provider: "big", Model: "big-model", Store: store,
		Compaction: &CompactionConfig{ContextWindowTokens: 200000},
	})
	runner.SetSummarizer(func(ctx context.Context, opened *session.Session, span session.SeqRange) (string, error) {
		return "", errors.New("summarizer exploded")
	})
	opened := newTestSession(t, store)
	for i := 0; i < 20; i++ {
		if _, err := opened.Append(session.EventUserMessage, map[string]any{
			"content": []map[string]any{{"type": "text", "text": strings.Repeat("x", 2000)}},
		}); err != nil {
			t.Fatal(err)
		}
	}
	budget := &session.CompactionBudget{ContextWindowTokens: 100000, RetainTokens: 500, ThresholdTokens: 80000, WindowSource: "test"}
	compacted, err := runner.compactSurface(context.Background(), opened, budget, nil, "")
	if err != nil && !strings.Contains(err.Error(), "ineffective") {
		t.Fatalf("a summarizer failure must not fail the compaction: %v", err)
	}
	if !compacted {
		t.Fatal("nothing was compacted after the summarizer failed")
	}
	// The replacement is the model-free notice, not an empty summary.
	var found bool
	for _, event := range opened.Events() {
		if event.Type == session.EventCompactionSummary {
			found = true
			if !strings.Contains(string(event.Data), "compacted") {
				t.Fatalf("summary = %s", event.Data)
			}
		}
	}
	if !found {
		t.Fatal("no summary event was written")
	}
}

// spanEvent is one user message of a given size, for replay tests.
func spanEvent(seq int64, text string) session.Event {
	return session.Event{
		Seq:  seq,
		Type: session.EventUserMessage,
		Data: []byte(`{"content":[{"type":"text","text":"` + text + `"}]}`),
	}
}

// TestSpanReplayCoversTheWholeSpanOnABigWindow is the regression this exists for:
// a 575k-token span on a 1M-window model was replayed as its last 120k characters,
// so every human turn in it -- including the request that started the work -- never
// reached the summarizer, and the checkpoint it wrote said the ask was lost.
func TestSpanReplayCoversTheWholeSpanOnABigWindow(t *testing.T) {
	ask := "ASK: why does the app keep showing this dialog? " + strings.Repeat("a", 1000)
	events := []session.Event{
		spanEvent(1, ask),
		spanEvent(2, strings.Repeat("b", 800_000)),
		spanEvent(3, strings.Repeat("c", 800_000)),
		spanEvent(4, strings.Repeat("d", 800_000)),
	}
	replayed, truncated, chars := spanReplay(events, session.SeqRange{Start: 1, End: 4}, 1_000_000)
	if truncated {
		t.Fatalf("a 1M window replayed only %d of the span's characters", chars)
	}
	if len(replayed) != 4 {
		t.Fatalf("replayed %d messages, want all 4", len(replayed))
	}
	if !strings.Contains(replayed[0].Content, "ASK: why does the app keep showing this dialog?") {
		t.Fatalf("the request is missing from the replay: %q", replayed[0].Content[:80])
	}
}

// TestSpanReplayKeepsBothEndsWhenTheWindowIsSmall pins the rule for a span the
// route cannot hold: the head survives because the ask lives there, the newest
// messages survive because the retained tail continues from them, and the gap says
// so instead of reading as continuity.
func TestSpanReplayKeepsBothEndsWhenTheWindowIsSmall(t *testing.T) {
	ask := "ASK: find the source of the popup"
	events := []session.Event{
		spanEvent(1, ask),
		spanEvent(2, strings.Repeat("b", 800_000)),
		spanEvent(3, strings.Repeat("c", 800_000)),
		spanEvent(4, "NEWEST: the popup is triggered by the poller"),
	}
	replayed, truncated, _ := spanReplay(events, session.SeqRange{Start: 1, End: 4}, 32_000)
	if !truncated {
		t.Fatal("a 32k window replayed a 1.6MB span whole")
	}
	if !strings.Contains(replayed[0].Content, ask) {
		t.Fatalf("the request was cut from the head: %q", replayed[0].Content[:60])
	}
	last := replayed[len(replayed)-1]
	if !strings.Contains(last.Content, "NEWEST") {
		t.Fatalf("the newest message was cut: %q", last.Content[:60])
	}
	var gap bool
	for _, message := range replayed {
		if strings.Contains(message.Content, "omitted here") {
			gap = true
		}
	}
	if !gap {
		t.Fatal("a cut replay must say that the middle was omitted")
	}
}

// TestSummaryReplayCharsFollowsTheRouteWindow keeps the budget tied to the model
// that will answer: a bigger window is a bigger read, not a fixed cap.
func TestSummaryReplayCharsFollowsTheRouteWindow(t *testing.T) {
	if got, want := summaryReplayChars(0), compactionSummaryInputChars; got != want {
		t.Fatalf("unknown window = %d, want the fallback %d", got, want)
	}
	small, big := summaryReplayChars(32_000), summaryReplayChars(1_000_000)
	if small >= big {
		t.Fatalf("budgets do not follow the window: 32k -> %d, 1M -> %d", small, big)
	}
	if small < 32_000*charsPerToken/2 {
		t.Fatalf("a 32k window may send at least half of itself: %d", small)
	}
}
