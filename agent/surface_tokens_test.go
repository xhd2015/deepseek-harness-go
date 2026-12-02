package agent

import (
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestSurfaceTokensIgnoreTheReplayCopy is the root cause of repeated compaction:
// an assistant/message row stores the whole replayed stream beside the message, and
// measuring the row counts a copy the model never receives. Two sessions with the
// same conversation must measure the same however much replay they logged.
func TestSurfaceTokensIgnoreTheReplayCopy(t *testing.T) {
	runner := New(Config{Provider: "p", Model: "m"})
	small := newSurfaceSession(t, "small")
	large := newSurfaceSession(t, "large")

	// Same message, different replay bulk.
	appendAssistant(t, small, "the answer is 42", strings.Repeat("a", 100))
	appendAssistant(t, large, "the answer is 42", strings.Repeat("a", 2_000_000))

	gotSmall := runner.surfaceTokens(small)
	gotLarge := runner.surfaceTokens(large)
	if gotSmall != gotLarge {
		t.Fatalf("the same message measured %d tokens with a small replay and %d with a large one", gotSmall, gotLarge)
	}
	if gotSmall == 0 {
		t.Fatal("the message measured as zero tokens")
	}
}

// TestSurfaceTokensCountWhatIsSent keeps the estimate honest in the other
// direction: more conversation must measure more.
func TestSurfaceTokensCountWhatIsSent(t *testing.T) {
	runner := New(Config{Provider: "p", Model: "m"})
	base := newSurfaceSession(t, "base")
	more := newSurfaceSession(t, "more")

	appendUser(t, base, "one question")
	appendUser(t, more, "one question")
	appendUser(t, more, strings.Repeat("a longer question ", 100))

	if runner.surfaceTokens(base) >= runner.surfaceTokens(more) {
		t.Fatalf("a longer conversation did not measure larger: %d vs %d",
			runner.surfaceTokens(base), runner.surfaceTokens(more))
	}
}

func newSurfaceSession(t *testing.T, id string) *session.Session {
	t.Helper()
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), id)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	t.Cleanup(func() { _ = opened.Close() })
	return opened
}

func appendUser(t *testing.T, opened *session.Session, text string) {
	t.Helper()
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"content": []map[string]any{{"type": "text", "text": text}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatal(err)
	}
}

func appendAssistant(t *testing.T, opened *session.Session, text, replay string) {
	t.Helper()
	if _, err := opened.Append(session.EventAssistantMessage, map[string]any{
		"message": map[string]any{
			"content": []map[string]any{{"type": "text", "text": text}},
		},
		"stream": replay,
	}); err != nil {
		t.Fatal(err)
	}
}
