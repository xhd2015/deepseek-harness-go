package api

import (
	"fmt"
	"testing"
)

// TestSteerIsAcceptedRatherThanRefused pins the contract the page depends on: a steer
// prompt is accepted, never answered with CodeBusy. Where it runs (the next step
// boundary or the next turn) is the agent's queue, which agent/inbox_test.go covers.
func TestSteerIsAcceptedRatherThanRefused(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	for attempt := 0; attempt < 2; attempt++ {
		response := f.invoke(t, "session/prompt", map[string]any{"request": map[string]any{
			"sessionId": opened.ID(),
			"requestId": fmt.Sprintf("rpc-%d", attempt),
			"mode":      "steer",
			"content":   []any{map[string]any{"type": "text", "text": "steer"}},
		}})
		if response.Error != nil && response.Error.Code == CodeBusy {
			t.Fatal("a steer prompt was refused as busy")
		}
	}
}
