package llm_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
)

// streamWithPurpose runs one request and reports the compact header the server saw.
func streamWithPurpose(t *testing.T, purpose string) string {
	t.Helper()
	var sawCompact string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sawCompact = r.Header.Get("x-deepseek-harness-compact")
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"type\":\"message_stop\"}\n\n"))
	}))
	defer server.Close()

	client := llm.New(llm.Config{
		BaseURL:  server.URL,
		APIKey:   "k",
		Model:    "m",
		Protocol: llm.ProtocolAnthropicMessages,
	})
	// The answer is empty on purpose: this test is about the request's headers, and
	// an empty stream is the cheapest way to observe them.
	_, _ = client.Stream(context.Background(), llm.Request{
		Model:    "m",
		Messages: []llm.Message{{Role: "user", Content: "hi"}},
		Purpose:  purpose,
	}, func(llm.Chunk) error { return nil })
	return sawCompact
}

// TestCompactionPurposeIsMarkedOnTheWire gives the summarization call an identity a
// deployment can see: it is nobody's turn, and it is the one request whose cost is
// attributable to a fold rather than to a conversation.
//
// DSH marks it the same way (llm-deepseek/src/adapter.ts: the deepseek adapter sets
// `x-deepseek-harness-compact: 1` when the request purpose is compaction).
func TestCompactionPurposeIsMarkedOnTheWire(t *testing.T) {
	if got := streamWithPurpose(t, llm.PurposeCompaction); got != "1" {
		t.Fatalf("compaction request carried %q, want the marker", got)
	}
}

// TestOrdinaryRequestCarriesNoCompactMarker keeps every conversation request exactly
// as it was: the marker is metadata for one auxiliary call, not a general header.
func TestOrdinaryRequestCarriesNoCompactMarker(t *testing.T) {
	if got := streamWithPurpose(t, ""); got != "" {
		t.Fatalf("an ordinary request carried %q, want no marker", got)
	}
}
