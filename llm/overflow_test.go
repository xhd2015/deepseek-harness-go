package llm

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
)

// TestOverflowIsClassifiedAsItsOwnCode: the turn loop recovers from a prompt that
// is too large, so this condition cannot share INVALID_REQUEST (or a provider's
// own spelling) with requests that can never work.
func TestOverflowIsClassifiedAsItsOwnCode(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"code":"invalid-argument","error":"Failed to start sampling: [input_too_large] The prompt is too long for this model's context window (506814 tokens > 500000 tokens)"}`))
	}))
	defer server.Close()
	client := New(Config{BaseURL: server.URL, APIKey: "k", Protocol: ProtocolAnthropicMessages})
	_, err := client.Stream(context.Background(), Request{Model: "m", Messages: []Message{{Role: "user", Content: "hi"}}}, func(Chunk) error { return nil })
	failure := failureOfErr(t, err)
	if failure.Code != CodeContextWindowExceeded {
		t.Fatalf("code = %q, want %q", failure.Code, CodeContextWindowExceeded)
	}
}

// TestOverflowInsideAStreamIsClassifiedToo: the same condition can arrive as an
// error event after the stream opened, and it must not become a plain PROVIDER.
func TestOverflowInsideAStreamIsClassifiedToo(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"prompt is too long: 506814 tokens\"}}\n\n"))
	}))
	defer server.Close()
	client := New(Config{BaseURL: server.URL, APIKey: "k", Protocol: ProtocolAnthropicMessages})
	_, err := client.Stream(context.Background(), Request{Model: "m", Messages: []Message{{Role: "user", Content: "hi"}}}, func(Chunk) error { return nil })
	failure := failureOfErr(t, err)
	if failure.Code != CodeContextWindowExceeded {
		t.Fatalf("code = %q, want %q", failure.Code, CodeContextWindowExceeded)
	}
}

func failureOfErr(t *testing.T, err error) *Failure {
	t.Helper()
	if err == nil {
		t.Fatal("expected a failure")
	}
	failure, ok := err.(*Failure)
	if !ok {
		t.Fatalf("error = %T %v, want *Failure", err, err)
	}
	return failure
}
