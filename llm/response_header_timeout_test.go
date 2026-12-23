package llm

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// A provider that accepts the connection and never writes response headers
// must fail as a transport error after the configured bound, not hold the step
// until the ten-minute overall client timeout.
func TestStreamStalledResponseHeaderTimesOut(t *testing.T) {
	server := newStalledServer(t)
	client := New(Config{
		BaseURL:               server,
		Model:                 "m",
		Protocol:              ProtocolOpenAIChat,
		ResponseHeaderTimeout: 50 * time.Millisecond,
	})
	start := time.Now()
	_, err := client.Stream(t.Context(), Request{
		Messages: []Message{{Role: "user", Content: "hi"}},
	}, nil)
	if err == nil {
		t.Fatal("Stream succeeded against an upstream that never answered")
	}
	failure, ok := err.(*Failure)
	if !ok || failure.Code != "TRANSPORT" {
		t.Fatalf("error = %T %v, want TRANSPORT failure", err, err)
	}
	if !strings.Contains(failure.Message, "timeout awaiting response headers") {
		t.Fatalf("message = %q, want the response-header timeout", failure.Message)
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("took %s, want the 50ms bound", elapsed)
	}
}

// newStalledServer starts an upstream that reads the request and never writes
// a response, releasing it when the test ends.
func newStalledServer(t *testing.T) string {
	t.Helper()
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		<-release
	}))
	t.Cleanup(func() {
		close(release)
		server.Close()
	})
	return server.URL
}
