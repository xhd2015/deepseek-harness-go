package llm

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func chatStreamServer(t *testing.T, body string) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(server.Close)
	return server
}

// TestMissingFinishReasonIsTransportWhenTheProviderSupportsIt: a provider that
// always names the finish reason has been cut short when the stream ends without
// one; treating that as "stop" turns a dropped connection into a finished answer.
func TestMissingFinishReasonIsTransportWhenTheProviderSupportsIt(t *testing.T) {
	body := "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n" +
		"data: [DONE]\n\n"
	server := chatStreamServer(t, body)
	client := New(Config{BaseURL: server.URL, APIKey: "k", Protocol: ProtocolOpenAIChat, SupportsFinishReason: true})
	_, err := client.Stream(context.Background(), Request{Model: "m", Messages: []Message{{Role: "user", Content: "hi"}}}, func(Chunk) error { return nil })
	if err == nil || !strings.Contains(err.Error(), "finish_reason") {
		t.Fatalf("error = %v, want a finish_reason failure", err)
	}
	failure, ok := err.(*Failure)
	if !ok || failure.Code != "TRANSPORT" {
		t.Fatalf("failure = %#v, want TRANSPORT", err)
	}
}

// TestMissingFinishReasonIsToleratedByDefault: the compat flag is off unless the
// catalog says the provider always sends one.
func TestMissingFinishReasonIsToleratedByDefault(t *testing.T) {
	body := "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n" +
		"data: [DONE]\n\n"
	server := chatStreamServer(t, body)
	client := New(Config{BaseURL: server.URL, APIKey: "k", Protocol: ProtocolOpenAIChat})
	completion, err := client.Stream(context.Background(), Request{Model: "m", Messages: []Message{{Role: "user", Content: "hi"}}}, func(Chunk) error { return nil })
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	if completion.Text != "hi" {
		t.Fatalf("text = %q", completion.Text)
	}
}
