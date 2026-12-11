package llm_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
)

// An Anthropic-shaped body sent to a bearer gateway must present a bearer token.
//
// This is the defect that made a packed client answer "unauthorized" on every turn while its own
// catalog listing succeeded with the same token: the listing is a GET with a bearer header, and the
// turn was a POST that switched to x-api-key because the body was Anthropic.
//
// The assertion is on the header the server actually received, which is the only place the choice is
// visible.
func TestAnthropicBodyCanUseBearerHeader(t *testing.T) {
	var sawAuthorization, sawXAPIKey string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sawAuthorization = r.Header.Get("Authorization")
		sawXAPIKey = r.Header.Get("x-api-key")
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"type\":\"message_stop\"}\n\n"))
	}))
	defer server.Close()

	client := llm.New(llm.Config{
		BaseURL:    server.URL,
		APIKey:     "k",
		Model:      "m",
		Protocol:   llm.ProtocolAnthropicMessages,
		AuthHeader: llm.AuthHeaderBearer,
	})
	_, _ = client.Stream(context.Background(), llm.Request{
		Model:    "m",
		Messages: []llm.Message{{Role: "user", Content: "hi"}},
	}, func(llm.Chunk) error { return nil })

	if sawAuthorization != "Bearer k" {
		t.Fatalf("Authorization = %q, want %q (x-api-key was %q)", sawAuthorization, "Bearer k", sawXAPIKey)
	}
	if sawXAPIKey != "" {
		t.Fatalf("a bearer route also sent x-api-key: %q", sawXAPIKey)
	}
}

// A route that declares nothing keeps the protocol's own convention, so a direct Anthropic provider
// still receives x-api-key and no bearer token.
func TestAnthropicBodyKeepsXAPIKeyWhenUndeclared(t *testing.T) {
	var sawAuthorization, sawXAPIKey string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sawAuthorization = r.Header.Get("Authorization")
		sawXAPIKey = r.Header.Get("x-api-key")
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
	_, _ = client.Stream(context.Background(), llm.Request{
		Model:    "m",
		Messages: []llm.Message{{Role: "user", Content: "hi"}},
	}, func(llm.Chunk) error { return nil })

	if sawXAPIKey != "k" {
		t.Fatalf("x-api-key = %q, want %q", sawXAPIKey, "k")
	}
	if sawAuthorization != "" {
		t.Fatalf("an undeclared route also sent Authorization: %q", sawAuthorization)
	}
}
