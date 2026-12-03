package llm

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
)

// failureOfStream drives one stream with no retrying caller, so the test reads the
// decoder's own failure instead of the policy's verdict on it.
func failureOfStream(t *testing.T, client *Client) *Failure {
	t.Helper()
	_, err := client.Stream(context.Background(), Request{
		Model:    "m",
		Messages: []Message{{Role: "user", Content: "hi"}},
	}, func(Chunk) error { return nil })
	if err == nil {
		t.Fatal("expected an error")
	}
	var failure *Failure
	if !errors.As(err, &failure) {
		t.Fatalf("error = %T %v, want *Failure", err, err)
	}
	return failure
}

// TestAnthropicTruncatedStreamIsTransport pins the fix for a turn that died on a
// dropped connection instead of retrying it: the read failure must carry the code
// DSH's retry whitelist names, not a private one.
func TestAnthropicTruncatedStreamIsTransport(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hijacker, ok := w.(http.Hijacker)
		if !ok {
			t.Error("server does not support hijacking")
			return
		}
		conn, buffered, err := hijacker.Hijack()
		if err != nil {
			t.Errorf("hijack: %v", err)
			return
		}
		// A body shorter than the declared length is what a connection dropped
		// mid-response looks like: the reader hits unexpected EOF.
		_, _ = buffered.WriteString("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 4096\r\n\r\n")
		_, _ = buffered.WriteString(`event: message_start
data: {"type":"message_start","message":{"model":"m"}}

`)
		_ = buffered.Flush()
		_ = conn.Close()
	}))
	defer server.Close()

	client := New(Config{BaseURL: server.URL, APIKey: "k", Protocol: ProtocolAnthropicMessages})
	failure := failureOfStream(t, client)
	if failure.Code != "TRANSPORT" {
		t.Fatalf("code = %q, want TRANSPORT (message %q)", failure.Code, failure.Message)
	}
}

// TestAnthropicStreamWithoutMessageStopIsStreamClosed covers the other direction:
// the body ends cleanly but the provider never said the message was done. Calling
// that a complete answer is how a truncated reply is reported as a finished one.
func TestAnthropicStreamWithoutMessageStopIsStreamClosed(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(`event: message_start
data: {"type":"message_start","message":{"model":"m"}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"half an answer"}}

`))
	}))
	defer server.Close()

	client := New(Config{BaseURL: server.URL, APIKey: "k", Protocol: ProtocolAnthropicMessages})
	failure := failureOfStream(t, client)
	if failure.Code != "STREAM_CLOSED" {
		t.Fatalf("code = %q, want STREAM_CLOSED (message %q)", failure.Code, failure.Message)
	}
}

// TestAnthropicStreamWithMessageStopCompletes guards the guard: a normal stream
// must still complete.
func TestAnthropicStreamWithMessageStopCompletes(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(`event: message_start
data: {"type":"message_start","message":{"model":"m"}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}

event: message_stop
data: {"type":"message_stop"}

`))
	}))
	defer server.Close()

	client := New(Config{BaseURL: server.URL, APIKey: "k", Protocol: ProtocolAnthropicMessages})
	completion, err := client.Complete(context.Background(), Request{
		Model:    "m",
		Messages: []Message{{Role: "user", Content: "hi"}},
	})
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if completion.Text != "ok" || completion.FinishReason != "stop" {
		t.Fatalf("completion = %+v", completion)
	}
}

// TestResponsesStreamWithoutTerminalIsStreamClosed keeps the same condition named
// the same way on the responses protocol.
func TestResponsesStreamWithoutTerminalIsStreamClosed(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(`event: response.created
data: {"type":"response.created","response":{"id":"r1","model":"m"}}

`))
	}))
	defer server.Close()

	client := New(Config{BaseURL: server.URL, APIKey: "k", Protocol: ProtocolOpenAIResponses})
	failure := failureOfStream(t, client)
	if failure.Code != "STREAM_CLOSED" {
		t.Fatalf("code = %q, want STREAM_CLOSED (message %q)", failure.Code, failure.Message)
	}
}
