package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestStreamRequestBodyMatchesProtocolEncoding(t *testing.T) {
	image := Image{MediaType: "image/png", Data: []byte("screenshot")}
	req := Request{Model: "model", MaxTokens: 32768, ReasoningEffort: "high",
		Tools: []ToolDef{{Name: "read", Description: "Read a file", Parameters: map[string]any{"type": "object"}}},
		Messages: []Message{
			{Role: "system", Content: "system"},
			{Role: "user", Content: "request\n\t<😀>", Images: []Image{image}},
			{Role: "assistant", Blocks: []ContentBlock{{Type: "reasoning", Text: "plan", Signature: "signed"},
				{Type: "tool-call", ID: "a", Name: "read", Arguments: `{"file":"a"}`}}},
			{Role: "tool", ToolCallID: "a", Images: []Image{image}},
			{Role: "developer", Content: "additional instructions"},
			{Role: "tool", ToolCallID: "b", Content: "next tool", IsError: true},
			{Role: "assistant", Replay: json.RawMessage(`{"response":{"output":[{"type":"reasoning","encrypted_content":"secret"},{"type":"function_call","call_id":"b","arguments":"{}","name":"read"}]}}`)},
			{Role: "user", Content: strings.Repeat("💡<\n", 9000)},
		},
	}
	messages := func(_ context.Context, yield func(Message) error) error {
		for _, message := range req.Messages {
			if err := yield(message); err != nil {
				return err
			}
		}
		return nil
	}
	for _, protocol := range []string{ProtocolOpenAIChat, ProtocolAnthropicMessages, ProtocolOpenAIResponses} {
		t.Run(protocol, func(t *testing.T) {
			client := New(Config{Protocol: protocol})
			oldBody, err := client.encodeStreamRequest(req)
			if err != nil {
				t.Fatal(err)
			}
			var streamed bytes.Buffer
			system, _ := anthropicMessages(req.Messages)
			if err := writeRequest(t.Context(), &streamed, protocol, req, system, messages); err != nil {
				t.Fatal(err)
			}
			var before, after any
			if err := json.Unmarshal(oldBody, &before); err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(streamed.Bytes(), &after); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(before, after) {
				t.Fatalf("streamed body differs from the previous protocol encoding")
			}
		})
	}
}

func TestStreamRequestBodyExceedsBuffer(t *testing.T) {
	const count = 20
	message := Message{Role: "user", Content: strings.Repeat("a", (1<<20)+1)}
	received := make(chan struct {
		messages int
		bytes    int64
	}, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct{ Messages []struct{ Content string } }
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			http.Error(w, "decode request", http.StatusBadRequest)
			return
		}
		var size int64
		for _, item := range request.Messages {
			size += int64(len(item.Content))
		}
		received <- struct {
			messages int
			bytes    int64
		}{len(request.Messages), size}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"complete"},"finish_reason":"stop"}]}`)
	}))
	defer server.Close()
	client := New(Config{BaseURL: server.URL, Protocol: ProtocolOpenAIChat})
	req := Request{Model: "test"}
	for range 2 {
		answer, err := client.StreamSource(t.Context(), req, "", func(_ context.Context, yield func(Message) error) error {
			for range count {
				if err := yield(message); err != nil {
					return err
				}
			}
			return nil
		}, nil)
		if err != nil || answer.Text != "complete" {
			t.Fatalf("completion text=%q err=%v", answer.Text, err)
		}
		got := <-received
		if got.messages != count || got.bytes != int64(count*len(message.Content)) || got.bytes <= RequestBufferLimit {
			t.Fatalf("unexpected streamed counts %+v", got)
		}
	}
}

type waitingRequestTransport struct{}

func (waitingRequestTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	<-req.Context().Done()
	return nil, req.Context().Err()
}

func TestStreamRequestBodyCancellationUnblocksProducer(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	client := New(Config{BaseURL: "http://127.0.0.1", Protocol: ProtocolOpenAIChat,
		HTTPClient: &http.Client{Transport: waitingRequestTransport{}}})
	_, err := client.StreamSource(ctx, Request{Model: "test"}, "", func(_ context.Context, yield func(Message) error) error {
		return yield(Message{Role: "user", Content: strings.Repeat("x", 1<<20)})
	}, nil)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("cancelled request: %v", err)
	}
}
