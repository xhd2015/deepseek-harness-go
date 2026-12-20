package llm

import (
	"context"
	"strings"
	"testing"
)

// TestResponsesStreamAcceptsTheDoneSentinel pins a gap the mixed-protocol fix
// surfaced: llm-proxy's /v1/responses route appends `data: [DONE]` after the
// terminal `response.completed` event, which the chat parser has always accepted
// and this one did not. The model answered correctly and the turn still failed
// with `malformed stream chunk: invalid character 'D'`.
func TestResponsesStreamAcceptsTheDoneSentinel(t *testing.T) {
	body := strings.Join([]string{
		"event: response.created",
		`data: {"type":"response.created","response":{"id":"r1","model":"m"}}`,
		"",
		"event: response.output_item.added",
		`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","role":"assistant","content":[]}}`,
		"",
		"event: response.output_text.delta",
		`data: {"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"OK"}`,
		"",
		"event: response.completed",
		`data: {"type":"response.completed","response":{"id":"r1","model":"m","status":"completed","output":[],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}`,
		"",
		"data: [DONE]",
		"",
		"",
	}, "\n")
	var chunks []Chunk
	if _, err := decodeResponsesStream(context.Background(), strings.NewReader(body), func(chunk Chunk) error {
		chunks = append(chunks, chunk)
		return nil
	}); err != nil {
		t.Fatalf("decodeResponsesStream: %v", err)
	}
	var text string
	for _, chunk := range chunks {
		if chunk.Type == "text-delta" {
			text += chunk.Text
		}
	}
	if text != "OK" {
		t.Fatalf("text = %q, want OK", text)
	}
}

// TestChatStreamStillAcceptsTheDoneSentinel keeps the chat path honest through the
// same helper, so the two protocols cannot drift apart again.
func TestChatStreamStillAcceptsTheDoneSentinel(t *testing.T) {
	body := strings.Join([]string{
		`data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}`,
		"",
		"data: [DONE]",
		"",
		"",
	}, "\n")
	var text string
	if _, err := decodeChatStream(context.Background(), strings.NewReader(body), func(chunk Chunk) error {
		if chunk.Type == "text-delta" {
			text += chunk.Text
		}
		return nil
	}, true); err != nil {
		t.Fatalf("decodeChatStream: %v", err)
	}
	if text != "OK" {
		t.Fatalf("text = %q, want OK", text)
	}
}
