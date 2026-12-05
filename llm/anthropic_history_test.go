package llm

import "testing"

func encodedAnthropicMessages(t *testing.T, messages []Message) []any {
	t.Helper()
	_, out := anthropicMessages(messages)
	return out
}

func firstBlock(t *testing.T, message any) map[string]any {
	t.Helper()
	entry, ok := message.(map[string]any)
	if !ok {
		t.Fatalf("message = %T", message)
	}
	blocks, ok := entry["content"].([]any)
	if !ok || len(blocks) == 0 {
		t.Fatalf("message has no content blocks: %v", entry)
	}
	block, ok := blocks[0].(map[string]any)
	if !ok {
		t.Fatalf("block = %T", blocks[0])
	}
	return block
}

// TestAnthropicUnsignedThinkingBecomesText mirrors DSH's adapter (pi-ai
// anthropic-messages convertMessages): a reasoning block without a signature is
// replayed as text, because the provider can only verify a signed block.
func TestAnthropicUnsignedThinkingBecomesText(t *testing.T) {
	messages := encodedAnthropicMessages(t, []Message{{
		Role:    "assistant",
		Content: "",
		Blocks:  []ContentBlock{{Type: "reasoning", Text: "half a thought"}},
	}})
	if len(messages) != 1 {
		t.Fatalf("messages = %d, want 1", len(messages))
	}
	block := firstBlock(t, messages[0])
	if block["type"] != "text" || block["text"] != "half a thought" {
		t.Fatalf("block = %v, want the thinking as text", block)
	}
}

// TestAnthropicKeepsSignedThinking: a signed block stays a thinking block, which
// is what a preserved-thinking model reads back and what keeps the cached prefix
// unchanged.
func TestAnthropicKeepsSignedThinking(t *testing.T) {
	messages := encodedAnthropicMessages(t, []Message{{
		Role:   "assistant",
		Blocks: []ContentBlock{{Type: "reasoning", Text: "a thought", Signature: "sig"}},
	}})
	block := firstBlock(t, messages[0])
	if block["type"] != "thinking" || block["thinking"] != "a thought" || block["signature"] != "sig" {
		t.Fatalf("block = %v, want a signed thinking block", block)
	}
}

// TestAnthropicDropsEmptyUnsignedReasoning: an empty, unsigned block carries
// nothing the provider can verify, so the adapter omits it.
func TestAnthropicDropsEmptyUnsignedReasoning(t *testing.T) {
	messages := encodedAnthropicMessages(t, []Message{{
		Role:   "assistant",
		Blocks: []ContentBlock{{Type: "reasoning", Text: "  "}},
	}})
	if len(messages) != 0 {
		t.Fatalf("messages = %d, want none", len(messages))
	}
}

func TestAnthropicUnsignedThinkingKeepsFollowingTextOrder(t *testing.T) {
	messages := encodedAnthropicMessages(t, []Message{{
		Role: "assistant",
		Blocks: []ContentBlock{
			{Type: "reasoning", Text: "why"},
			{Type: "text", Text: "answer"},
		},
	}})
	entry := messages[0].(map[string]any)
	blocks := entry["content"].([]any)
	if len(blocks) != 2 {
		t.Fatalf("blocks = %d, want 2", len(blocks))
	}
	if first := blocks[0].(map[string]any); first["type"] != "text" || first["text"] != "why" {
		t.Fatalf("first block = %v, want the thinking as text", first)
	}
	if second := blocks[1].(map[string]any); second["type"] != "text" || second["text"] != "answer" {
		t.Fatalf("second block = %v", second)
	}
}

// TestAnthropicSkipsAContentLessAssistant is the other half: a step that streamed
// nothing sendable is omitted entirely. Emitting an empty text block is what made
// the provider reject every later turn at a fixed message index.
func TestAnthropicSkipsAContentLessAssistant(t *testing.T) {
	messages := encodedAnthropicMessages(t, []Message{
		{Role: "user", Content: "resume"},
		{Role: "assistant"},
		{Role: "user", Content: "resume"},
	})
	if len(messages) != 2 {
		t.Fatalf("messages = %d, want the empty assistant dropped", len(messages))
	}
	for i, message := range messages {
		block := firstBlock(t, message)
		if block["type"] == "text" && block["text"] == "" {
			t.Fatalf("message %d carries an empty text block: %v", i, block)
		}
	}
}

// TestAnthropicEmptyTextBlockNeverLeaves replays the poisoned history that broke
// a real session (a user turn, an aborted reasoning-only step, another user turn)
// and asserts the wire body has no block the provider can refuse.
func TestAnthropicEmptyTextBlockNeverLeaves(t *testing.T) {
	messages := encodedAnthropicMessages(t, []Message{
		{Role: "user", Content: "resume"},
		{Role: "assistant", Blocks: []ContentBlock{{Type: "reasoning", Text: "cut off"}}},
		{Role: "user", Content: "resume"},
	})
	for i, message := range messages {
		entry := message.(map[string]any)
		blocks, _ := entry["content"].([]any)
		if len(blocks) == 0 {
			t.Fatalf("message %d has empty content: %v", i, entry)
		}
		for _, raw := range blocks {
			block, _ := raw.(map[string]any)
			kind, _ := block["type"].(string)
			if kind == "" {
				t.Fatalf("message %d block has no type: %v", i, block)
			}
			if kind == "text" {
				text, _ := block["text"].(string)
				if text == "" {
					t.Fatalf("message %d carries an empty text block", i)
				}
			}
		}
	}
}

// TestAnthropicKeepsAnAssistantWithOnlyAContentFallback covers a message that has
// no blocks but does carry text: that text must still be sent.
func TestAnthropicKeepsAnAssistantWithOnlyAContentFallback(t *testing.T) {
	messages := encodedAnthropicMessages(t, []Message{{
		Role: "assistant", Content: "plain answer",
	}})
	block := firstBlock(t, messages[0])
	if block["type"] != "text" || block["text"] != "plain answer" {
		t.Fatalf("block = %v", block)
	}
}
