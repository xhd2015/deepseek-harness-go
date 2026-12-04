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

// TestAnthropicDropsReasoningFromTheRequest pins what the reference sends: a
// request assembled from 227 assistant messages carried zero thinking blocks
// (captured from DSH's own gateway for the same session and provider). Reasoning
// is display-only here, and replaying it re-seeded a degenerate `" "` block into
// every following step.
func TestAnthropicDropsReasoningFromTheRequest(t *testing.T) {
	messages := encodedAnthropicMessages(t, []Message{{
		Role:    "assistant",
		Content: "",
		Blocks:  []ContentBlock{{Type: "reasoning", Text: "half a thought"}},
	}})
	if len(messages) != 0 {
		t.Fatalf("messages = %d, want none: the reasoning block must not travel", len(messages))
	}
}

// TestAnthropicDropsSignedReasoning: a signature does not make the block
// replayable here either — the request carries no thinking blocks at all.
func TestAnthropicDropsSignedReasoning(t *testing.T) {
	messages := encodedAnthropicMessages(t, []Message{{
		Role:   "assistant",
		Blocks: []ContentBlock{{Type: "reasoning", Text: "a thought", Signature: "sig"}},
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
	if len(blocks) != 1 {
		t.Fatalf("blocks = %d, want just the answer", len(blocks))
	}
	if first := blocks[0].(map[string]any); first["type"] != "text" || first["text"] != "answer" {
		t.Fatalf("first block = %v, want the answer", first)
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
