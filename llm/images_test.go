package llm

import (
	"encoding/base64"
	"encoding/json"
	"testing"
)

func testImageMessage() Message {
	return Message{
		Role: "tool", ToolCallID: "call-1", Content: "Read image pixel.png",
		Images: []Image{{MediaType: "image/png", Data: []byte{1, 2, 3}, Name: "pixel.png"}},
	}
}

// TestOpenAIEncodesToolImages is the shape of a tool result that carries an
// image on the chat wire.
//
// The tool entry's content is a string and the image rides a user message after
// the round. Encoding the image INTO the tool entry is what made a real session
// fail against its provider: an array there is refused with
// "messages.N.tool.content.str ... Input should be a valid string", which names
// the field but reads like a malformed request anywhere else.
func TestOpenAIEncodesToolImages(t *testing.T) {
	messages := openAIMessages([]Message{testImageMessage()})

	// Every `role: tool` entry is a plain string -- the invariant the provider
	// enforces, asserted first because violating it fails the whole request.
	for index, message := range messages {
		entry := message.(map[string]any)
		if entry["role"] != "tool" {
			continue
		}
		if _, ok := entry["content"].(string); !ok {
			t.Fatalf("tool entry %d content = %#v, want a string", index, entry["content"])
		}
	}

	if len(messages) != 2 {
		t.Fatalf("messages = %d, want the tool result plus one image message", len(messages))
	}
	toolEntry := messages[0].(map[string]any)
	if toolEntry["content"] != "Read image pixel.png" || toolEntry["tool_call_id"] != "call-1" {
		t.Fatalf("tool entry = %#v", toolEntry)
	}

	// The image follows the round, as content parts on a user message.
	imageMessage := messages[1].(map[string]any)
	if imageMessage["role"] != "user" {
		t.Fatalf("image message role = %v", imageMessage["role"])
	}
	parts, ok := imageMessage["content"].([]any)
	if !ok || len(parts) != 2 {
		t.Fatalf("image message content = %#v", imageMessage["content"])
	}
	if parts[0].(map[string]any)["type"] != "text" {
		t.Fatalf("first part = %#v", parts[0])
	}
	image := parts[1].(map[string]any)
	if image["type"] != "image_url" {
		t.Fatalf("image block = %#v", image)
	}
	url := image["image_url"].(map[string]any)["url"].(string)
	want := "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte{1, 2, 3})
	if url != want {
		t.Fatalf("image url = %q, want %q", url, want)
	}
}

// TestOpenAIToolContentIsAlwaysAString is the regression this fix exists for: a
// round of tool results -- with images, without text, empty, consecutive -- must
// encode to one string per entry, whatever the results contain.
func TestOpenAIToolContentIsAlwaysAString(t *testing.T) {
	pixel := Image{MediaType: "image/png", Data: []byte{1, 2, 3}, Name: "pixel.png"}
	messages := openAIMessages([]Message{
		{Role: "user", Content: "look at this"},
		{Role: "assistant", Content: "", Blocks: []ContentBlock{
			{Type: "tool-call", ID: "call-1", Name: "read", Arguments: "{}"},
			{Type: "tool-call", ID: "call-2", Name: "read", Arguments: "{}"},
			{Type: "tool-call", ID: "call-3", Name: "read", Arguments: "{}"},
		}},
		// An image and text, as a tool that returned a screenshot.
		{Role: "tool", ToolCallID: "call-1", Content: "Read image pixel.png", Images: []Image{pixel}},
		// An image and nothing else.
		{Role: "tool", ToolCallID: "call-2", Images: []Image{pixel}},
		// No output at all.
		{Role: "tool", ToolCallID: "call-3"},
		{Role: "user", Content: "continue"},
	})

	toolEntries := 0
	for index, raw := range messages {
		entry := raw.(map[string]any)
		if entry["role"] != "tool" {
			continue
		}
		toolEntries++
		content, ok := entry["content"].(string)
		if !ok {
			t.Fatalf("tool entry %d content = %#v, want a string", index, entry["content"])
		}
		if content == "" {
			t.Fatalf("tool entry %d content is empty", index)
		}
	}
	if toolEntries != 3 {
		t.Fatalf("encoded %d tool entries, want 3", toolEntries)
	}

	// The three results are still one round: exactly one image message follows
	// them, carrying both images, and the next user turn is preserved.
	imageMessages := 0
	images := 0
	for _, raw := range messages {
		entry := raw.(map[string]any)
		if entry["role"] != "user" {
			continue
		}
		parts, ok := entry["content"].([]any)
		if !ok {
			continue
		}
		hasImage := false
		for _, part := range parts {
			if part.(map[string]any)["type"] == "image_url" {
				images++
				hasImage = true
			}
		}
		if hasImage {
			imageMessages++
		}
	}
	if imageMessages != 1 || images != 2 {
		t.Fatalf("image messages = %d, images = %d, want 1 and 2", imageMessages, images)
	}
}

func TestAnthropicEncodesToolImages(t *testing.T) {
	_, messages := anthropicMessages([]Message{testImageMessage()})
	encoded, _ := json.Marshal(messages)
	var decoded []map[string]any
	if err := json.Unmarshal(encoded, &decoded); err != nil {
		t.Fatal(err)
	}
	blocks := decoded[0]["content"].([]any)
	result := blocks[0].(map[string]any)
	content := result["content"].([]any)
	image := content[1].(map[string]any)
	source := image["source"].(map[string]any)
	if source["type"] != "base64" || source["media_type"] != "image/png" || source["data"] != base64.StdEncoding.EncodeToString([]byte{1, 2, 3}) {
		t.Fatalf("image source = %#v", source)
	}
}

func TestResponsesEncodesToolImages(t *testing.T) {
	body := encodeResponsesRequest(Request{Model: "m", Messages: []Message{testImageMessage()}})
	var decoded map[string]any
	if err := json.Unmarshal(body, &decoded); err != nil {
		t.Fatal(err)
	}
	input := decoded["input"].([]any)
	output := input[0].(map[string]any)["output"].([]any)
	if len(output) != 2 {
		t.Fatalf("output = %#v", output)
	}
	image := output[1].(map[string]any)
	// `detail` is optional in the OpenAI Responses schema, but strict
	// implementations (e.g. vLLM's ResponseInputImageParam) reject an
	// input_image in a function_call_output without it. Always send the default.
	if image["type"] != "input_image" || image["detail"] != "auto" || image["image_url"] != "data:image/png;base64,"+base64.StdEncoding.EncodeToString([]byte{1, 2, 3}) {
		t.Fatalf("image block = %#v", image)
	}
}

func TestResponsesEncodesUserImagesWithDetail(t *testing.T) {
	body := encodeResponsesRequest(Request{Model: "m", Messages: []Message{{
		Role:    "user",
		Content: "look at this",
		Images:  []Image{{MediaType: "image/png", Data: []byte{1, 2, 3}, Name: "pixel.png"}},
	}}})
	var decoded map[string]any
	if err := json.Unmarshal(body, &decoded); err != nil {
		t.Fatal(err)
	}
	input := decoded["input"].([]any)
	content := input[0].(map[string]any)["content"].([]any)
	if len(content) != 2 {
		t.Fatalf("content = %#v", content)
	}
	image := content[1].(map[string]any)
	if image["type"] != "input_image" || image["detail"] != "auto" || image["image_url"] != "data:image/png;base64,"+base64.StdEncoding.EncodeToString([]byte{1, 2, 3}) {
		t.Fatalf("image block = %#v", image)
	}
}
