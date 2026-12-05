package agent

import (
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
)

// signedAssistant is one assistant message with a signed thinking block.
func signedAssistant(text string) llm.Message {
	return llm.Message{
		Role: "assistant",
		Blocks: []llm.ContentBlock{
			{Type: "reasoning", Text: text, Signature: "sig"},
			{Type: "text", Text: "answer"},
		},
	}
}

func hasSignedReasoning(message llm.Message) bool {
	for _, block := range message.Blocks {
		if block.Type == "reasoning" && block.Signature != "" {
			return true
		}
	}
	return false
}

// TestPrefixDigestIsStable: the same message list always hashes to the same
// digest, which is what lets a response's recorded digest be compared later.
func TestPrefixDigestIsStable(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	messages := []llm.Message{
		{Role: "system", Content: "prompt"},
		{Role: "user", Content: "hi"},
		signedAssistant("thinking"),
	}
	_, first := runner.bindThinkingToPrefix(opened, messages)
	_, second := runner.bindThinkingToPrefix(opened, messages)
	if first == "" || first != second {
		t.Fatalf("digest = %q then %q", first, second)
	}
}

// TestAppendingKeepsEarlierDigests: a growing transcript must not invalidate the
// thinking it legitimately produced, so the digest of a given message may not
// depend on the messages after it.
func TestAppendingKeepsEarlierDigests(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	head := []llm.Message{
		{Role: "system", Content: "prompt"},
		{Role: "user", Content: "hi"},
	}
	// The digest a response recorded at this point.
	_, recorded := runner.bindThinkingToPrefix(opened, head)

	assistant := signedAssistant("thinking")
	assistant.PrefixDigest = recorded
	grown := append(append([]llm.Message(nil), head...), assistant, llm.Message{Role: "user", Content: "next"})
	bound, _ := runner.bindThinkingToPrefix(opened, grown)
	if !hasSignedReasoning(bound[2]) {
		t.Fatal("appending a message stripped thinking that still matched its digest")
	}
}

// TestStaleThinkingIsStripped: a signed block whose recorded digest does not
// match the reconstructed prefix (or that has none) is removed, which is what
// stops replaying stale reasoning after a compaction or prune.
func TestStaleThinkingIsStripped(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	for _, digest := range []string{"", "not-the-digest"} {
		messages := []llm.Message{
			{Role: "system", Content: "prompt"},
			{Role: "user", Content: "hi"},
			{Role: "assistant", PrefixDigest: digest, Blocks: []llm.ContentBlock{
				{Type: "reasoning", Text: "stale", Signature: "sig"},
				{Type: "text", Text: "answer"},
			}},
			{Role: "user", Content: "next"},
		}
		bound, _ := runner.bindThinkingToPrefix(opened, messages)
		if hasSignedReasoning(bound[2]) {
			t.Fatalf("digest %q kept a stale thinking block", digest)
		}
		if len(bound[2].Blocks) != 1 || bound[2].Blocks[0].Type != "text" {
			t.Fatalf("blocks = %+v, want only the text", bound[2].Blocks)
		}
	}
}

// TestOpenToolRoundKeepsItsThinking is the manual-thinking exemption: the
// assistant message whose tool round the request continues must start with its
// thinking block, or the provider rejects the request.
func TestOpenToolRoundKeepsItsThinking(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	messages := []llm.Message{
		{Role: "system", Content: "prompt"},
		{Role: "user", Content: "hi"},
		{Role: "assistant", Blocks: []llm.ContentBlock{
			{Type: "reasoning", Text: "live", Signature: "sig"},
			{Type: "tool-call", ID: "c1", Name: "bash", Arguments: "{}"},
		}},
		{Role: "tool", ToolCallID: "c1", Content: "result"},
	}
	bound, _ := runner.bindThinkingToPrefix(opened, messages)
	if !hasSignedReasoning(bound[2]) {
		t.Fatal("the open tool round lost its thinking block")
	}
}
