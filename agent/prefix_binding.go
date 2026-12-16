package agent

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// Request-prefix binding for replayed thinking, DSH's prefix-binding.ts.
//
// Anthropic can bind a signed thinking block to the request prefix it was
// generated under: system prompt, tools, and every earlier message. A retained
// block whose prefix was rewritten (compaction, pruning, an edit) is stale, and
// an endpoint that enforces the check rejects the whole request. DSH records a
// digest of the context each response was produced from and replays a signed
// block only while the reconstructed prefix still has that digest; replay state
// without a digest predates the check and is treated as stale.
//
// The digest covers what this implementation sends: the system prompt, the tool
// schema, and every message before the one being replayed. Appending a message
// never changes an earlier digest, so a growing transcript keeps replaying the
// thinking it legitimately produced.
const prefixDigestSeed = "dsh-go/prefix-binding/v1"

// prefixMessage is one message's contribution to the digest chain. It names
// every field the request carries, so a change to any of them invalidates the
// blocks that were generated under the old value.
type prefixMessage struct {
	Role       string             `json:"role"`
	Content    string             `json:"content,omitempty"`
	Blocks     []llm.ContentBlock `json:"blocks,omitempty"`
	Images     []llm.Image        `json:"images,omitempty"`
	ToolCallID string             `json:"toolCallId,omitempty"`
	IsError    bool               `json:"isError,omitempty"`
}

// chainPrefixDigest extends the chain with one value.
func chainPrefixDigest(previous string, value any) string {
	encoded, err := json.Marshal(value)
	if err != nil {
		encoded = nil
	}
	sum := sha256.New()
	sum.Write([]byte(previous))
	sum.Write([]byte{0})
	sum.Write(encoded)
	return hex.EncodeToString(sum.Sum(nil))
}

// prefixMessageOf projects one message for the chain.
func prefixMessageOf(message llm.Message) prefixMessage {
	return prefixMessage{
		Role:       message.Role,
		Content:    message.Content,
		Blocks:     message.Blocks,
		Images:     message.Images,
		ToolCallID: message.ToolCallID,
		IsError:    message.IsError,
	}
}

// signedReasoning reports whether the message carries a thinking block the
// provider can bind to a prefix.
func signedReasoning(message llm.Message) bool {
	for _, block := range message.Blocks {
		if block.Type == "reasoning" && block.Signature != "" {
			return true
		}
	}
	return false
}

// withoutSignedReasoning drops the signed thinking blocks, keeping everything
// else (an unsigned thinking block still travels as text).
func withoutSignedReasoning(message llm.Message) llm.Message {
	blocks := make([]llm.ContentBlock, 0, len(message.Blocks))
	for _, block := range message.Blocks {
		if block.Type == "reasoning" && block.Signature != "" {
			continue
		}
		blocks = append(blocks, block)
	}
	message.Blocks = blocks
	return message
}

// openToolRoundAssistant is the index of the assistant message whose tool round
// the request continues with tool results, or -1.
//
// Manual (budget-based) thinking requires the final assistant turn of a tool
// round to start with a thinking block, so that message keeps its thinking even
// when the prefix no longer matches — the alternative is a 400.
func openToolRoundAssistant(messages []llm.Message) int {
	results := 0
	for index := len(messages) - 1; index >= 0; index-- {
		message := messages[index]
		if message.Role == "assistant" {
			if results > 0 {
				return index
			}
			return -1
		}
		if message.Role != "tool" {
			return -1
		}
		results++
	}
	return -1
}

func (r *Runner) bindThinkingToPrefix(sess *session.Session, messages []llm.Message) ([]llm.Message, string) {
	var tools json.RawMessage
	if r.tools != nil {
		tools, _ = json.Marshal(r.tools.toolsFor(presetIDOf(sess)))
	}
	return bindThinkingToPrefix(messages, tools)
}

// bindThinkingToPrefix drops stale signed thinking and returns the digest of
// the request produced by the messages and tool schemas.
func bindThinkingToPrefix(messages []llm.Message, tools json.RawMessage) ([]llm.Message, string) {
	seed := map[string]any{}
	if len(messages) > 0 && messages[0].Role == "system" {
		seed["system"] = messages[0].Content
	}
	if len(tools) != 0 {
		seed["tools"] = tools
	}
	digest := chainPrefixDigest(prefixDigestSeed, seed)
	first := 0
	if len(messages) > 0 && messages[0].Role == "system" {
		first = 1
	}
	keep := openToolRoundAssistant(messages)
	out := messages
	changed := false
	for index := first; index < len(messages); index++ {
		current := messages[index]
		if current.Role == "assistant" && index != keep && signedReasoning(current) && current.PrefixDigest != digest {
			current = withoutSignedReasoning(current)
			if !changed {
				out = append([]llm.Message(nil), messages...)
				changed = true
			}
			out[index] = current
		}
		digest = chainPrefixDigest(digest, prefixMessageOf(current))
	}
	return out, digest
}

// requestPrefixDigest is the digest of the request this session would send now.
func (r *Runner) requestPrefixDigest(sess *session.Session) string {
	_, digest := r.bindThinkingToPrefix(sess, r.history(sess))
	return digest
}

// withPrefixDigest records the digest on a response's replay state.
func withPrefixDigest(replay json.RawMessage, digest string) json.RawMessage {
	if digest == "" || len(replay) == 0 {
		return replay
	}
	var envelope map[string]any
	if json.Unmarshal(replay, &envelope) != nil {
		return replay
	}
	response, _ := envelope["response"].(map[string]any)
	if response == nil {
		response = map[string]any{}
		envelope["response"] = response
	}
	response["prefixDigest"] = digest
	encoded, err := json.Marshal(envelope)
	if err != nil {
		return replay
	}
	return encoded
}
