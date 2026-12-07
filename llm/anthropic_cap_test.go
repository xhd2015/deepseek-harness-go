package llm

import (
	"encoding/json"
	"testing"
)

func decodeEncoded(t *testing.T, encoded []byte) map[string]any {
	t.Helper()
	var body map[string]any
	if err := json.Unmarshal(encoded, &body); err != nil {
		t.Fatalf("decode body: %v", err)
	}
	return body
}

func anthropicBudget(t *testing.T, body map[string]any) int {
	t.Helper()
	raw, ok := body["thinking"]
	if !ok {
		t.Fatalf("body has no thinking config: %v", body)
	}
	thinking, ok := raw.(map[string]any)
	if !ok {
		t.Fatalf("thinking = %T", raw)
	}
	budget, ok := thinking["budget_tokens"].(float64)
	if !ok {
		t.Fatalf("thinking has no budget_tokens: %v", thinking)
	}
	return int(budget)
}

// TestAnthropicRequestUsesModelMaxTokens pins the fix for a turn cut at a cap
// nobody chose: the model's declared output capability is what the provider is
// asked for, not an invented default.
func TestAnthropicRequestUsesModelMaxTokens(t *testing.T) {
	body := decodeEncoded(t, encodeAnthropicRequest(Request{
		Model:           "deepseek/deepseek-v4.1-flash",
		Messages:        []Message{{Role: "user", Content: "hi"}},
		ReasoningEffort: "high",
		ModelMaxTokens:  384000,
	}))
	if got := body["max_tokens"]; got != float64(384000) {
		t.Fatalf("max_tokens = %v, want 384000", got)
	}
	if got := anthropicBudget(t, body); got != 16384 {
		t.Fatalf("budget_tokens = %d, want 16384 (pi-ai high)", got)
	}
}

// TestAnthropicCallCapWinsOverModelCap keeps the auxiliary calls honest: a title
// or summary names a small cap and a model with a huge capability must not
// enlarge it.
func TestAnthropicCallCapWinsOverModelCap(t *testing.T) {
	body := decodeEncoded(t, encodeAnthropicRequest(Request{
		Model:          "m",
		Messages:       []Message{{Role: "user", Content: "hi"}},
		MaxTokens:      64,
		ModelMaxTokens: 384000,
	}))
	if got := body["max_tokens"]; got != float64(64) {
		t.Fatalf("max_tokens = %v, want 64", got)
	}
}

// TestAnthropicThinkingFitsInsideTheCap pins the old failure mode exactly: a cap
// smaller than the budget used to be raised to budget+1024, so a 4096-token
// answer budget silently became 5120 and the provider truncated mid-thought.
func TestAnthropicThinkingFitsInsideTheCap(t *testing.T) {
	body := decodeEncoded(t, encodeAnthropicRequest(Request{
		Model:           "m",
		Messages:        []Message{{Role: "user", Content: "hi"}},
		MaxTokens:       5120,
		ReasoningEffort: "high",
	}))
	if got := body["max_tokens"]; got != float64(5120) {
		t.Fatalf("max_tokens = %v, want the caller's 5120 kept", got)
	}
	if got := anthropicBudget(t, body); got != 4096 {
		t.Fatalf("budget_tokens = %d, want 4096 (cap minus 1024 answer room)", got)
	}
}

// TestAnthropicThinkingBudgetFloor keeps the request acceptable when the cap
// leaves no room: Anthropic rejects a budget below 1024, which is also what
// pi-ai sends for a falsy computed budget.
func TestAnthropicThinkingBudgetFloor(t *testing.T) {
	body := decodeEncoded(t, encodeAnthropicRequest(Request{
		Model:           "m",
		Messages:        []Message{{Role: "user", Content: "hi"}},
		MaxTokens:       1500,
		ReasoningEffort: "high",
	}))
	if got := body["max_tokens"]; got != float64(1500) {
		t.Fatalf("max_tokens = %v, want 1500", got)
	}
	if got := anthropicBudget(t, body); got != 1024 {
		t.Fatalf("budget_tokens = %d, want the 1024 floor", got)
	}
}

// TestAnthropicRequestWithoutAnyCapKeepsDefault covers a catalog that declares
// no capability: the same rule runs, so there is one code path rather than a
// special case nobody tests.
func TestAnthropicRequestWithoutAnyCapKeepsDefault(t *testing.T) {
	body := decodeEncoded(t, encodeAnthropicRequest(Request{
		Model:           "m",
		Messages:        []Message{{Role: "user", Content: "hi"}},
		ReasoningEffort: "high",
	}))
	if got := body["max_tokens"]; got != float64(4096) {
		t.Fatalf("max_tokens = %v, want 4096", got)
	}
	if got := anthropicBudget(t, body); got != 3072 {
		t.Fatalf("budget_tokens = %d, want 3072 (4096 minus answer room)", got)
	}
}

// TestAnthropicThinkingBudgetLadder mirrors pi-ai's DEFAULT_THINKING_BUDGETS so a
// level thinks as deeply here as it does in DSH.
func TestAnthropicThinkingBudgetLadder(t *testing.T) {
	cases := map[string]int{
		"minimal": 1024,
		"low":     2048,
		"medium":  8192,
		"high":    16384,
		"xhigh":   16384,
		"max":     16384,
		// Unrecognized levels are treated as high, as mapThinkingLevelToEffort does.
		"whatever": 16384,
	}
	for effort, want := range cases {
		if got := anthropicThinkingBudget(effort); got != want {
			t.Fatalf("anthropicThinkingBudget(%q) = %d, want %d", effort, got, want)
		}
	}
}

// TestAnthropicDisabledThinkingSendsNoBudget keeps "off"/"none" from opening a
// thinking block the caller asked not to have.
func TestAnthropicDisabledThinkingSendsNoBudget(t *testing.T) {
	for _, effort := range []string{"", "off", "none"} {
		body := decodeEncoded(t, encodeAnthropicRequest(Request{
			Model:           "m",
			Messages:        []Message{{Role: "user", Content: "hi"}},
			ReasoningEffort: effort,
			ModelMaxTokens:  384000,
		}))
		if _, ok := body["thinking"]; ok {
			t.Fatalf("effort %q sent thinking: %v", effort, body)
		}
	}
}

// TestOpenAIProtocolsIgnoreModelMaxTokens keeps the 1:1 surface: pi-ai states a
// cap on these protocols only when the call names one, so the model capability
// must not leak into the wire body.
func TestOpenAIProtocolsIgnoreModelMaxTokens(t *testing.T) {
	request := Request{
		Model:          "m",
		Messages:       []Message{{Role: "user", Content: "hi"}},
		ModelMaxTokens: 384000,
	}
	chat := decodeEncoded(t, encodeChatRequest(request))
	if _, ok := chat["max_tokens"]; ok {
		t.Fatalf("chat body stated max_tokens: %v", chat)
	}
	responses := decodeEncoded(t, encodeResponsesRequest(request))
	if _, ok := responses["max_output_tokens"]; ok {
		t.Fatalf("responses body stated max_output_tokens: %v", responses)
	}

	capped := request
	capped.MaxTokens = 128
	if got := decodeEncoded(t, encodeChatRequest(capped))["max_tokens"]; got != float64(128) {
		t.Fatalf("chat max_tokens = %v, want 128", got)
	}
	if got := decodeEncoded(t, encodeResponsesRequest(capped))["max_output_tokens"]; got != float64(128) {
		t.Fatalf("responses max_output_tokens = %v, want 128", got)
	}
}

// TestAnthropicOmitsThinkingWhenTheCapCannotHoldIt pins the request the old
// clamp produced: a route that declared neither a window nor a cap was clamped to
// one output token, and the encoder then sent `max_tokens: 1` beside a
// 1024-token thinking budget. Anthropic requires the budget to be strictly below
// the cap, so that body is refused before the model ever runs.
//
// The fix has two halves and this test covers both: the clamp no longer invents a
// one-token cap, and the encoder refuses to ask for thinking it cannot fit.
func TestAnthropicOmitsThinkingWhenTheCapCannotHoldIt(t *testing.T) {
	for _, cap := range []int{1, 512, anthropicMinAnswerTokens} {
		body := decodeEncoded(t, encodeAnthropicRequest(Request{
			Model:           "m",
			Messages:        []Message{{Role: "user", Content: "hi"}},
			ModelMaxTokens:  cap,
			ReasoningEffort: "high",
		}))
		if _, ok := body["thinking"]; ok {
			t.Fatalf("cap %d: body carries a thinking block it cannot fit: %v", cap, body)
		}
		if got := body["max_tokens"]; got != float64(cap) {
			t.Fatalf("cap %d: max_tokens = %v", cap, got)
		}
	}
}

// TestAnthropicKeepsThinkingAboveTheFloor is the other side of that boundary: one
// token of room above the floor is still a budget Anthropic accepts, so thinking
// must not be dropped there.
func TestAnthropicKeepsThinkingAboveTheFloor(t *testing.T) {
	body := decodeEncoded(t, encodeAnthropicRequest(Request{
		Model:           "m",
		Messages:        []Message{{Role: "user", Content: "hi"}},
		MaxTokens:       anthropicMinAnswerTokens + 1,
		ReasoningEffort: "high",
	}))
	if got := anthropicBudget(t, body); got != anthropicMinAnswerTokens {
		t.Fatalf("budget_tokens = %d, want the %d floor", got, anthropicMinAnswerTokens)
	}
}
