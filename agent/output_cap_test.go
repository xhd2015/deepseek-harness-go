package agent

import "testing"

// TestOutputCapFitsThePrompt pins DSH's clampMaxTokensToContext on values that
// matter: a prompt that fills the window leaves only the safety slack, so a 64k
// output request becomes what actually fits instead of a refusal.
func TestOutputCapFitsThePrompt(t *testing.T) {
	cases := []struct {
		name         string
		maxTokens    int64
		promptTokens int64
		window       int64
		want         int64
	}{
		{"room to spare", 64_000, 100_000, 500_000, 64_000},
		{"prompt fills the window", 64_000, 490_000, 500_000, 5_904},
		{"prompt over the window", 64_000, 600_000, 500_000, 1},
		{"no declared window", 3_840_000, 120_000, 0, 3_840_000},
		// A route that declares neither a window nor a cap asks for no cap. Returning
		// one token here is what made the Anthropic wire send `max_tokens: 1` beside a
		// 1024-token thinking budget, which the provider rejects outright.
		{"no window and no cap", 0, 50_000, 0, 0},
		{"nothing requested", 0, 100_000, 500_000, 395_904},
	}
	for _, tc := range cases {
		if got := clampOutputToContext(tc.maxTokens, tc.promptTokens, tc.window); got != tc.want {
			t.Errorf("%s: clamp = %d, want %d", tc.name, got, tc.want)
		}
	}
}
