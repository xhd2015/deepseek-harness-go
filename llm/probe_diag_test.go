package llm_test

import (
	"context"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
)

// The diagnostic must fire on a refused request and must not print the secret.
func TestRefusedRequestIsLogged(t *testing.T) {
	var logged []string
	client := llm.New(llm.Config{
		BaseURL:  "http://127.0.0.1:8890",
		APIKey:   "definitely-not-a-valid-token",
		Model:    "m",
		Protocol: llm.ProtocolOpenAIChat,
		Logf:     func(format string, args ...any) { logged = append(logged, format) },
	})
	_, err := client.Stream(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{{Role: "user", Content: "hi"}}}, func(llm.Chunk) error { return nil })
	t.Logf("err=%v", err)
	if len(logged) == 0 {
		t.Fatalf("a refused request produced no diagnostic")
	}
	for _, line := range logged {
		if strings.Contains(line, "definitely-not-a-valid-token") {
			t.Fatalf("the diagnostic contains the credential: %s", line)
		}
	}
}
