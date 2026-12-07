package agent

import (
	"context"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestContextPipelineOrder pins the producer order.
//
// The order is the observable contract: a recorded DSH session shows the
// `user/message` source kinds in exactly this sequence after the prompt, and a
// producer that moves one position changes what the model reads at that point in
// the conversation.
func TestContextPipelineOrder(t *testing.T) {
	runner, _, _ := newTitleFixture(t, "Name")
	var names []string
	for _, producer := range runner.contextInjectors() {
		names = append(names, producer.name())
	}
	want := []string{
		"agent-instructions",
		"model-selection",
		"runtime-context",
		"skill-catalog",
		"skill-invocation",
		"time-context",
	}
	if !equalStrings(names, want) {
		t.Fatalf("pipeline = %v, want %v", names, want)
	}
}

// TestInjectedContextLandsAfterThePrompt: the producer's message is an ordinary
// durable user-role message that follows the prompt, which is what makes it
// replay, compact, and resume like conversation content.
func TestInjectedContextLandsAfterThePrompt(t *testing.T) {
	fake := &fakeModel{answer: "ok"}
	runner, opened := newTestAgent(t, fake)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hi"}}, RPCID: "rpc-1",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	var kinds []string
	for _, event := range opened.Events() {
		if event.Type != session.EventUserMessage {
			continue
		}
		if event.SurfaceOp == nil || event.SurfaceOp.IsReplace() {
			continue
		}
		kinds = append(kinds, sourceKindOf(event))
	}
	if want := []string{"user", "runtime-context", "time-context"}; !equalStrings(kinds, want) {
		t.Fatalf("injected kinds = %v, want %v", kinds, want)
	}
}
