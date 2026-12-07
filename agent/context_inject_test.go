package agent

import (
	"context"
	"encoding/json"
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

// produceOnly runs one producer and returns its single message, for the tests
// that exercise a producer which sends at most one.
func produceOnly(t *testing.T, producer contextInjector, in injectInput) (injected, bool, error) {
	t.Helper()
	messages, err := producer.produce(in)
	if err != nil {
		return injected{}, false, err
	}
	if len(messages) == 0 {
		return injected{}, false, nil
	}
	return messages[0], true, nil
}

// TestRequestHeaderIsWrittenOnceAndToolsDoNotChurn: two turns on the same route
// and tool set write one header and no developer message. Comparing an in-memory
// tool slice against the decoded one made every step look changed and reported
// the whole tool list as removed.
func TestRequestHeaderIsWrittenOnceAndToolsDoNotChurn(t *testing.T) {
	fake := &fakeModel{answer: "ok"}
	runner, opened := newTestAgent(t, fake)
	runTurn(t, runner, opened, "one")
	runTurn(t, runner, opened, "two")

	headers, developerMessages := 0, 0
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventRequestHeader:
			headers++
		case "developer/message":
			developerMessages++
		}
	}
	if headers != 1 {
		t.Fatalf("request headers = %d, want 1", headers)
	}
	if developerMessages != 0 {
		t.Fatalf("developer messages = %d, want 0", developerMessages)
	}
}

// TestToolRegistryRecordsARealToolChange: switching to a preset with a smaller
// tool set records the removals once, and the header records the change.
func TestToolRegistryRecordsARealToolChange(t *testing.T) {
	fake := &fakeModel{answer: "ok"}
	runner, opened := newTestAgent(t, fake)
	runTurn(t, runner, opened, "one")
	if _, err := opened.Append(session.EventAgentPreset, map[string]any{"agentPreset": "minimal"}); err != nil {
		t.Fatalf("preset: %v", err)
	}
	runTurn(t, runner, opened, "two")

	var removals []string
	for _, event := range opened.Events() {
		if event.Type != "developer/message" {
			continue
		}
		if developerSourceKindOf(t, event) != toolRegistrySourceKind {
			t.Fatalf("developer message source = %q", developerSourceKindOf(t, event))
		}
		for _, block := range contentBlocksOf(t, event) {
			if block["type"] == "tool-removal" {
				name, _ := block["toolName"].(string)
				removals = append(removals, name)
			}
		}
	}
	if len(removals) == 0 {
		t.Fatal("switching to a smaller preset recorded no removals")
	}
	for _, expected := range []string{"bash", "web_search"} {
		found := false
		for _, name := range removals {
			if name == expected {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("removals = %v, missing %q", removals, expected)
		}
	}
}

// contentBlocksOf reads a developer message's blocks.
func contentBlocksOf(t *testing.T, event session.Event) []map[string]any {
	t.Helper()
	var stored struct {
		Message struct {
			Content []map[string]any `json:"content"`
		} `json:"message"`
	}
	if err := json.Unmarshal(event.Data, &stored); err != nil {
		t.Fatalf("decode developer message: %v", err)
	}
	return stored.Message.Content
}

// developerSourceKindOf reads a developer message's nested source kind.
func developerSourceKindOf(t *testing.T, event session.Event) string {
	t.Helper()
	var stored struct {
		Message struct {
			Source struct {
				Kind string `json:"kind"`
			} `json:"source"`
		} `json:"message"`
	}
	if err := json.Unmarshal(event.Data, &stored); err != nil {
		t.Fatalf("decode developer message: %v", err)
	}
	return stored.Message.Source.Kind
}
