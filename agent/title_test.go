package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// titleModel answers the auxiliary title call with titleAnswer and everything else
// with a plain reply, so one server can serve a whole turn.
type titleModel struct {
	mu          sync.Mutex
	titleAnswer string
	titleCalls  int
	turnCalls   int
	// block holds a turn request open until it is closed, so a test can pause a turn
	// while it is in flight.
	block chan struct{}
}

// setBlock replaces the blocking channel.
func (m *titleModel) setBlock(ch chan struct{}) {
	m.mu.Lock()
	m.block = ch
	m.mu.Unlock()
}

func (m *titleModel) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body := make([]byte, 0)
	if r.Body != nil {
		buf := new(strings.Builder)
		_, _ = fmt.Fprint(buf, "")
		decoder := json.NewDecoder(r.Body)
		var payload any
		_ = decoder.Decode(&payload)
		raw, _ := json.Marshal(payload)
		body = raw
	}
	text := "ok"
	m.mu.Lock()
	block := m.block
	m.mu.Unlock()
	if block != nil && !strings.Contains(string(body), "Create a concise title") {
		// A turn request waits here until the test releases it.
		<-block
	}
	m.mu.Lock()
	if strings.Contains(string(body), "Create a concise title") {
		m.titleCalls++
		text = m.titleAnswer
	} else {
		m.turnCalls++
	}
	m.mu.Unlock()
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = w.Write([]byte("data: " + `{"choices":[{"delta":{"content":` + titleJSON(text) + `}}]}` + "\n\n"))
	_, _ = w.Write([]byte("data: " + `{"choices":[{"delta":{},"finish_reason":"stop"}]}` + "\n\n"))
	_, _ = w.Write([]byte("data: [DONE]\n\n"))
}

func (m *titleModel) counts() (title, turn int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.titleCalls, m.turnCalls
}

func titleJSON(s string) string {
	raw, _ := json.Marshal(s)
	return string(raw)
}

// newTitleFixture builds a runner whose model answers title calls separately.
func newTitleFixture(t *testing.T, titleAnswer string) (*Runner, *session.Session, *titleModel) {
	t.Helper()
	model := &titleModel{titleAnswer: titleAnswer}
	server := httptest.NewServer(model)
	t.Cleanup(server.Close)
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	t.Cleanup(func() { _ = opened.Close() })
	runner := New(Config{
		Client:   llm.New(llm.Config{BaseURL: server.URL, Model: "fake-model", APIKey: "k"}),
		Provider: "fake-provider",
		Model:    "fake-model",
	})
	t.Cleanup(runner.Close)
	return runner, opened, model
}

func runTurn(t *testing.T, runner *Runner, opened *session.Session, text string) {
	t.Helper()
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: text}}, RPCID: "rpc-" + text,
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)
}

// waitForProviderTitle waits for the background title call to land.
func waitForProviderTitle(t *testing.T, opened *session.Session) (string, bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if title, ok := providerTitle(opened.Events()); ok {
			return title, true
		}
		time.Sleep(10 * time.Millisecond)
	}
	return "", false
}

func providerTitle(events []session.Event) (string, bool) {
	for _, event := range events {
		if event.Type != session.EventSessionTitle {
			continue
		}
		var stored struct {
			Title  string `json:"title"`
			Source struct {
				Kind string `json:"kind"`
			} `json:"source"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		if stored.Source.Kind == "provider" {
			return stored.Title, true
		}
	}
	return "", false
}

func titleEventCount(events []session.Event) int {
	n := 0
	for _, event := range events {
		if event.Type == session.EventSessionTitle {
			n++
		}
	}
	return n
}

func titleRequestCount(events []session.Event) int {
	n := 0
	for _, event := range events {
		if event.Type == session.EventSessionTitleLlmRequest {
			n++
		}
	}
	return n
}

// TestTitleProviderReplacesTheFallback is the whole feature in one case: the
// deterministic title is written from the user's words, and the model's name
// replaces it.
func TestTitleProviderReplacesTheFallback(t *testing.T) {
	runner, opened, model := newTitleFixture(t, "Backend notification design")
	runTurn(t, runner, opened, "/brainstorm check the notification trigger")
	title, ok := waitForProviderTitle(t, opened)
	if !ok {
		t.Fatalf("no provider title; events=%v", typesOf(opened.Events()))
	}
	if title != "Backend notification design" {
		t.Fatalf("title = %q", title)
	}
	// The fallback is still there, recorded first: a reader loses nothing if the
	// model answer is ever unavailable.
	if titleEventCount(opened.Events()) < 2 {
		t.Fatalf("the fallback was not kept alongside the provider title")
	}
	if n := titleRequestCount(opened.Events()); n != 1 {
		t.Fatalf("title requests = %d, want 1", n)
	}
	// The audit row must name the strategy, the exact message it sent, and the cap
	// it applied; without those a reader cannot tell what produced the title.
	var record struct {
		TitleProvider   string `json:"titleProvider"`
		MaxTokens       int    `json:"maxTokens"`
		ReasoningEffort string `json:"reasoningEffort"`
		Messages        []struct {
			Role    string `json:"role"`
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"messages"`
	}
	for _, event := range opened.Events() {
		if event.Type == session.EventSessionTitleLlmRequest {
			if err := json.Unmarshal(event.Data, &record); err != nil {
				t.Fatalf("title request record: %v", err)
			}
		}
	}
	if record.TitleProvider != titleProviderID {
		t.Fatalf("titleProvider = %q, want %q", record.TitleProvider, titleProviderID)
	}
	if record.MaxTokens != titleMaxOutputTokens {
		t.Fatalf("maxTokens = %d, want %d", record.MaxTokens, titleMaxOutputTokens)
	}
	if len(record.Messages) != 1 || record.Messages[0].Role != "user" {
		t.Fatalf("messages = %+v, want the one user message", record.Messages)
	}
	if len(record.Messages[0].Content) != 1 || !strings.Contains(record.Messages[0].Content[0].Text, "check the notification trigger") {
		t.Fatalf("the recorded message does not carry the input: %+v", record.Messages[0].Content)
	}
	if record.ReasoningEffort != "" {
		// This fixture's route declares no ladder, so the field must be absent
		// rather than an empty claim of a choice.
		t.Fatalf("reasoningEffort = %q on a route with no ladder", record.ReasoningEffort)
	}
	if titleCalls, _ := model.counts(); titleCalls != 1 {
		t.Fatalf("model title calls = %d, want 1", titleCalls)
	}
}

// TestTitleProviderRunsOnlyForTheFirstMessage: a follow-up must not rename the
// session again.
func TestTitleProviderRunsOnlyForTheFirstMessage(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "First name")
	runTurn(t, runner, opened, "first message")
	if _, ok := waitForProviderTitle(t, opened); !ok {
		t.Fatal("no provider title after the first message")
	}
	runTurn(t, runner, opened, "second message")
	time.Sleep(150 * time.Millisecond)
	if n := titleRequestCount(opened.Events()); n != 1 {
		t.Fatalf("title requests = %d after two turns, want 1", n)
	}
	if title, _ := providerTitle(opened.Events()); title != "First name" {
		t.Fatalf("the first name was replaced: %q", title)
	}
}

// TestTitleProviderRespectsAUserRename: a name the reader typed is final.
func TestTitleProviderRespectsAUserRename(t *testing.T) {
	runner, opened, model := newTitleFixture(t, "Model name")
	// A rename lands before the user's message, the way the UI applies it while the
	// session is still empty.
	if _, err := opened.Append(session.EventSessionTitle, map[string]any{
		"title": "Reader name", "source": map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatal(err)
	}
	runTurn(t, runner, opened, "first message")
	time.Sleep(200 * time.Millisecond)
	if title, ok := providerTitle(opened.Events()); ok {
		t.Fatalf("a user rename was overridden by %q", title)
	}
	if titleCalls, _ := model.counts(); titleCalls != 0 {
		t.Fatalf("the title model was called %d times despite a user rename", titleCalls)
	}
}

// TestTitleProviderSkipsInjectedMessages: the skill catalog and merge checkpoints are
// recorded as user/message, so only source.kind can tell them from the reader.
func TestTitleProviderSkipsInjectedMessages(t *testing.T) {
	runner, opened, model := newTitleFixture(t, "Should not appear")
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"content": []map[string]any{{"type": "text", "text": "<system-reminder>skill catalog</system-reminder>"}},
		"source":  map[string]any{"kind": "skill-catalog", "form": "catalog"},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"content": []map[string]any{{"type": "text", "text": "(74 earlier messages were compacted.)"}},
		"source":  map[string]any{"kind": "compact-checkpoint"},
	}); err != nil {
		t.Fatal(err)
	}
	runTurn(t, runner, opened, "the real question")
	// One human message, so it may generate -- from the reader's text only.
	if _, ok := waitForProviderTitle(t, opened); !ok {
		t.Fatal("a session with one human message must still get a title")
	}
	humans := titleHumanMessages(opened.Events())
	if len(humans) != 1 || humans[0].Text != "the real question" {
		t.Fatalf("human messages = %+v", humans)
	}
	if titleCalls, _ := model.counts(); titleCalls != 1 {
		t.Fatalf("model title calls = %d", titleCalls)
	}
}

// TestTitleProviderSkipsSeededSessions: a seeded log already holds a conversation
// that was named elsewhere.
func TestTitleProviderSkipsSeededSessions(t *testing.T) {
	runner, opened, model := newTitleFixture(t, "Should not appear")
	// The header is set at creation; this fixture's session is not seeded, so assert
	// the guard directly instead of rebuilding a store.
	if titleIsOpen(opened.Events()) != true {
		t.Fatal("a fresh session must be open for a title")
	}
	if _, err := opened.Append(session.EventSessionTitle, map[string]any{
		"title": "Seeded", "source": map[string]any{"kind": "provider"},
	}); err != nil {
		t.Fatal(err)
	}
	runTurn(t, runner, opened, "message")
	time.Sleep(150 * time.Millisecond)
	if titleCalls, _ := model.counts(); titleCalls != 0 {
		t.Fatalf("the title model ran with an existing provider title")
	}
}

func TestTitleIsOpenTreatsFallbackAsOpen(t *testing.T) {
	cases := []struct {
		name  string
		kinds []string
		want  bool
	}{
		{"no title", nil, true},
		{"fallback only", []string{"fallback"}, true},
		{"provider", []string{"provider"}, false},
		{"user rename", []string{"user"}, false},
		// The fallback is written before the provider runs, so this is the real
		// order: fallback first, then the model's answer replaces it.
		{"fallback then user", []string{"fallback", "user"}, false},
		{"fallback then provider", []string{"fallback", "provider"}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var events []session.Event
			for _, kind := range tc.kinds {
				raw, _ := json.Marshal(map[string]any{"title": "x", "source": map[string]any{"kind": kind}})
				events = append(events, session.Event{Type: session.EventSessionTitle, Data: raw})
			}
			if got := titleIsOpen(events); got != tc.want {
				t.Fatalf("titleIsOpen(%v) = %v, want %v", tc.kinds, got, tc.want)
			}
		})
	}
}

func TestNormalizeTitle(t *testing.T) {
	cases := []struct{ name, in, want string }{
		{"plain", "Backend notification design", "Backend notification design"},
		{"commentary after", "Fix the parser\nThe user asked about parsing.", "Fix the parser"},
		{"leading blank lines", "\n\n  Real title  \n\n", "Real title"},
		{"bold", "**Fix the parser**", "Fix the parser"},
		{"triple emphasis", "***Fix the parser***", "Fix the parser"},
		{"inner emphasis kept", "Fix the **parser** now", "Fix the **parser** now"},
		{"collapses whitespace", "Fix   the\tparser", "Fix the parser"},
		{"empty", "   \n  ", ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := normalizeTitle(tc.in); got != tc.want {
				t.Fatalf("normalizeTitle(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}

// TestNormalizeTitleTruncatesTo80Bytes keeps the stored title within the same
// budget DSH applies to every source.
func TestNormalizeTitleTruncatesTo80Bytes(t *testing.T) {
	long := strings.Repeat("标题", 60) // 360 bytes
	got := normalizeTitle(long)
	if len(got) > titleMaxBytes {
		t.Fatalf("title is %d bytes, want <= %d", len(got), titleMaxBytes)
	}
	if !utf8Valid(got) {
		t.Fatal("truncation split a multi-byte character")
	}
}

func utf8Valid(s string) bool {
	for _, r := range s {
		if r == '\uFFFD' {
			return false
		}
	}
	return true
}

// TestTitleInputCapsTheFirstMessage: the cap bounds the request, and a message
// over it is truncated rather than refused. Refusing left the session with its
// fallback title and logged a line that read like a failure.
func TestTitleInputCapsTheFirstMessage(t *testing.T) {
	ok := []titleHumanMessage{{Seq: 1, Text: "hello"}}
	if _, err := titleInput(ok); err != nil {
		t.Fatalf("small input rejected: %v", err)
	}
	huge := []titleHumanMessage{{Seq: 1, Text: strings.Repeat("x", 10*titleMaxInputBytes)}}
	input, err := titleInput(huge)
	if err != nil {
		t.Fatalf("an oversized first message was refused: %v", err)
	}
	if len(input) > titleMaxInputBytes+200 {
		t.Fatalf("title input is %d bytes, over the %d-byte cap", len(input), titleMaxInputBytes)
	}
	if !strings.Contains(input, strings.Repeat("x", 64)) {
		t.Fatalf("the truncated input kept no message text: %q", input)
	}
	// Several oversized messages share the budget instead of the last one winning.
	many := []titleHumanMessage{
		{Seq: 1, Text: strings.Repeat("a", 8*titleMaxInputBytes)},
		{Seq: 2, Text: strings.Repeat("b", 8*titleMaxInputBytes)},
	}
	input, err = titleInput(many)
	if err != nil {
		t.Fatalf("oversized messages were refused: %v", err)
	}
	if !strings.Contains(input, "aaaa") || !strings.Contains(input, "bbbb") {
		t.Fatalf("a message was dropped from the truncated input: %q", input[:120])
	}
}

func TestTitleFromCompletionRejects(t *testing.T) {
	cases := []struct {
		name string
		in   llm.Completion
		ok   bool
	}{
		{"stop with text", llm.Completion{FinishReason: "stop", Text: "Title"}, true},
		{"max tokens", llm.Completion{FinishReason: "max_tokens", Text: "par"}, false},
		{"tool calls", llm.Completion{FinishReason: "tool_calls", Text: ""}, false},
		{"tool call block", llm.Completion{FinishReason: "stop", Text: "T", ToolCalls: []llm.ToolCall{{ID: "c"}}}, false},
		{"empty", llm.Completion{FinishReason: "stop", Text: "   "}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := titleFromCompletion(tc.in)
			if tc.ok && err != nil {
				t.Fatalf("rejected a valid answer: %v", err)
			}
			if !tc.ok && err == nil {
				t.Fatal("accepted an unusable answer")
			}
		})
	}
}

// TestTitleProviderDoesNotChangeTheTurn: the auxiliary call is not part of the
// transcript, so the session's turns and assistant messages are untouched.
func TestTitleProviderDoesNotChangeTheTurn(t *testing.T) {
	runner, opened, _ := newTitleFixture(t, "Name")
	runTurn(t, runner, opened, "hello")
	if _, ok := waitForProviderTitle(t, opened); !ok {
		t.Fatal("no provider title")
	}
	turns, assistant := 0, 0
	for _, event := range opened.Events() {
		switch event.Type {
		case session.EventTurnEnd:
			turns++
		case session.EventAssistantMessage:
			assistant++
		}
	}
	if turns != 1 || assistant != 1 {
		t.Fatalf("turns=%d assistant=%d, want 1 and 1", turns, assistant)
	}
}
