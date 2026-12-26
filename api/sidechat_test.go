package api

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

func newSideChatSource(t *testing.T, f *fixture) *session.Session {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(f.root, "project"), 0o755); err != nil {
		t.Fatalf("create project dir: %v", err)
	}
	return f.createSession(t)
}

func appendStartedTurn(t *testing.T, opened *session.Session, turn int) {
	t.Helper()
	if _, err := opened.Append(session.EventTurnStart, map[string]any{"turn": turn}); err != nil {
		t.Fatalf("append turn/start: %v", err)
	}
}

func sideChatChildID(t *testing.T, raw json.RawMessage) string {
	t.Helper()
	var value struct {
		SessionID string `json:"sessionId"`
	}
	if err := json.Unmarshal(raw, &value); err != nil {
		t.Fatalf("decode sidechat/fork value %s: %v", raw, err)
	}
	if value.SessionID == "" {
		t.Fatalf("sidechat/fork returned no sessionId: %s", raw)
	}
	return value.SessionID
}

func invokeSideChatFork(t *testing.T, f *fixture, sessionID, titlePrefix string) json.RawMessage {
	t.Helper()
	request := map[string]any{"sessionId": sessionID}
	if titlePrefix != "" {
		request["titlePrefix"] = titlePrefix
	}
	return f.invoke(t, "sidechat/fork", map[string]any{"request": request}).mustSucceed(t)
}

func lastSessionTitle(t *testing.T, opened *session.Session) string {
	t.Helper()
	events := opened.Events(session.EventSessionTitle)
	if len(events) == 0 {
		t.Fatal("no session/title event")
	}
	var payload struct {
		Title string `json:"title"`
	}
	if err := json.Unmarshal(events[len(events)-1].Data, &payload); err != nil {
		t.Fatalf("decode session/title: %v", err)
	}
	return payload.Title
}

func lastTodoItems(t *testing.T, events []session.Event) []json.RawMessage {
	t.Helper()
	var last []json.RawMessage
	for _, event := range events {
		if event.Type != session.EventTodoWrite {
			continue
		}
		var payload struct {
			Todos []json.RawMessage `json:"todos"`
		}
		if err := json.Unmarshal(event.Data, &payload); err != nil {
			t.Fatalf("decode todo/write at seq %d: %v", event.Seq, err)
		}
		last = payload.Todos
	}
	return last
}

func hasEndSeed(events []session.Event) bool {
	for _, event := range events {
		if event.Type == session.EventSessionEndSeed {
			return true
		}
	}
	return false
}

func sideChatInboxMessage(id string) session.InboxMessage {
	return session.InboxMessage{
		ID:      id,
		Role:    "user",
		Content: []any{map[string]any{"type": "text", "text": id}},
		Source:  map[string]any{"kind": "user"},
	}
}

func TestSideChatForkCreatesIndependentChild(t *testing.T) {
	f := newFixture(t)
	source := newSideChatSource(t, f)
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": source.ID(),
			"content":   []map[string]any{{"type": "text", "text": "main question"}},
		},
	}).mustSucceed(t)
	waitForTurnEnds(t, source, 1, 10*time.Second)

	sourceEvents := source.Events()
	sourceLast := source.LastSeq()
	childID := sideChatChildID(t, invokeSideChatFork(t, f, source.ID(), "Forge · Sink Skills"))
	child, err := f.store.Open(childID)
	if err != nil {
		t.Fatalf("open child: %v", err)
	}
	header := child.Header()
	if header.Origin != "side" {
		t.Fatalf("origin = %q, want side", header.Origin)
	}
	if header.ParentSession != source.ID() {
		t.Fatalf("parentSession = %q, want %q", header.ParentSession, source.ID())
	}
	if !header.IsSeeded || header.DelegationDepth != 0 {
		t.Fatalf("side header = %+v", header)
	}
	if header.Cwd != source.Cwd() || header.AgentPreset != source.Header().AgentPreset {
		t.Fatalf("side header did not inherit source workspace/preset: %+v source %+v", header, source.Header())
	}
	childEvents := child.Events()
	if len(childEvents) < len(sourceEvents) {
		t.Fatalf("child events = %d, want at least source %d", len(childEvents), len(sourceEvents))
	}
	for i := range sourceEvents {
		if childEvents[i].Type != sourceEvents[i].Type || childEvents[i].Seq != sourceEvents[i].Seq ||
			string(childEvents[i].Data) != string(sourceEvents[i].Data) {
			t.Fatalf("prefix event %d differs: got %+v, want %+v", i, childEvents[i], sourceEvents[i])
		}
	}
	if !hasEndSeed(childEvents) {
		t.Fatal("child has no session/end-seed marker")
	}
	if got := lastSessionTitle(t, child); got != "Forge · Sink Skills" {
		t.Fatalf("initial title = %q", got)
	}
	if source.LastSeq() != sourceLast || len(source.Events()) != len(sourceEvents) {
		t.Fatal("sidechat/fork modified the source session")
	}

	beforeTurns := countTurnEnds(child)
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": childID,
			"content":   []map[string]any{{"type": "text", "text": "side follow-up"}},
		},
	}).mustSucceed(t)
	waitForTurnEnds(t, child, beforeTurns+1, 10*time.Second)
}

func TestSideChatForkUsesLatestStartedAndClosesOpenTurn(t *testing.T) {
	f := newFixture(t)
	source := newSideChatSource(t, f)
	appendStartedTurn(t, source, 1)
	sourceLast := source.LastSeq()

	childID := sideChatChildID(t, invokeSideChatFork(t, f, source.ID(), ""))
	child, err := f.store.Open(childID)
	if err != nil {
		t.Fatalf("open child: %v", err)
	}
	events := child.Events()
	endSeedAt := -1
	forkClosed := false
	for i, event := range events {
		if event.Type == session.EventSessionEndSeed {
			endSeedAt = i
		}
		if endSeedAt < 0 || event.Type != session.EventTurnEnd {
			continue
		}
		var payload struct {
			Reason struct {
				Kind string `json:"kind"`
			} `json:"reason"`
		}
		if err := json.Unmarshal(event.Data, &payload); err != nil {
			t.Fatalf("decode turn/end: %v", err)
		}
		if payload.Reason.Kind == "forked" {
			forkClosed = true
		}
	}
	if endSeedAt < 0 || !forkClosed {
		t.Fatalf("child did not close the open turn after end-seed: %+v", events)
	}
	if source.LastSeq() != sourceLast {
		t.Fatalf("source last seq = %d, want %d", source.LastSeq(), sourceLast)
	}
	sourceEvents := source.Events()
	if len(sourceEvents) == 0 || sourceEvents[len(sourceEvents)-1].Type != session.EventTurnStart {
		t.Fatalf("source events changed: %+v", sourceEvents)
	}
}

func TestSideChatForkClearsInheritedInboxAndTodo(t *testing.T) {
	f := newFixture(t)
	source := newSideChatSource(t, f)
	appendStartedTurn(t, source, 1)
	if _, err := source.Append(session.EventAgentInboxSpliced, session.InboxSplice{
		Target: session.InboxNextTurn, Start: 0, Inserted: []session.InboxMessage{sideChatInboxMessage("queued-next")},
	}); err != nil {
		t.Fatalf("append next-turn inbox: %v", err)
	}
	if _, err := source.Append(session.EventAgentInboxSpliced, session.InboxSplice{
		Target: session.InboxNextStep, Start: 0, Inserted: []session.InboxMessage{sideChatInboxMessage("queued-step")},
	}); err != nil {
		t.Fatalf("append next-step inbox: %v", err)
	}
	if _, err := source.Append(session.EventTodoWrite, map[string]any{
		"todos": []map[string]any{{"content": "work", "status": "in_progress"}},
	}); err != nil {
		t.Fatalf("append todo/write: %v", err)
	}
	sourceLast := source.LastSeq()
	sourceEventsCount := len(source.Events())

	childID := sideChatChildID(t, invokeSideChatFork(t, f, source.ID(), ""))
	child, err := f.store.Open(childID)
	if err != nil {
		t.Fatalf("open child: %v", err)
	}
	childState, err := session.FoldInbox(child.Events())
	if err != nil {
		t.Fatalf("fold child inbox: %v", err)
	}
	if childState.Queued() || len(childState.NextTurn) != 0 || len(childState.NextStep) != 0 || len(childState.Pending) != 0 {
		t.Fatalf("child inherited inbox = %+v", childState)
	}
	sourceState, err := session.FoldInbox(source.Events())
	if err != nil {
		t.Fatalf("fold source inbox: %v", err)
	}
	if len(sourceState.NextTurn) != 1 || len(sourceState.NextStep) != 1 {
		t.Fatalf("source inbox changed = %+v", sourceState)
	}
	if got := lastTodoItems(t, child.Events()); len(got) != 0 {
		t.Fatalf("child todos = %+v, want empty", got)
	}
	if got := lastTodoItems(t, source.Events()); len(got) != 1 {
		t.Fatalf("source todos = %+v, want preserved", got)
	}
	if source.LastSeq() != sourceLast || len(source.Events()) != sourceEventsCount {
		t.Fatal("cleanup modified the source")
	}
}

func TestSideChatForkInitialTitleCountsSiblings(t *testing.T) {
	f := newFixture(t)
	source := newSideChatSource(t, f)
	appendStartedTurn(t, source, 1)

	first := sideChatChildID(t, invokeSideChatFork(t, f, source.ID(), "Forge · Sink Skills"))
	firstChild, err := f.store.Open(first)
	if err != nil {
		t.Fatalf("open first child: %v", err)
	}
	if got := lastSessionTitle(t, firstChild); got != "Forge · Sink Skills" {
		t.Fatalf("first title = %q", got)
	}
	second := sideChatChildID(t, invokeSideChatFork(t, f, source.ID(), "Forge · Sink Skills"))
	secondChild, err := f.store.Open(second)
	if err != nil {
		t.Fatalf("open second child: %v", err)
	}
	if got := lastSessionTitle(t, secondChild); got != "Forge · Sink Skills (1)" {
		t.Fatalf("second title = %q", got)
	}

	otherSource := newSideChatSource(t, f)
	appendStartedTurn(t, otherSource, 1)
	defaultChild := sideChatChildID(t, invokeSideChatFork(t, f, otherSource.ID(), ""))
	defaultOpened, err := f.store.Open(defaultChild)
	if err != nil {
		t.Fatalf("open default-title child: %v", err)
	}
	if got := lastSessionTitle(t, defaultOpened); got != defaultSideChatTitle {
		t.Fatalf("default title = %q, want %q", got, defaultSideChatTitle)
	}
}

func TestSideChatForkRefusals(t *testing.T) {
	f := newFixture(t)
	f.invoke(t, "sidechat/fork", map[string]any{"request": map[string]any{"sessionId": " "}}).mustFail(t, CodeBadRequest)
	f.invoke(t, "sidechat/fork", map[string]any{"request": map[string]any{"sessionId": "session-missing"}}).mustFail(t, CodeNotFound)

	noTurn := newSideChatSource(t, f)
	f.invoke(t, "sidechat/fork", map[string]any{"request": map[string]any{"sessionId": noTurn.ID()}}).mustFail(t, CodeForkUnavailable)
	noTurnWithEvent := newSideChatSource(t, f)
	if _, err := noTurnWithEvent.Append(session.EventUserMessage, map[string]any{
		"content": []any{map[string]any{"type": "text", "text": "no turn yet"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatalf("append user message: %v", err)
	}
	f.invoke(t, "sidechat/fork", map[string]any{"request": map[string]any{"sessionId": noTurnWithEvent.ID()}}).mustFail(t, CodeForkUnavailable)

	source := newSideChatSource(t, f)
	appendStartedTurn(t, source, 1)
	sideChildID := sideChatChildID(t, invokeSideChatFork(t, f, source.ID(), ""))
	f.invoke(t, "sidechat/fork", map[string]any{"request": map[string]any{"sessionId": sideChildID}}).mustFail(t, CodeBadRequest)

	subagent, err := f.store.Fork(context.Background(), source.Cwd(), source, source.LastSeq())
	if err != nil {
		t.Fatalf("create subagent child: %v", err)
	}
	f.invoke(t, "sidechat/fork", map[string]any{"request": map[string]any{"sessionId": subagent.ID()}}).mustFail(t, CodeBadRequest)
}
