package api

import (
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// appendTurn writes one user question and its answer, returning both seqs.
func appendTurn(t *testing.T, opened *session.Session, question, answer string) (int64, int64) {
	t.Helper()
	user, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"role": "user", "id": session.NewID(),
		"content": []any{map[string]any{"type": "text", "text": question}},
		"source":  map[string]any{"kind": "user"},
	})
	if err != nil {
		t.Fatalf("append user: %v", err)
	}
	reply, err := opened.AppendSurface(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"role": "assistant", "id": session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": answer}},
		},
	})
	if err != nil {
		t.Fatalf("append assistant: %v", err)
	}
	return user.Seq, reply.Seq
}

// TestCompactedSeedFoldsMessageEdits proves a reset materializes the surface as it
// is now: a withdrawn message must not come back and a rewritten one must carry
// its new text (DSH's session-controller/src/compacted-seed.ts: foldEdits).
func TestCompactedSeedFoldsMessageEdits(t *testing.T) {
	f := newFixture(t)
	source := f.createSession(t)
	appendTurn(t, source, "first question", "first answer")
	withdrawn, _ := appendTurn(t, source, "withdraw this question", "withdrawn answer")
	rewritten, _ := appendTurn(t, source, "rewrite this question", "rewritten answer")
	if _, err := source.Append(session.EventMessageEdit, map[string]any{"edits": []map[string]any{
		{"seq": withdrawn, "deleted": true},
		{"seq": rewritten, "text": "the rewritten question"},
	}}); err != nil {
		t.Fatalf("edit: %v", err)
	}

	var value struct {
		SessionID string `json:"sessionId"`
	}
	decode(t, f.invoke(t, "session/compactIntoNew", map[string]any{
		"request": map[string]any{"sessionId": source.ID(), "cwd": t.TempDir()},
	}).mustSucceed(t), &value)

	child, err := f.store.Open(value.SessionID)
	if err != nil {
		t.Fatalf("open child: %v", err)
	}
	var text strings.Builder
	for _, event := range child.Events() {
		text.Write(event.Data)
	}
	seeded := text.String()
	if strings.Contains(seeded, "withdraw this question") {
		t.Fatal("the reset resurrected a withdrawn message")
	}
	if strings.Contains(seeded, "rewrite this question") {
		t.Fatal("the reset copied the pre-edit text")
	}
	if !strings.Contains(seeded, "the rewritten question") {
		t.Fatal("the reset dropped the edited text")
	}
}

// TestEditWithoutWakeLeavesHistoryAlone proves session/edit honours wake:false.
// agent-pro sends it for a withdrawal, and before this the edit started a turn
// the caller never asked for.
func TestEditWithoutWakeLeavesHistoryAlone(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	userSeq, replySeq := appendTurn(t, opened, "question", "answer")
	before := len(opened.Events())

	var receipt struct {
		Seq     int64 `json:"seq"`
		Started bool  `json:"started"`
	}
	decode(t, f.invoke(t, "session/edit", map[string]any{"request": map[string]any{
		"requestId": "edit-no-wake",
		"sessionId": opened.ID(),
		"edits":     []map[string]any{{"seq": replySeq, "text": "withdrawn"}},
		"wake":      false,
	}}).mustSucceed(t), &receipt)
	if receipt.Started {
		t.Fatal("wake:false started a turn")
	}
	if receipt.Seq <= replySeq {
		t.Fatalf("edit record seq = %d", receipt.Seq)
	}
	// Exactly the edit record lands: no turn/start, no step, nothing the model
	// would answer.
	added := opened.Events()[before:]
	if len(added) != 1 || added[0].Type != session.EventMessageEdit {
		t.Fatalf("edit with wake:false appended %d events: %v", len(added), typesOf(added))
	}
	_ = userSeq
}

// typesOf names the event types of a slice, for failure messages.
func typesOf(events []session.Event) []string {
	types := make([]string, 0, len(events))
	for _, event := range events {
		types = append(types, event.Type)
	}
	return types
}
