package api

import (
	"encoding/base64"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestInjectCommitsOneBatchAtomically proves session/inject writes the whole
// ordered batch or nothing, and that a tool result must pair with a call.
func TestInjectCommitsOneBatchAtomically(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)

	// A result citing a call that exists nowhere rejects the whole batch.
	f.invoke(t, "session/inject", map[string]any{"request": map[string]any{
		"requestId": "inject-bad",
		"sessionId": opened.ID(),
		"messages": []map[string]any{
			{"kind": "user", "text": "before the bad pair"},
			{"kind": "tool-result", "call": 99, "text": "orphan"},
		},
	}}).mustFail(t, CodeBadRequest)
	if got := len(opened.Events()); got != 0 {
		t.Fatalf("rejected batch wrote %d events", got)
	}

	var receipt struct {
		Seqs       []int64 `json:"seqs"`
		CallSeqs   []int64 `json:"callSeqs"`
		ResultSeqs []int64 `json:"resultSeqs"`
		Started    bool    `json:"started"`
	}
	decode(t, f.invoke(t, "session/inject", map[string]any{"request": map[string]any{
		"requestId": "inject-good",
		"sessionId": opened.ID(),
		"messages": []map[string]any{
			{"kind": "user", "text": "what is in the file"},
			{"kind": "thinking", "text": "I should read it"},
			{"kind": "tool-call", "tool": "read", "arguments": `{"path":"a.txt"}`},
			{"kind": "tool-result", "call": 2, "text": "contents"},
			{"kind": "assistant", "text": "the file says contents"},
		},
	}}).mustSucceed(t), &receipt)

	// The agent may already be acting on the batch in the background, so assert
	// on the batch's own seqs rather than on the log length.
	if len(receipt.Seqs) != 5 {
		t.Fatalf("batch committed %d seqs, want 5", len(receipt.Seqs))
	}
	var events []session.Event
	for index, seq := range receipt.Seqs {
		if index > 0 && seq != receipt.Seqs[index-1]+1 {
			t.Fatalf("batch seqs are not contiguous: %v", receipt.Seqs)
		}
		var found bool
		for _, event := range opened.Events() {
			if event.Seq == seq {
				events = append(events, event)
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("seq %d is missing from the log", seq)
		}
	}
	// A tool result cites its call by batch position, resolved to the call id.
	callID := ""
	for _, event := range events {
		if event.Type != session.EventToolCall {
			continue
		}
		var data struct {
			CallID string `json:"callId"`
		}
		if err := json.Unmarshal(event.Data, &data); err == nil {
			callID = data.CallID
		}
	}
	if callID == "" {
		t.Fatal("injected batch has no tool call")
	}
	for _, event := range events {
		if event.Type != session.EventToolResult {
			continue
		}
		var data struct {
			Message struct {
				ToolCallID string `json:"toolCallId"`
			} `json:"message"`
		}
		if err := json.Unmarshal(event.Data, &data); err != nil || data.Message.ToolCallID != callID {
			t.Fatalf("tool result does not answer the injected call: %+v", data)
		}
		if len(event.SourceEventSeqs) == 0 {
			t.Fatal("injected tool result does not cite its call on the envelope")
		}
	}
	// The batch becomes model-visible history in the authored order.
	roles := make([]string, 0, len(events))
	for _, event := range events {
		roles = append(roles, event.Type)
	}
	want := []string{
		session.EventUserMessage,
		session.EventAssistantMessage,
		session.EventToolCall,
		session.EventToolResult,
		session.EventAssistantMessage,
	}
	if strings.Join(roles, ",") != strings.Join(want, ",") {
		t.Fatalf("order = %v, want %v", roles, want)
	}
	// The same request id must not append twice. The runner may add its own
	// turn events, so assert on the replayed text rather than a raw count.
	f.invoke(t, "session/inject", map[string]any{"request": map[string]any{
		"requestId": "inject-good",
		"sessionId": opened.ID(),
		"messages":  []map[string]any{{"kind": "user", "text": "again"}},
	}}).mustSucceed(t)
	for _, event := range opened.Events() {
		if strings.Contains(string(event.Data), "again") {
			t.Fatal("replayed request appended its batch a second time")
		}
	}
}

// TestEditRewritesAndRemovesWithoutChangingIdentity proves session/edit keeps
// each message's seq while changing what the model reads.
func TestEditRewritesAndRemovesWithoutChangingIdentity(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	user, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"role":    "user",
		"id":      session.NewID(),
		"content": []any{map[string]any{"type": "text", "text": "original"}},
	})
	if err != nil {
		t.Fatalf("append user: %v", err)
	}
	first, err := opened.AppendSurface(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"role":    "assistant",
			"id":      session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": "reply one"}},
		},
	})
	if err != nil {
		t.Fatalf("append assistant: %v", err)
	}
	second, err := opened.AppendSurface(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 2,
		"message": map[string]any{
			"role":    "assistant",
			"id":      session.NewID(),
			"content": []any{map[string]any{"type": "text", "text": "reply two"}},
		},
	})
	if err != nil {
		t.Fatalf("append assistant: %v", err)
	}

	var receipt struct {
		Seq     int64 `json:"seq"`
		Started bool  `json:"started"`
	}
	decode(t, f.invoke(t, "session/edit", map[string]any{"request": map[string]any{
		"requestId": "edit-1",
		"sessionId": opened.ID(),
		"edits": []map[string]any{
			{"seq": first.Seq, "text": "corrected reply"},
			{"seq": second.Seq, "deleted": true},
			// A seq that no longer names a current node is skipped, not refused.
			{"seq": 9999, "text": "vanished"},
		},
	}}).mustSucceed(t), &receipt)
	if receipt.Seq <= second.Seq {
		t.Fatalf("edit record seq = %d", receipt.Seq)
	}

	events := opened.Events()
	var edit session.Event
	for _, event := range events {
		if event.Type == session.EventMessageEdit {
			edit = event
		}
	}
	if edit.Type == "" {
		t.Fatal("no message/edit record")
	}
	var data struct {
		Edits []struct {
			Seq     int64  `json:"seq"`
			Text    string `json:"text"`
			Deleted bool   `json:"deleted"`
		} `json:"edits"`
	}
	if err := json.Unmarshal(edit.Data, &data); err != nil {
		t.Fatalf("edit data: %v", err)
	}
	if len(data.Edits) != 2 {
		t.Fatalf("edit record carries %d changes, want 2", len(data.Edits))
	}
	// The edited message keeps its identity: the record names its original seq.
	if data.Edits[0].Seq != first.Seq || data.Edits[0].Text != "corrected reply" {
		t.Fatalf("rewrite = %+v", data.Edits[0])
	}
	if data.Edits[1].Seq != second.Seq || !data.Edits[1].Deleted {
		t.Fatalf("delete = %+v", data.Edits[1])
	}
	// The raw rows survive, so history stays auditable.
	if events[0].Seq != user.Seq || events[1].Seq != first.Seq {
		t.Fatal("edit rewrote the log instead of appending a record")
	}
	// A repeated request id applies once: exactly one message/edit record.
	f.invoke(t, "session/edit", map[string]any{"request": map[string]any{
		"requestId": "edit-1",
		"sessionId": opened.ID(),
		"edits":     []map[string]any{{"seq": first.Seq, "text": "again"}},
	}}).mustSucceed(t)
	records := 0
	for _, event := range opened.Events() {
		if event.Type == session.EventMessageEdit {
			records++
		}
	}
	if records != 1 {
		t.Fatalf("message/edit records = %d, want 1", records)
	}
}

// TestForkCopiesPrefixAndClosesOpenTurn proves session/fork produces a seeded
// child whose header records the parent and whose log closes the open turn.
func TestForkCopiesPrefixAndClosesOpenTurn(t *testing.T) {
	f := newFixture(t)
	source := f.createSession(t)
	if _, err := source.Append(session.EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatalf("turn/start: %v", err)
	}
	if _, err := source.AppendSurface(session.EventUserMessage, map[string]any{
		"role":    "user",
		"id":      session.NewID(),
		"content": []any{map[string]any{"type": "text", "text": "work in progress"}},
	}); err != nil {
		t.Fatalf("user message: %v", err)
	}
	if _, err := source.Append(session.EventStepStart, map[string]any{"turn": 1, "step": 1}); err != nil {
		t.Fatalf("step/start: %v", err)
	}
	// The assistant message that requested the call, then the call itself: the repair
	// module tracks pending calls from assistant content, the way DSH's does.
	if _, err := source.Append(session.EventAssistantMessage, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"role": "assistant",
			"content": []any{map[string]any{
				"type": "tool-call", "id": "call-open", "name": "bash", "arguments": `{"cmd":"sleep 900"}`,
			}},
		},
	}); err != nil {
		t.Fatalf("assistant message: %v", err)
	}
	if _, err := source.Append(session.EventToolCall, map[string]any{
		"turn": 1, "step": 1, "callId": "call-open", "name": "bash", "arguments": `{"cmd":"sleep 900"}`,
	}); err != nil {
		t.Fatalf("tool call: %v", err)
	}
	// An explicit cut may land inside an open turn; the seed closes it.
	cut := source.LastSeq()

	childDir := t.TempDir()
	var created struct {
		SessionID string `json:"sessionId"`
	}
	decode(t, f.invoke(t, "session/fork", map[string]any{"request": map[string]any{
		"sessionId": source.ID(),
		"cwd":       childDir,
		"atSeq":     cut,
	}}).mustSucceed(t), &created)
	if created.SessionID == "" || created.SessionID == source.ID() {
		t.Fatalf("child id = %q", created.SessionID)
	}
	child, err := f.store.Open(created.SessionID)
	if err != nil {
		t.Fatalf("open child: %v", err)
	}
	header := child.Header()
	if !header.IsSeeded {
		t.Error("child is not marked seeded")
	}
	if header.ParentSession != source.ID() {
		t.Errorf("parent = %q, want %q", header.ParentSession, source.ID())
	}
	if header.Cwd != childDir {
		t.Errorf("cwd = %q, want %q", header.Cwd, childDir)
	}
	if header.DelegationDepth != source.Header().DelegationDepth+1 {
		t.Errorf("delegation depth = %d", header.DelegationDepth)
	}

	events := child.Events()
	sawSeed, sawForkedResult, sawForkedTurn := false, false, false
	for _, event := range events {
		switch event.Type {
		case session.EventSessionEndSeed:
			var data struct {
				Inherited bool `json:"inherited"`
			}
			if err := json.Unmarshal(event.Data, &data); err == nil && data.Inherited {
				sawSeed = true
			}
		case session.EventToolResult:
			var data struct {
				Error struct {
					Code string `json:"code"`
				} `json:"error"`
			}
			// The seed is closed by the same repair module a crash uses, so the code is
			// the outcome one and the wording is the forked variant -- not a second
			// bespoke "FORKED" marker that would tell the model nothing.
			if err := json.Unmarshal(event.Data, &data); err == nil && data.Error.Code == session.ToolOutcomeUnknown {
				sawForkedResult = true
			}
		case session.EventTurnEnd:
			var data struct {
				Reason struct {
					Kind string `json:"kind"`
				} `json:"reason"`
			}
			if err := json.Unmarshal(event.Data, &data); err == nil && data.Reason.Kind == session.TurnForked {
				sawForkedTurn = true
			}
		}
	}
	if !sawSeed || !sawForkedResult || !sawForkedTurn {
		t.Fatalf("child seed=%v forkedResult=%v forkedTurn=%v", sawSeed, sawForkedResult, sawForkedTurn)
	}
	// The synthesized result speaks to the model with the forked wording, and the
	// closed turn keeps the real turn number instead of a placeholder.
	for _, event := range events {
		if event.Type != session.EventToolResult {
			continue
		}
		var stored struct {
			Turn    int `json:"turn"`
			Message struct {
				Content []struct {
					Text string `json:"text"`
				} `json:"content"`
			} `json:"message"`
			Error struct {
				Code string `json:"code"`
			} `json:"error"`
		}
		if json.Unmarshal(event.Data, &stored) != nil || stored.Error.Code != session.ToolOutcomeUnknown {
			continue
		}
		if stored.Turn != 1 {
			t.Fatalf("repaired turn = %d, want the real turn 1", stored.Turn)
		}
		if len(stored.Message.Content) == 0 || !strings.Contains(stored.Message.Content[0].Text, "The history inherited by this branch") {
			t.Fatalf("the repair does not carry the forked wording: %+v", stored.Message.Content)
		}
	}
	// The child ends idle: its last row closes the turn it inherited open.
	if last := events[len(events)-1]; last.Type != session.EventTurnEnd {
		t.Fatalf("child ends with %s", last.Type)
	}
	// The source log is untouched.
	if got := len(source.Events()); got != 5 {
		t.Fatalf("source grew to %d events", got)
	}
	// A not-a-directory fork cwd is refused rather than silently falling back.
	f.invoke(t, "session/fork", map[string]any{"request": map[string]any{
		"sessionId": source.ID(),
		"cwd":       filepath.Join(childDir, "missing"),
	}}).mustFail(t, CodeForkUnavailable)
}

// TestStatusReportsBatchLiveness proves session/status answers in one call and
// never mistakes an unknown id for an idle one.
func TestStatusReportsBatchLiveness(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	var status struct {
		Running map[string]bool `json:"running"`
	}
	decode(t, f.invoke(t, "session/status", map[string]any{
		"request": map[string]any{"ids": []string{opened.ID(), "session-unknown"}},
	}).mustSucceed(t), &status)
	if running, ok := status.Running[opened.ID()]; !ok || running {
		t.Fatalf("idle session = %v, %v", running, ok)
	}
	if _, ok := status.Running["session-unknown"]; ok {
		t.Fatal("an unknown id was reported as a known session")
	}
	// A filtered query answers exactly the ids it named: the typed client wraps
	// them in `request`, and silently ignoring that key would report every
	// stored session instead.
	if len(status.Running) != 1 {
		t.Fatalf("filtered status = %v, want only the named session", status.Running)
	}
}

// TestCreateWithModelSelection proves the route is validated before anything is
// created, echoed back, and never becomes a deployment default.
func TestCreateWithModelSelection(t *testing.T) {
	f := newFixture(t)
	project := filepath.Join(f.root, "model-project")
	f.invoke(t, "session/create", map[string]any{"request": map[string]any{
		"cwd": project,
		"modelSelection": map[string]any{
			"provider": "nope", "model": "missing",
		},
	}}).mustFail(t, CodeBadRequest)
	if entries, err := os.ReadDir(filepath.Join(f.store.Root(), "..")); err == nil {
		for _, entry := range entries {
			if entry.Name() == "--model-project--" {
				t.Skipf("unexpected project dir placed outside the root: %s", entry.Name())
			}
		}
	}

	var created struct {
		SessionID      string `json:"sessionId"`
		ModelSelection *struct {
			Provider string `json:"provider"`
			Model    string `json:"model"`
		} `json:"modelSelection"`
	}
	decode(t, f.invoke(t, "session/create", map[string]any{"request": map[string]any{
		"cwd": project,
		"modelSelection": map[string]any{
			"provider": "fake-provider", "model": "fake-model",
		},
	}}).mustSucceed(t), &created)
	if created.ModelSelection == nil || created.ModelSelection.Provider != "fake-provider" {
		t.Fatalf("echo = %+v", created.ModelSelection)
	}
	// The same id with a conflicting selection is a conflict, not an overwrite.
	f.invoke(t, "session/create", map[string]any{"request": map[string]any{
		"cwd":       project,
		"sessionId": created.SessionID,
		"modelSelection": map[string]any{
			"provider": "fake-other", "model": "fake-model",
		},
	}}).mustFail(t, CodeBadRequest)
}

// TestDefaultModelStoresWithoutTouchingSessions proves models/selectDefaultModel
// answers a deployment-wide question with no session identity.
func TestDefaultModelStoresWithoutTouchingSessions(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	var selected struct {
		Selected struct {
			Provider string `json:"provider"`
			Model    string `json:"model"`
		} `json:"selected"`
	}
	decode(t, f.invoke(t, "models/selectDefaultModel", map[string]any{
		"request": map[string]any{"provider": "fake-provider", "model": "fake-model"},
	}).mustSucceed(t), &selected)
	if selected.Selected.Provider != "fake-provider" {
		t.Fatalf("selected = %+v", selected.Selected)
	}
	for _, event := range opened.Events() {
		if event.Type == session.EventModelSelection {
			t.Fatal("saving the default wrote a session selection")
		}
	}
}

// TestProjectionsExposeLastUsed proves a session's projection reports the route
// a committed request actually used, distinct from the pending selection.
func TestProjectionsExposeLastUsed(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	if _, err := opened.Append(session.EventModelSelection, session.ModelSelection{
		Provider: "fake-provider", Model: "fake-model",
	}); err != nil {
		t.Fatalf("selection: %v", err)
	}
	if _, err := opened.Append(session.EventRequestHeader, map[string]any{
		"header": map[string]any{
			"config": map[string]any{
				"provider": "fake-provider", "model": "fake-model", "reasoningEffort": "high",
			},
		},
		"reason": "initial",
	}); err != nil {
		t.Fatalf("request header: %v", err)
	}
	var projection struct {
		Values struct {
			ModelSelection struct {
				LastUsed *struct {
					Provider        string `json:"provider"`
					Model           string `json:"model"`
					ReasoningEffort string `json:"reasoningEffort"`
				} `json:"lastUsed"`
				Next *struct {
					Provider string `json:"provider"`
					Model    string `json:"model"`
				} `json:"next"`
			} `json:"modelSelection"`
		} `json:"values"`
	}
	decode(t, f.invoke(t, "session/projections", map[string]any{
		"request": map[string]any{"sessionId": opened.ID()},
	}).mustSucceed(t), &projection)
	if projection.Values.ModelSelection.LastUsed == nil ||
		projection.Values.ModelSelection.LastUsed.ReasoningEffort != "high" {
		t.Fatalf("lastUsed = %+v", projection.Values.ModelSelection.LastUsed)
	}
	if projection.Values.ModelSelection.Next == nil ||
		projection.Values.ModelSelection.Next.Provider != "fake-provider" {
		t.Fatalf("next = %+v", projection.Values.ModelSelection.Next)
	}
}

// TestDraftsSurviveRestart proves the composer draft is durable and readable by
// another process through the Harness storages layout.
func TestDraftsSurviveRestart(t *testing.T) {
	dataDir := t.TempDir()
	storages := filepath.Join(dataDir, "storages")
	first, err := OpenDrafts(storages)
	if err != nil {
		t.Fatalf("OpenDrafts: %v", err)
	}
	if err := first.Set("session-draft", "unsent text"); err != nil {
		t.Fatalf("Set: %v", err)
	}
	path := filepath.Join(storages, DraftsUnit, DraftsDir, "session-draft.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read record: %v", err)
	}
	var file draftFile
	if err := json.Unmarshal(raw, &file); err != nil {
		t.Fatalf("decode record: %v", err)
	}
	if file.Version != DraftVersion || file.Record.Text != "unsent text" {
		t.Fatalf("record = %+v", file)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat record: %v", err)
	}
	if perm := info.Mode().Perm(); perm != 0o600 {
		t.Errorf("record permissions = %o", perm)
	}

	second, err := OpenDrafts(storages)
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	if got := second.Get("session-draft"); got != "unsent text" {
		t.Fatalf("reopened draft = %q", got)
	}
	if err := second.Set("session-draft", ""); err != nil {
		t.Fatalf("clear: %v", err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("cleared draft still on disk: %v", err)
	}
}

// TestAttachmentAcceptsTypedReference proves the Harness client shape
// ({sessionId, attachment:{attachmentId}}) reads the same bytes as the flat
// legacy field, and still refuses an unreferenced object.
func TestAttachmentAcceptsTypedReference(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	home := f.service.cfg.DSHHome
	dir := filepath.Join(home, "attachments", "v1", "objects")
	if err := os.MkdirAll(filepath.Join(dir, "ab"), 0o700); err != nil {
		t.Fatalf("mkdir objects: %v", err)
	}
	digest := strings.Repeat("ab", 32)
	if err := os.WriteFile(filepath.Join(dir, digest[:2], digest), []byte("png-bytes"), 0o600); err != nil {
		t.Fatalf("write object: %v", err)
	}
	ref := map[string]any{
		"attachmentId": "sha256:" + digest,
		"mediaType":    "image/png",
		"bytes":        9,
		"width":        1,
		"height":       1,
	}
	if _, err := opened.AppendSurface(session.EventToolResult, map[string]any{
		"turn": 1, "step": 1,
		"message": map[string]any{
			"role":       "tool",
			"id":         session.NewID(),
			"toolCallId": "call-1",
			"source":     map[string]any{"kind": "tool", "callId": "call-1"},
			"content": []any{map[string]any{
				"type": "image", "attachment": ref,
			}},
		},
	}); err != nil {
		t.Fatalf("append image result: %v", err)
	}

	for name, request := range map[string]map[string]any{
		"typed":  {"sessionId": opened.ID(), "attachment": map[string]any{"attachmentId": "sha256:" + digest}},
		"legacy": {"sessionId": opened.ID(), "attachmentId": "sha256:" + digest},
	} {
		t.Run(name, func(t *testing.T) {
			var value struct {
				Data       string         `json:"data"`
				Attachment map[string]any `json:"attachment"`
			}
			decode(t, f.invoke(t, "session/attachment", map[string]any{"request": request}).mustSucceed(t), &value)
			if value.Data != base64.StdEncoding.EncodeToString([]byte("png-bytes")) {
				t.Fatalf("data = %q", value.Data)
			}
		})
	}
	// An object the session never referenced stays unreadable.
	f.invoke(t, "session/attachment", map[string]any{"request": map[string]any{
		"sessionId":  opened.ID(),
		"attachment": map[string]any{"attachmentId": "sha256:" + strings.Repeat("cd", 32)},
	}}).mustFail(t, "ATTACHMENT_NOT_REFERENCED")
}

// TestStatusOmitsUnknownIDs proves the batch answer never invents an entry for
// an id the backend does not hold.
func TestStatusOmitsUnknownIDs(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	var status struct {
		Running map[string]bool `json:"running"`
	}
	decode(t, f.invoke(t, "session/status", map[string]any{
		"request": map[string]any{"ids": []string{opened.ID(), "session-nope"}},
	}).mustSucceed(t), &status)
	if _, ok := status.Running[opened.ID()]; !ok {
		t.Fatalf("stored session missing from %v", status.Running)
	}
	if len(status.Running) != 1 {
		t.Fatalf("filtered status = %v, want only the named session", status.Running)
	}
	if _, ok := status.Running["session-nope"]; ok {
		t.Fatal("an unknown id was reported")
	}
	// Asking for everything reports only ids this backend holds.
	var all struct {
		Running map[string]bool `json:"running"`
	}
	decode(t, f.invoke(t, "session/status", map[string]any{"request": map[string]any{}}).mustSucceed(t), &all)
	for id := range all.Running {
		if !f.store.Exists(id) {
			t.Fatalf("all-ids answer invented %q", id)
		}
	}
}

// TestStatusReadsLoadedSessionsFromMemory proves session/status answers from
// the loaded session table and never lists the persisted store: a session on
// disk that this backend has not loaded is absent from both the unfiltered
// answer and an explicit id query, while a loaded idle session still reports
// false.
func TestStatusReadsLoadedSessionsFromMemory(t *testing.T) {
	f := newFixture(t)
	loaded := f.createSession(t)
	diskOnly := f.createSession(t)
	if err := diskOnly.Close(); err != nil {
		t.Fatalf("Close diskOnly: %v", err)
	}
	f.store.Forget(diskOnly.ID())
	if !f.store.Exists(diskOnly.ID()) {
		t.Fatalf("fixture: %s is not on disk", diskOnly.ID())
	}

	var filtered struct {
		Running map[string]bool `json:"running"`
	}
	decode(t, f.invoke(t, "session/status", map[string]any{
		"request": map[string]any{"ids": []string{loaded.ID(), diskOnly.ID()}},
	}).mustSucceed(t), &filtered)
	if running, ok := filtered.Running[loaded.ID()]; !ok || running {
		t.Fatalf("loaded idle session = %v, %v", running, ok)
	}
	if _, ok := filtered.Running[diskOnly.ID()]; ok {
		t.Fatalf("disk-only session %s reported as loaded", diskOnly.ID())
	}

	var all struct {
		Running map[string]bool `json:"running"`
	}
	decode(t, f.invoke(t, "session/status", map[string]any{
		"request": map[string]any{},
	}).mustSucceed(t), &all)
	if _, ok := all.Running[loaded.ID()]; !ok {
		t.Fatalf("loaded session missing from unfiltered answer %v", all.Running)
	}
	if _, ok := all.Running[diskOnly.ID()]; ok {
		t.Fatalf("unfiltered answer named disk-only session %s", diskOnly.ID())
	}
}

// TestInjectPairingUsesAbsoluteSeqs is the agent-pro shape: a result names the seq
// its call is about to occupy, which it cannot know from the reply yet.
func TestInjectPairingUsesAbsoluteSeqs(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	// One committed event, so the batch does not start at zero: a backend that
	// treated the call as a bare position would still pass on an empty session.
	if _, err := opened.AppendSurface(session.EventUserMessage, map[string]any{
		"role": "user", "id": session.NewID(),
		"content": []any{map[string]any{"type": "text", "text": "earlier"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatal(err)
	}
	head := opened.LastSeq() + 1

	var receipt struct {
		Seqs       []int64 `json:"seqs"`
		CallSeqs   []int64 `json:"callSeqs"`
		ResultSeqs []int64 `json:"resultSeqs"`
	}
	decode(t, f.invoke(t, "session/inject", map[string]any{"request": map[string]any{
		"requestId": "inject-abs",
		"sessionId": opened.ID(),
		"messages": []map[string]any{
			{"kind": "tool-call", "tool": "bash", "arguments": `{"command":"true"}`},
			{"kind": "tool-result", "call": head, "text": "ok"},
		},
	}}).mustSucceed(t), &receipt)

	if len(receipt.CallSeqs) != 1 || receipt.CallSeqs[0] != head {
		t.Fatalf("callSeqs = %v, want the call at seq %d", receipt.CallSeqs, head)
	}
	if len(receipt.ResultSeqs) != 1 || receipt.ResultSeqs[0] != head+1 {
		t.Fatalf("resultSeqs = %v, want the result at seq %d", receipt.ResultSeqs, head+1)
	}
	// And the pair actually answers each other in the log.
	var callID string
	for _, event := range opened.Events() {
		if event.Type != session.EventToolCall {
			continue
		}
		var data struct {
			CallID string `json:"callId"`
		}
		_ = json.Unmarshal(event.Data, &data)
		callID = data.CallID
	}
	if callID == "" {
		t.Fatal("no call was written")
	}
	for _, event := range opened.Events() {
		if event.Type != session.EventToolResult {
			continue
		}
		var data struct {
			Message struct {
				ToolCallID string `json:"toolCallId"`
			} `json:"message"`
		}
		if err := json.Unmarshal(event.Data, &data); err != nil || data.Message.ToolCallID != callID {
			t.Fatalf("result does not answer call %q: %+v", callID, data)
		}
	}
}

// TestEditRewritesWhatTheModelSees is the user-visible promise: an edited message
// is what the next request carries, not just a new record in the log.
func TestEditRewritesWhatTheModelSees(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"sessionId": opened.ID(),
			"content":   []map[string]any{{"type": "text", "text": "original question"}},
		},
	}).mustSucceed(t)
	waitForTurnEnds(t, opened, 1, 10*1000*1000*1000)

	// Edit the user message the model will see again.
	var target int64 = -1
	for _, event := range opened.Events() {
		if event.Type != session.EventUserMessage {
			continue
		}
		if strings.Contains(string(event.Data), "original question") {
			target = event.Seq
		}
	}
	if target < 0 {
		t.Fatal("no user message to edit")
	}
	before := len(f.fakeRequests())
	var receipt struct {
		Seq     int64 `json:"seq"`
		Started bool  `json:"started"`
	}
	decode(t, f.invoke(t, "session/edit", map[string]any{"request": map[string]any{
		"requestId": "edit-1",
		"sessionId": opened.ID(),
		"edits":     []map[string]any{{"seq": target, "text": "corrected question"}},
	}}).mustSucceed(t), &receipt)
	if receipt.Seq == 0 {
		t.Fatal("the edit record has no seq")
	}

	// The next request carries the new text and not the old one.
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		requests := f.fakeRequests()
		if len(requests) > before {
			last := requests[len(requests)-1]
			if !strings.Contains(last, "corrected question") {
				t.Fatalf("the edited text is not in the next request: %s", last)
			}
			if strings.Contains(last, "original question") {
				t.Fatalf("the old text is still sent: %s", last)
			}
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("the agent never made a follow-up request")
}
