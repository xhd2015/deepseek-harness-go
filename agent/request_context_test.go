package agent

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// TestRequestContextRecordsTheResolvedWindow pins what a context panel reads.
//
// The row used to omit contextWindow when the route declared none, so the panel
// kept dividing by the previous route's number while compaction used another.
// A window the reader cannot see is not a detail: it is the denominator of every
// percentage on the page.
func TestRequestContextRecordsTheResolvedWindow(t *testing.T) {
	model := &scriptedModel{bodies: []string{
		"data: " + `{"choices":[{"delta":{"content":"done"}}]}` + "\n\n" +
			"data: " + `{"choices":[{"delta":{},"finish_reason":"stop"}]}` + "\n\n" +
			"data: [DONE]\n\n",
	}}
	server := httptest.NewServer(model)
	t.Cleanup(server.Close)

	catalog := &modelconfig.Catalog{
		Default:              modelconfig.Selection{Provider: "p", Model: "undeclared"},
		DefaultContextWindow: modelconfig.DefaultLiveContextWindow,
		DefaultMaxTokens:     modelconfig.DefaultLiveMaxTokens,
		Providers: []modelconfig.Provider{{
			ID: "p", Protocol: llm.ProtocolOpenAIChat, BaseURL: server.URL, APIKey: "k",
			Models: []modelconfig.Model{{ID: "undeclared"}},
		}},
	}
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
		Catalog:  catalog,
		Clients:  map[string]*llm.Client{routeKey("p", "undeclared"): llm.New(llm.Config{BaseURL: server.URL, Model: "undeclared", APIKey: "k"})},
		Provider: "p", Model: "undeclared", Store: store,
	})
	t.Cleanup(runner.Close)
	if !runner.Start(context.Background(), PromptRequest{
		Session: opened, Content: []ContentPart{{Type: "text", Text: "hi"}}, RPCID: "rpc-win",
	}) {
		t.Fatal("Start reported the session was busy")
	}
	waitIdle(t, runner, opened)

	var found bool
	for _, event := range opened.Events() {
		if event.Type != session.EventRequestContext {
			continue
		}
		found = true
		var row struct {
			ContextWindow int `json:"contextWindow"`
		}
		if err := json.Unmarshal(event.Data, &row); err != nil {
			t.Fatalf("context row: %v", err)
		}
		if row.ContextWindow != modelconfig.DefaultLiveContextWindow {
			t.Fatalf("contextWindow = %d, want the resolved %d", row.ContextWindow, modelconfig.DefaultLiveContextWindow)
		}
	}
	if !found {
		t.Fatal("no request/context row was recorded")
	}
}

func TestRequestContextIncrementalMeasurement(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	ctx := t.Context()
	prompt := "system"
	tools := []llm.ToolDef{{Name: "read"}}
	appendEvent := func(kind, data string) session.Event {
		t.Helper()
		event, err := opened.AppendSurface(kind, json.RawMessage(data))
		if err != nil {
			t.Fatal(err)
		}
		return event
	}
	check := func(wantResume int64, wantSigned bool) {
		t.Helper()
		frame, err := runner.openRequestContext(ctx, opened, prompt, tools, session.SeqRange{}, "")
		if err != nil {
			t.Fatal(err)
		}
		defer frame.close()
		seed := requestMeasurementVersion + historyPrefixSeed(&frame.system, frame.tools)
		start, err := frame.snapshot.RequestCheckpoint(ctx, seed, frame.openToolOrder)
		if err != nil || start.Order != wantResume {
			t.Fatalf("resumed at %d, want %d: %v", start.Order, wantResume, err)
		}
		if err := frame.measureRequest(ctx, true); err != nil {
			t.Fatal(err)
		}

		full, err := runner.openRequestContext(ctx, opened, prompt, tools, session.SeqRange{}, "")
		if err != nil {
			t.Fatal(err)
		}
		defer full.close()
		if err := full.measure(ctx, true, nil); err != nil {
			t.Fatal(err)
		}
		if frame.tokens != full.tokens || frame.digest != full.digest || frame.wireSystem != full.wireSystem {
			t.Fatalf("incremental measurement differs from full walk: tokens %d/%d, digest %s/%s, system %q/%q",
				frame.tokens, full.tokens, frame.digest, full.digest, frame.wireSystem, full.wireSystem)
		}
		var signed bool
		if err := frame.source(ctx, func(message llm.Message) error {
			signed = signed || signedReasoning(message)
			return nil
		}); err != nil || signed != wantSigned {
			t.Fatalf("request carried signed thinking = %v, want %v: %v", signed, wantSigned, err)
		}
	}
	head := appendEvent(session.EventUserMessage, `{"content":[{"type":"text","text":"head"}]}`)
	assistant := appendEvent(session.EventAssistantMessage, `{"message":{
		"content":[{"type":"reasoning","text":"stale thinking"},{"type":"tool-call","id":"call","name":"read","arguments":"{}"}],
		"source":{"replayState":{"response":{"prefixDigest":"stale"},"blocks":[{"type":"reasoning","signature":"sig"},{"type":"tool-call"}]}}
	}}`)
	check(-1, false)
	check(assistant.Seq, false)

	result := appendEvent(session.EventToolResult, `{"message":{"toolCallId":"call","content":[{"type":"text","text":"result"}]}}`)
	check(head.Seq, true)
	check(result.Seq, true)
	tail := appendEvent(session.EventUserMessage, `{"content":[{"type":"text","text":"next"}]}`)
	// The closing tool round replaces the previous open-round decisions.
	check(head.Seq, false)
	check(tail.Seq, false)

	appendEvent(session.EventMessageEdit, `{"edits":[{"seq":`+strconv.FormatInt(tail.Seq, 10)+`,"text":"changed"}]}`)
	check(head.Seq, false)
	appendEvent(session.EventMessageEdit, `{"edits":[{"seq":`+strconv.FormatInt(tail.Seq, 10)+`,"deleted":true}]}`)
	check(head.Seq, true)

	replacement, err := opened.AppendReplacing(session.EventUserMessage,
		[]byte(`{"content":[{"type":"text","text":"compacted"}]}`), session.SeqRange{Start: head.Seq, End: result.Seq})
	if err != nil {
		t.Fatal(err)
	}
	check(-1, false)
	// Replacements keep their original model position despite their later event sequence.
	check(head.Seq, false)
	if replacement.Seq <= tail.Seq {
		t.Fatal("test requires a replacement appended after its original range")
	}
	prompt = "another system"
	check(-1, false)
	tools = []llm.ToolDef{{Name: "write"}}
	check(-1, false)
}

func TestRequestContextMeasuresExternalAttachmentAgain(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	ctx := t.Context()
	home := t.TempDir()
	runner.tools.SetDSHHome(home)
	image := []byte("attachment bytes")
	id, err := runner.tools.storeAttachment(image)
	if err != nil {
		t.Fatal(err)
	}
	digest := strings.TrimPrefix(id, "sha256:")
	path := filepath.Join(home, "attachments", "v1", "objects", digest[:2], digest)
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	appendUser := func(blocks []transcriptBlock) session.Event {
		t.Helper()
		event, err := opened.AppendSurface(session.EventUserMessage, transcriptMessage{Content: blocks})
		if err != nil {
			t.Fatal(err)
		}
		return event
	}
	head := appendUser([]transcriptBlock{{Type: "text", Text: "head"}})
	user := appendUser([]transcriptBlock{{Type: "image", Attachment: &attachmentRef{
		AttachmentID: id, MediaType: "image/png", Name: "image",
	}}})
	tail := appendUser([]transcriptBlock{{Type: "text", Text: strings.Repeat("tail ", 2000)}})
	open := func() *modelRequestContext {
		t.Helper()
		req, err := runner.openRequestContext(ctx, opened, "system", nil, session.SeqRange{}, "")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(req.close)
		return req
	}
	measure := func(wantResume int64) *modelRequestContext {
		t.Helper()
		req := open()
		seed := requestMeasurementVersion + historyPrefixSeed(&req.system, req.tools)
		plan, err := req.planRequestAttachments(ctx)
		if err != nil {
			t.Fatal(err)
		}
		state, err := plan.checkpoint(ctx, req.snapshot, seed, req.openToolOrder)
		if err != nil || state.Order != wantResume {
			t.Fatalf("checkpoint = %+v, want order %d: %v", state, wantResume, err)
		}
		if err := req.measureRequest(ctx, false); err != nil {
			t.Fatal(err)
		}
		full := open()
		if err := full.measure(ctx, false, nil); err != nil {
			t.Fatal(err)
		}
		if req.digest != full.digest || req.tokens != full.tokens {
			t.Fatalf("cached digest/tokens %q/%d differ from full walk %q/%d", req.digest, req.tokens, full.digest, full.tokens)
		}
		full.close()
		return req
	}
	missing := measure(-1)
	measure(tail.Seq).close()
	if err := os.WriteFile(path, image, 0600); err != nil {
		t.Fatal(err)
	}
	if err := missing.source(ctx, func(llm.Message) error { return nil }); err == nil {
		t.Fatal("a prepared request streamed after its missing image was restored")
	}
	missing.close()
	present := measure(head.Seq)
	if present.digest == missing.digest {
		t.Fatal("restoring the attachment did not change the digest")
	}
	present.close()
	appendTail := appendUser([]transcriptBlock{{Type: "text", Text: "new tail"}})
	measure(tail.Seq).close()
	before := measure(appendTail.Seq)
	if err := before.source(ctx, func(llm.Message) error { return nil }); err != nil {
		t.Fatalf("streaming the stable checkpoint: %v", err)
	}
	// Replace the file with a different object of the same size and mtime.
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	replacement := path + ".replacement"
	if err := os.WriteFile(replacement, []byte(strings.Repeat("x", len(image))), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(replacement, info.ModTime(), info.ModTime()); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, path); err != nil {
		t.Fatal(err)
	}
	if err := before.source(ctx, func(llm.Message) error { return nil }); err == nil {
		t.Fatal("a prepared request streamed after its attachment was replaced")
	}
	before.close()
	changed := measure(head.Seq)
	if changed.digest == before.digest {
		t.Fatal("same-length attachment replacement did not change the digest")
	}
	changed.close()
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	measure(head.Seq).close()
	measure(appendTail.Seq).close()
	if err := os.WriteFile(path, image, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append(session.EventImageOffload, map[string]any{
		"targets": []map[string]any{{"seq": user.Seq, "imageIndexes": []int{0}}},
	}); err != nil {
		t.Fatal(err)
	}
	offloaded := measure(head.Seq)
	if offloaded.digest == missing.digest || offloaded.digest == present.digest {
		t.Fatal("offload placeholder did not reach the digest")
	}
	offloaded.close()
	measure(appendTail.Seq).close()
}

func TestRequestContextStreamValidatesSignaturesThroughTheLastReplay(t *testing.T) {
	runner, opened := newTestAgent(t, &fakeModel{answer: "ok"})
	ctx := t.Context()
	prompt := "initial system"
	appendEvent := func(kind string, payload any) session.Event {
		t.Helper()
		e, err := opened.AppendSurface(kind, payload)
		if err != nil {
			t.Fatal(err)
		}
		return e
	}
	const first = "prefix"
	user := appendEvent(session.EventUserMessage, json.RawMessage(`{"content":[{"type":"text","text":"prefix"}]}`))
	digest := chainPrefixDigest(historyPrefixSeed(&prompt, json.RawMessage("null")), prefixMessageOf(llm.Message{Role: "user", Content: first}))
	appendSigned := func(prefixDigest string) session.Event {
		t.Helper()
		return appendEvent(session.EventAssistantMessage, map[string]any{
			"message": map[string]any{
				"content": []map[string]string{{"type": "reasoning", "text": "sign this"}},
				"source": map[string]any{"replayState": map[string]any{
					"response": map[string]string{"prefixDigest": prefixDigest},
					"blocks":   []map[string]string{{"type": "reasoning", "signature": "valid"}},
				}},
			},
		})
	}
	signed := appendSigned(digest)
	tail := appendEvent(session.EventUserMessage, json.RawMessage(`{"content":[{"type":"text","text":"after signature"}]}`))
	check := func(text string, span session.SeqRange, wantOrder, reusedOrder int64, wantSignatures int) string {
		t.Helper()
		frame, err := runner.openRequestContext(ctx, opened, text, nil, span, "")
		if err != nil {
			t.Fatal(err)
		}
		defer frame.close()
		if span == (session.SeqRange{}) {
			if err := frame.measureRequest(ctx, true); err != nil {
				t.Fatal(err)
			}
		}
		reused := int64(-1)
		if frame.replayCheckpoint != nil {
			reused = frame.replayCheckpoint.Order
		}
		if reused != reusedOrder {
			t.Fatalf("replayed through %d, want %d", reused, reusedOrder)
		}
		if frame.lastSignedOrder != wantOrder {
			t.Fatalf("last signature order = %d, want %d", frame.lastSignedOrder, wantOrder)
		}
		var streamed []llm.Message
		if err := frame.source(ctx, func(message llm.Message) error {
			streamed = append(streamed, message)
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		var full []llm.Message
		var fullDigest string
		if err := frame.walk(ctx, func(_ int64, message llm.Message) error {
			full = append(full, message)
			return nil
		}, &fullDigest); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(streamed, full) {
			t.Fatalf("streamed messages differ from the full prefix walk")
		}
		count := 0
		for _, message := range streamed {
			if signedReasoning(message) {
				count++
			}
		}
		if count != wantSignatures {
			t.Fatalf("stream replayed %d signatures, want %d", count, wantSignatures)
		}
		return fullDigest
	}
	check(prompt, session.SeqRange{}, signed.Seq, -1, 1)
	fullDigest := check(prompt, session.SeqRange{}, signed.Seq, tail.Seq, 1)
	next := appendSigned(fullDigest)
	check(prompt, session.SeqRange{}, next.Seq, tail.Seq, 2)
	check(prompt, session.SeqRange{}, next.Seq, next.Seq, 2)
	check(prompt+" changed", session.SeqRange{}, next.Seq, -1, 0)
	check(prompt+" changed", session.SeqRange{}, next.Seq, next.Seq, 0)
	check(prompt, session.SeqRange{Start: tail.Seq, End: tail.Seq}, -1, -1, 0)
	appendEvent(session.EventMessageEdit, map[string]any{
		"edits": []map[string]any{{"seq": user.Seq, "text": "updated"}},
	})
	check(prompt, session.SeqRange{}, next.Seq, -1, 0)
	if err := os.RemoveAll(filepath.Join(opened.Dir(), "sink")); err != nil {
		t.Fatal(err)
	}
	check(prompt, session.SeqRange{}, next.Seq, -1, 0)
	check(prompt, session.SeqRange{}, next.Seq, next.Seq, 0)
	appendEvent(session.EventMessageEdit, map[string]any{
		"edits": []map[string]any{{"seq": signed.Seq, "text": "replaced"}, {"seq": next.Seq, "deleted": true}},
	})
	check(prompt, session.SeqRange{}, -1, -1, 0)
}
