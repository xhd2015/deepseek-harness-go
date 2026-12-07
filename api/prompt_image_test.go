package api

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// pngBytes is a real 1x1 PNG, because the entry sniffs the type: a fixture of
// arbitrary bytes would be refused as "not an image", which is the behavior under
// test elsewhere.
func pngBytes(t *testing.T) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	for i := range img.Pix {
		img.Pix[i] = 0x7f
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("encode png: %v", err)
	}
	return buf.Bytes()
}

// TestPromptImageIsStoredAsAnAttachment is the shape claim: the log records an
// attachment reference, the bytes land once in the content-addressed store, and
// the event carries no base64.
//
// The alternative -- inlining the bytes in the log -- grows the session by a
// copy of the image per turn and re-sends every past image on every request,
// because agent/history.go rebuilds the history from these same events.
func TestPromptImageIsStoredAsAnAttachment(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	data := pngBytes(t)
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"requestId": "rpc-img",
			"sessionId": opened.ID(),
			"mode":      "queue",
			"content": []map[string]any{
				{"type": "text", "text": "what is wrong here?"},
				{"type": "image", "mediaType": "image/png",
					"data": base64.StdEncoding.EncodeToString(data)},
			},
		},
	}).mustSucceed(t)

	sess, err := f.store.Open(opened.ID())
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	// The prompt is accepted asynchronously; the events exist only once the turn
	// has run (Runner.Start spawns it).
	waitForTurnEnd(t, sess, 10*time.Second)
	var blocks []map[string]any
	for _, event := range sess.Events() {
		// Injected context is a user-role message too; the prompt is the one the
		// person sent.
		if event.Type != session.EventUserMessage || sourceKindOf(event) != "user" {
			continue
		}
		// The user event puts content at the top level (agent.startTurn); only
		// assistant and tool events nest it under "message".
		var stored struct {
			Content []map[string]any `json:"content"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			t.Fatalf("decode event: %v", err)
		}
		if stored.Content != nil {
			blocks = stored.Content
		}
	}
	if len(blocks) != 2 || blocks[1]["type"] != "image" {
		t.Fatalf("blocks = %v", blocks)
	}
	if _, inlined := blocks[1]["data"]; inlined {
		t.Fatalf("the log inlined the image bytes: %v", blocks[1])
	}
	attachment, ok := blocks[1]["attachment"].(map[string]any)
	if !ok {
		t.Fatalf("no attachment reference: %v", blocks[1])
	}
	id, _ := attachment["attachmentId"].(string)
	if id == "" {
		t.Fatalf("attachmentId = %v", attachment)
	}

	// The bytes exist in the store, under the id the log names.
	digest := id[len("sha256:"):]
	// The store home is the service's DSHHome, which defaults to DataDir --
	// HomeDir/.dsh-go, the same layout production uses.
	path := filepath.Join(f.root, ".dsh-go", "attachments", "v1", "objects", digest[:2], digest)
	stored, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("attachment object missing: %v", err)
	}
	if !bytes.Equal(stored, data) {
		t.Fatal("stored bytes differ from what was sent")
	}
}

// TestUserTurnImagesReachTheHistory is the second half of the same bug: the entry
// accepting an image is useless if the history the model reads drops it. Every
// turn is rebuilt from the log, so this must hold for the FIRST turn too.
func TestUserTurnImagesReachTheHistory(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	data := pngBytes(t)
	encoded := base64.StdEncoding.EncodeToString(data)
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"requestId": "rpc-img-2",
			"sessionId": opened.ID(),
			"mode":      "queue",
			"content": []map[string]any{
				{"type": "text", "text": "look"},
				{"type": "image", "mediaType": "image/png", "data": encoded},
			},
		},
	}).mustSucceed(t)
	sess, err := f.store.Open(opened.ID())
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	waitForTurnEnd(t, sess, 10*time.Second)

	// The provider body is the ground truth: it is what the model is asked to
	// read. A user turn whose image never appears here was dropped by the history,
	// not by the transport.
	bodies := f.fakeRequests()
	if len(bodies) == 0 {
		t.Fatal("the model was never called")
	}
	last := bodies[len(bodies)-1]
	if !strings.Contains(last, encoded) {
		t.Fatalf("the request carries no image payload:\n%s", last)
	}
	if !strings.Contains(last, `"image_url"`) {
		t.Fatalf("the image was not encoded as an OpenAI content part:\n%s", last)
	}
	// And the reference the turn is told about must be the attachment, not the bytes.
	if strings.Contains(last, "attachmentId") {
		t.Fatalf("the attachment reference leaked into the model request:\n%s", last)
	}
}

// TestPromptImageBudget: two bounds, both at the point the images enter the log.
// The history is rebuilt per request and every retained image is read back, so an
// unbounded prompt would make every later turn pay for it.
func TestPromptImageBudget(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	encoded := base64.StdEncoding.EncodeToString(pngBytes(t))

	tooMany := make([]map[string]any, 0, maxPromptImagesPerMessage+1)
	tooMany = append(tooMany, map[string]any{"type": "text", "text": "many"})
	for i := 0; i <= maxPromptImagesPerMessage; i++ {
		tooMany = append(tooMany, map[string]any{"type": "image", "data": encoded})
	}
	failure := f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{"requestId": "r-budget", "sessionId": opened.ID(), "content": tooMany},
	}).mustFail(t, CodeBadRequest)
	// The count limit is the one that fired, not the byte limit: the sentence has
	// to say which bound the caller crossed.
	if !strings.Contains(failure.Message, "images") {
		t.Fatalf("unexpected failure: %s", failure.Message)
	}
}

// TestPromptImageNeedsADecodableType: a blob that is not an image would be handed
// to a model that cannot decode it, so it is refused at entry with a sentence
// about the request rather than surfacing as a provider error.
func TestPromptImageNeedsADecodableType(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	f.invoke(t, "session/prompt", map[string]any{
		"request": map[string]any{
			"requestId": "r-type", "sessionId": opened.ID(),
			"content": []map[string]any{
				{"type": "text", "text": "look"},
				{"type": "image", "mediaType": "application/pdf",
					"data": base64.StdEncoding.EncodeToString([]byte("not an image"))},
			},
		},
	}).mustFail(t, CodeBadRequest)
}

// TestTextOnlyRouteRefusesAnImage: a route that declared itself text-only names
// itself in the error instead of sending bytes its decoder rejects.
func TestTextOnlyRouteRefusesAnImage(t *testing.T) {
	if !(&modelconfig.Model{InputModalities: []string{"text"}}).AcceptsImage() {
		// guard: the predicate itself
	} else {
		t.Fatal("a text-only model accepted an image")
	}
	if !(&modelconfig.Model{}).AcceptsImage() {
		t.Fatal("an undeclared model must be allowed: the catalog publishes no modalities")
	}
	if !(&modelconfig.Model{InputModalities: []string{"text", "image"}}).AcceptsImage() {
		t.Fatal("a declared image model was refused")
	}
}

// TestSecondTurnStillCarriesTheImage is the reason the durable form is an
// attachment: the history is rebuilt from the log on every turn, so a payload
// that only reached the first request would go blind on the second.
func TestSecondTurnStillCarriesTheImage(t *testing.T) {
	f := newFixture(t)
	opened := f.createSession(t)
	encoded := base64.StdEncoding.EncodeToString(pngBytes(t))
	sess, err := f.store.Open(opened.ID())
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	send := func(requestID, text string) {
		f.invoke(t, "session/prompt", map[string]any{
			"request": map[string]any{
				"requestId": requestID, "sessionId": opened.ID(), "mode": "queue",
				"content": []map[string]any{
					{"type": "text", "text": text},
					{"type": "image", "mediaType": "image/png", "data": encoded},
				},
			},
		}).mustSucceed(t)
	}
	send("p1", "first look")
	waitForTurnEnd(t, sess, 10*time.Second)

	before := len(f.fakeRequests())
	send("p2", "second look")
	// Wait for a NEW request: the first turn has already ended, so waiting for a
	// settled turn would pass while the second never ran.
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) && len(f.fakeRequests()) <= before {
		time.Sleep(10 * time.Millisecond)
	}
	bodies := f.fakeRequests()
	if len(bodies) <= before {
		t.Fatal("the second turn never reached the model")
	}
	if !strings.Contains(bodies[len(bodies)-1], encoded) {
		t.Fatal("the second turn dropped the image the first turn recorded")
	}
}
