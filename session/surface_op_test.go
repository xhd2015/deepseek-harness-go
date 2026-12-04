package session

import (
	"encoding/json"
	"testing"
)

// TestAppendSurfaceOnlyMarksSurfaceTypes pins DSH's rule
// (packages/core/session/src/surface.ts): only the five message types may carry a
// surfaceOp. A non-surface event written through AppendSurface must not get one,
// because a DSH client rejects the whole session's history when it finds one.
func TestAppendSurfaceOnlyMarksSurfaceTypes(t *testing.T) {
	store := newTestStore(t)
	opened, err := store.Create(t.TempDir(), "std-no-subagent")
	if err != nil {
		t.Fatal(err)
	}
	defer opened.Close()

	allowed := []string{EventSystemMessage, "developer/message", EventUserMessage, EventAssistantMessage, EventToolResult}
	for _, typ := range allowed {
		event, err := opened.AppendSurface(typ, map[string]any{"role": "user", "id": NewID(), "content": []any{}, "message": map[string]any{}})
		if err != nil {
			t.Fatalf("%s: %v", typ, err)
		}
		if event.SurfaceOp == nil {
			t.Errorf("%s lost its surfaceOp", typ)
		}
	}
	for _, typ := range []string{EventSessionTitle, "goal/change", "deliverables/presented", EventTurnStart} {
		event, err := opened.AppendSurface(typ, map[string]any{"title": "t"})
		if err != nil {
			t.Fatalf("%s: %v", typ, err)
		}
		if event.SurfaceOp != nil {
			t.Errorf("%s carried a surfaceOp", typ)
		}
	}
}

// TestLogOnlyMarksSurfaceTypes is the property a DSH client depends on: walking the
// whole log, every surfaceOp sits on one of the five surface types.
func TestLogOnlyMarksSurfaceTypes(t *testing.T) {
	opened := newProjectionSession(t)
	if _, err := opened.Append(EventSessionTitle, map[string]any{"title": "t", "messageSeqs": []int64{}}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append("goal/change", map[string]any{"action": "create"}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.Append("deliverables/presented", map[string]any{"files": []any{}}); err != nil {
		t.Fatal(err)
	}
	if _, err := opened.AppendSurface(EventUserMessage, map[string]any{
		"role": "user", "id": NewID(),
		"content": []any{map[string]any{"type": "text", "text": "hi"}},
		"source":  map[string]any{"kind": "user"},
	}); err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(opened.Events())
	if err != nil {
		t.Fatal(err)
	}
	_ = raw
	for _, event := range opened.Events() {
		if event.SurfaceOp == nil {
			continue
		}
		if !SurfaceType(event.Type) {
			t.Fatalf("%s (seq %d) carries a surfaceOp", event.Type, event.Seq)
		}
	}
}
