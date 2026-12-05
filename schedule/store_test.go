package schedule

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// TestGoldenStoreRoundTrip reads a file in DSH's layout, reports its fields, and
// writes it back so the next reader sees the same task.
func TestGoldenStoreRoundTrip(t *testing.T) {
	dir := t.TempDir()
	golden, err := os.ReadFile(filepath.Join("testdata", "golden-schedule.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, FileName), golden, 0o644); err != nil {
		t.Fatal(err)
	}
	store, err := Open(dir)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	tasks := store.All()
	if len(tasks) != 1 {
		t.Fatalf("tasks = %d", len(tasks))
	}
	task := tasks[0]
	if task.Record.Kind != "rrule" || task.Record.ID != "schedule-8fc67374-8390-4ab8-a143-ade884ced008" {
		t.Fatalf("record = %+v", task.Record)
	}
	if task.Status != StatusEnded || task.Target == nil || task.Target.Kind != TargetSession {
		t.Fatalf("task = %+v", task)
	}
	if task.LastDelivery == nil || task.LastDelivery.MessageID != "d2810df8-cca9-4030-b27a-ab3b7f6cb0d6" {
		t.Fatalf("lastDelivery = %+v", task.LastDelivery)
	}
	if task.DeliveryHistory == nil || len(task.DeliveryHistory.Records) != 1 {
		t.Fatalf("history = %+v", task.DeliveryHistory)
	}
	if _, ok := ParseTime(task.CreatedAt); !ok {
		t.Fatalf("createdAt %q is not a stored timestamp", task.CreatedAt)
	}
	if err := store.Save(); err != nil {
		t.Fatalf("save: %v", err)
	}
	reopened, err := Open(dir)
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	round := reopened.All()[0]
	if round.Record.Prompt != task.Record.Prompt || round.Status != task.Status ||
		round.Target.SessionID != task.Target.SessionID {
		t.Fatalf("round trip = %+v", round)
	}
	// The written file keeps the unit envelope DSH expects.
	raw, err := os.ReadFile(filepath.Join(dir, FileName))
	if err != nil {
		t.Fatal(err)
	}
	var envelope struct {
		Unit struct {
			Name    string
			Version int
		}
		Global any
		Tables map[string]map[string]json.RawMessage
	}
	if err := json.Unmarshal(raw, &envelope); err != nil {
		t.Fatal(err)
	}
	if envelope.Unit.Name != "schedule" || envelope.Unit.Version != 2 {
		t.Fatalf("unit = %+v", envelope.Unit)
	}
	if envelope.Global != nil {
		t.Fatalf("global = %v, want null", envelope.Global)
	}
	if len(envelope.Tables["tasks"]) != 1 {
		t.Fatalf("tables = %+v", envelope.Tables)
	}
}

// TestStoreAcceptsVersionOne: a task created by an older build stays readable.
func TestStoreAcceptsVersionOne(t *testing.T) {
	dir := t.TempDir()
	body := `{"unit":{"name":"schedule","version":1},"global":null,"tables":{"tasks":{"t1":{` +
		`"record":{"id":"t1","kind":"at","title":"Once","prompt":"Ping","scheduledAt":"2099-01-01T00:00:00.000Z"},` +
		`"status":"inactive"}}}}`
	if err := os.WriteFile(filepath.Join(dir, FileName), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	store, err := Open(dir)
	if err != nil {
		t.Fatalf("open v1: %v", err)
	}
	task, ok := store.Get("t1")
	if !ok {
		t.Fatal("v1 task not read")
	}
	if task.Status != StatusEnded {
		t.Fatalf("status = %q, want ended", task.Status)
	}
}
