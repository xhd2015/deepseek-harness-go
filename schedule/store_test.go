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
	// scheduledAtLocal is the occurrence in the rule's own zone, to the second.
	if got := task.LocalScheduledAt(); got != "2026-12-02T16:30:00+08:00" {
		t.Fatalf("scheduledAtLocal = %q", got)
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

// fieldSets reports the JSON keys present at one level of a decoded task.
func fieldSets(t *testing.T, raw []byte) map[string]map[string]bool {
	t.Helper()
	var envelope struct {
		Tables map[string]map[string]map[string]json.RawMessage
	}
	if err := json.Unmarshal(raw, &envelope); err != nil {
		t.Fatal(err)
	}
	out := map[string]map[string]bool{}
	for id, task := range envelope.Tables["tasks"] {
		keys := map[string]bool{}
		for key := range task {
			keys[key] = true
		}
		out[id] = keys
	}
	return out
}

// TestRealStoreRoundTrip proves interoperability on DSH's own file: after this
// backend writes it back, every task keeps the keys DSH's decoder requires, and
// lastDelivery stays a receipt without a prompt.
func TestRealStoreRoundTrip(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home directory")
	}
	real := filepath.Join(home, ".dsh", "storages", FileName)
	original, err := os.ReadFile(real)
	if err != nil {
		t.Skipf("no DSH schedule file: %v", err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, FileName), original, 0o644); err != nil {
		t.Fatal(err)
	}
	store, err := Open(dir)
	if err != nil {
		t.Fatalf("open real file: %v", err)
	}
	tasks := store.All()
	if len(tasks) == 0 {
		t.Skip("the DSH schedule file has no tasks")
	}
	for _, task := range tasks {
		if task.DeliveryHistory == nil {
			t.Fatalf("%s: no deliveryHistory", task.Record.ID)
		}
	}
	// Rewrite through this backend, which re-serializes every task.
	if err := store.Save(); err != nil {
		t.Fatal(err)
	}
	written, err := os.ReadFile(filepath.Join(dir, FileName))
	if err != nil {
		t.Fatal(err)
	}
	var parsed struct {
		Tables map[string]map[string]map[string]json.RawMessage
	}
	if err := json.Unmarshal(written, &parsed); err != nil {
		t.Fatal(err)
	}
	for id, task := range parsed.Tables["tasks"] {
		if _, ok := task["deliveryHistory"]; !ok {
			t.Fatalf("%s: deliveryHistory missing", id)
		}
		var history map[string]json.RawMessage
		if err := json.Unmarshal(task["deliveryHistory"], &history); err != nil {
			t.Fatal(err)
		}
		for _, key := range []string{"records", "earlierRecordsUnavailable", "earlierRecordsPruned"} {
			if _, ok := history[key]; !ok {
				t.Fatalf("%s: deliveryHistory.%s missing", id, key)
			}
		}
		if last, ok := task["lastDelivery"]; ok {
			var receipt map[string]json.RawMessage
			if err := json.Unmarshal(last, &receipt); err != nil {
				t.Fatal(err)
			}
			if _, bad := receipt["prompt"]; bad {
				t.Fatalf("%s: lastDelivery carries a prompt, which DSH's strict receipt rejects", id)
			}
			for _, key := range []string{"scheduledAt", "deliveredAt", "messageId", "targetSessionId"} {
				if _, ok := receipt[key]; !ok {
					t.Fatalf("%s: lastDelivery.%s missing", id, key)
				}
			}
		}
	}
}
