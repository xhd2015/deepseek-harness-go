package schedule

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func newTestService(t *testing.T) *Service {
	t.Helper()
	dir := t.TempDir()
	store, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	return NewService(store)
}

var testNow = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

func createDaily(t *testing.T, service *Service, title string) Task {
	t.Helper()
	task, err := service.Create(CreateRequest{
		Title: title, Prompt: "do it", RRULE: "DTSTART:20260101T090000Z\nRRULE:FREQ=DAILY",
		Target: ChoiceThisSession, Actor: "session-actor", Now: testNow,
	})
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	return task
}

// TestScheduleCreateStoresAFutureOccurrence: the task lands with an id, an
// active status, and the next occurrence computed from the rule.
func TestScheduleCreateStoresAFutureOccurrence(t *testing.T) {
	service := newTestService(t)
	task := createDaily(t, service, "Daily")
	if task.Record.ID == "" || task.Status != StatusActive {
		t.Fatalf("task = %+v", task)
	}
	if task.Record.At != "2026-01-01T09:00:00.000Z" {
		t.Fatalf("scheduledAt = %q", task.Record.At)
	}
	if task.Target == nil || task.Target.Kind != TargetSession || task.Target.SessionID != "session-actor" {
		t.Fatalf("target = %+v", task.Target)
	}
}

// TestScheduleCreateValidates: title length, empty prompt, invalid rule, and an
// unknown target are refused with the tool's codes.
func TestScheduleCreateValidates(t *testing.T) {
	service := newTestService(t)
	long := ""
	for len([]rune(long)) <= 121 {
		long += "x"
	}
	cases := []CreateRequest{
		{Title: long, Prompt: "p", RRULE: "DTSTART:20260101T090000Z\nRRULE:FREQ=DAILY", Target: ChoiceThisSession, Actor: "s"},
		{Title: "t", Prompt: " ", RRULE: "DTSTART:20260101T090000Z\nRRULE:FREQ=DAILY", Target: ChoiceThisSession, Actor: "s"},
		{Title: "t", Prompt: "p", RRULE: "RRULE:FREQ=DAILY", Target: ChoiceThisSession, Actor: "s"},
		{Title: "t", Prompt: "p", RRULE: "DTSTART:20260101T090000Z\nRRULE:FREQ=DAILY", Target: "bogus", Actor: "s"},
	}
	for index, req := range cases {
		if _, err := service.Create(req); err == nil {
			t.Fatalf("case %d accepted", index)
		}
	}
}

// TestScheduleListOrdersAndPaginates: active tasks come first by next
// occurrence, then paused and ended tasks newest first.
func TestScheduleListOrdersAndPaginates(t *testing.T) {
	service := newTestService(t)
	first := createDaily(t, service, "First")
	second := createDaily(t, service, "Second")
	// Pause the first task so it moves behind the active one.
	inactive := false
	if _, err := service.Edit(EditRequest{ID: first.Record.ID, Action: "update", Active: &inactive, Now: testNow}); err != nil {
		t.Fatal(err)
	}
	page, err := service.List(ListRequest{})
	if err != nil {
		t.Fatal(err)
	}
	if len(page) != 2 || page[0].Record.ID != second.Record.ID {
		t.Fatalf("page = %+v", page)
	}
	activeOnly := true
	activePage, err := service.List(ListRequest{Active: &activeOnly})
	if err != nil {
		t.Fatal(err)
	}
	if len(activePage) != 1 || activePage[0].Record.ID != second.Record.ID {
		t.Fatalf("active page = %+v", activePage)
	}
	if _, err := service.List(ListRequest{Limit: 501}); err == nil {
		t.Fatal("limit above 500 accepted")
	}
}

// TestScheduleViewAndEdit: view finds tasks by id, an unknown id is a coded
// error, updates and deletes apply, and a stale revision conflicts.
func TestScheduleViewAndEdit(t *testing.T) {
	service := newTestService(t)
	task := createDaily(t, service, "Task")
	if _, err := service.View(task.Record.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := service.View("missing"); err == nil {
		t.Fatal("unknown id accepted")
	} else if scheduleErr, ok := err.(*Error); !ok || scheduleErr.Code != CodeNotFound {
		t.Fatalf("err = %v", err)
	}
	title := "Renamed"
	updated, err := service.Edit(EditRequest{ID: task.Record.ID, Action: "update", Title: &title, Now: testNow})
	if err != nil {
		t.Fatal(err)
	}
	if updated.Record.Title != "Renamed" {
		t.Fatalf("title = %q", updated.Record.Title)
	}
	// A stale revision is a conflict and changes nothing.
	stale := "1999-01-01T00:00:00.000Z"
	if _, err := service.Edit(EditRequest{ID: task.Record.ID, Action: "update", Title: &title, ExpectedUpdatedAt: &stale, Now: testNow}); err == nil {
		t.Fatal("stale revision accepted")
	}
	// Deleting with a patch field is an input error; a plain delete removes it.
	if _, err := service.Edit(EditRequest{ID: task.Record.ID, Action: "delete", Title: &title}); err == nil {
		t.Fatal("delete with a patch accepted")
	}
	if _, err := service.Edit(EditRequest{ID: task.Record.ID, Action: "delete"}); err != nil {
		t.Fatal(err)
	}
	if _, err := service.View(task.Record.ID); err == nil {
		t.Fatal("deleted task still found")
	}
}

// TestSchedulePauseAndResume: resume needs a future occurrence.
func TestSchedulePauseAndResume(t *testing.T) {
	service := newTestService(t)
	task := createDaily(t, service, "Pausable")
	paused, err := service.Edit(EditRequest{ID: task.Record.ID, Action: "update", Active: boolPtr(false), Now: testNow})
	if err != nil || paused.Status != StatusPaused {
		t.Fatalf("pause = %+v err=%v", paused, err)
	}
	resumed, err := service.Edit(EditRequest{ID: task.Record.ID, Action: "update", Active: boolPtr(true), Now: testNow})
	if err != nil || resumed.Status != StatusActive || resumed.Record.At == "" {
		t.Fatalf("resume = %+v err=%v", resumed, err)
	}
	// A one-shot that already ran has no future occurrence to resume to.
	exhausted := createDaily(t, service, "Exhausted")
	stored, _ := service.View(exhausted.Record.ID)
	stored.Record.RRULE = "DTSTART:20260101T090000Z\nRRULE:FREQ=DAILY;COUNT=1"
	stored.Record.At = "2026-01-01T09:00:00.000Z"
	stored.Status = StatusEnded
	service.Store().Put(stored)
	if _, err := service.Edit(EditRequest{ID: exhausted.Record.ID, Action: "update", Active: boolPtr(true), Now: testNow.Add(48 * time.Hour)}); err == nil {
		t.Fatal("resume without a future occurrence accepted")
	}
}

// TestScheduleDueAndDelivery: a due task is listed once, and a delivery receipt
// advances it to the next occurrence.
func TestScheduleDueAndDelivery(t *testing.T) {
	service := newTestService(t)
	task := createDaily(t, service, "Due")
	due := service.Due(testNow.Add(10 * time.Hour))
	if len(due) != 1 || due[0].Record.ID != task.Record.ID {
		t.Fatalf("due = %+v", due)
	}
	if got := service.Due(testNow.Add(-time.Hour)); len(got) != 0 {
		t.Fatalf("early due = %+v", got)
	}
	receipt := HistoryRecord{
		ScheduledAt: task.Record.At, DeliveredAt: FormatTime(testNow),
		MessageID: "m1", TargetSessionID: "session-actor", Prompt: "do it",
	}
	next := testNow.Add(24 * time.Hour)
	if err := service.RecordDelivery(task.Record.ID, receipt, &next, false); err != nil {
		t.Fatal(err)
	}
	after, err := service.View(task.Record.ID)
	if err != nil {
		t.Fatal(err)
	}
	if after.Record.At != FormatTime(next) || after.LastDelivery == nil || after.LastDelivery.MessageID != "m1" {
		t.Fatalf("after = %+v", after)
	}
	if len(after.DeliveryHistory.Records) != 1 {
		t.Fatalf("history = %+v", after.DeliveryHistory)
	}
}

// TestStoreFileIsWrittenOnCreate: the unit file exists after a create, so a
// DSH reader can open what this service wrote.
func TestStoreFileIsWrittenOnCreate(t *testing.T) {
	service := newTestService(t)
	createDaily(t, service, "Persisted")
	path := service.Store().Path()
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("unit file: %v", err)
	}
	if filepath.Base(path) != FileName {
		t.Fatalf("path = %s", path)
	}
}

func boolPtr(value bool) *bool { return &value }
