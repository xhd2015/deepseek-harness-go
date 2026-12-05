package agent

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/schedule"
)

func scheduleExecutor(t *testing.T) (*ToolExecutor, string) {
	t.Helper()
	executor, root := newToolTestExecutor(t)
	store, err := schedule.Open(filepath.Join(root, "storages"))
	if err != nil {
		t.Fatal(err)
	}
	executor.SetSchedule(schedule.NewService(store))
	return executor, root
}

func callSchedule(t *testing.T, executor *ToolExecutor, root, name string, args map[string]any) (string, bool) {
	t.Helper()
	return callTool(t, executor, ToolInvocation{SessionID: "session-test", Cwd: root}, name, args)
}

// TestScheduleToolsCreateListViewEdit drives the four tools end to end.
func TestScheduleToolsCreateListViewEdit(t *testing.T) {
	executor, root := scheduleExecutor(t)
	text, failed := callSchedule(t, executor, root, scheduleCreateToolName, map[string]any{
		"title": "Daily check", "prompt": "Check the deployment",
		"rrule": "DTSTART:20990101T090000Z\nRRULE:FREQ=DAILY", "target": "this_session",
	})
	if failed {
		t.Fatalf("create: %s", text)
	}
	var task map[string]any
	if err := json.Unmarshal([]byte(text), &task); err != nil {
		t.Fatalf("create output: %v (%s)", err, text)
	}
	id, _ := task["id"].(string)
	if id == "" || task["status"] != "active" {
		t.Fatalf("task = %v", task)
	}
	if task["scheduledAtLocal"] != "2099-01-01T09:00:00+00:00" {
		t.Fatalf("scheduledAtLocal = %v", task["scheduledAtLocal"])
	}

	listText, failed := callSchedule(t, executor, root, scheduleListToolName, map[string]any{})
	if failed {
		t.Fatalf("list: %s", listText)
	}
	var page struct{ Tasks []map[string]any }
	if err := json.Unmarshal([]byte(listText), &page); err != nil || len(page.Tasks) != 1 {
		t.Fatalf("list = %s (%v)", listText, err)
	}

	viewText, failed := callSchedule(t, executor, root, scheduleViewToolName, map[string]any{"id": id})
	if failed || !strings.Contains(viewText, id) {
		t.Fatalf("view = %s", viewText)
	}
	missing, failed := callSchedule(t, executor, root, scheduleViewToolName, map[string]any{"id": "nope"})
	if !failed || !strings.Contains(missing, schedule.CodeNotFound) {
		t.Fatalf("missing view = %s failed=%v", missing, failed)
	}

	editText, failed := callSchedule(t, executor, root, scheduleEditToolName, map[string]any{
		"id": id, "action": "update", "title": "Renamed",
	})
	if failed || !strings.Contains(editText, "Renamed") {
		t.Fatalf("edit = %s", editText)
	}
	deleteText, failed := callSchedule(t, executor, root, scheduleEditToolName, map[string]any{"id": id, "action": "delete"})
	if failed || !strings.Contains(deleteText, `"deleted":true`) {
		t.Fatalf("delete = %s", deleteText)
	}
}

// TestScheduleToolsConflictAndValidation: a stale revision conflicts, and an
// invalid rule is refused.
func TestScheduleToolsConflictAndValidation(t *testing.T) {
	executor, root := scheduleExecutor(t)
	text, _ := callSchedule(t, executor, root, scheduleCreateToolName, map[string]any{
		"title": "Task", "prompt": "P", "rrule": "DTSTART:20990101T090000Z\nRRULE:FREQ=DAILY", "target": "this_session",
	})
	var task map[string]any
	_ = json.Unmarshal([]byte(text), &task)
	id, _ := task["id"].(string)
	conflict, failed := callSchedule(t, executor, root, scheduleEditToolName, map[string]any{
		"id": id, "action": "update", "title": "X", "expectedUpdatedAt": "1999-01-01T00:00:00.000Z",
	})
	if !failed || !strings.Contains(conflict, schedule.CodeConflict) {
		t.Fatalf("conflict = %s failed=%v", conflict, failed)
	}
	invalid, failed := callSchedule(t, executor, root, scheduleCreateToolName, map[string]any{
		"title": "Bad", "prompt": "P", "rrule": "RRULE:FREQ=DAILY", "target": "this_session",
	})
	if !failed || !strings.Contains(invalid, "DTSTART") {
		t.Fatalf("invalid = %s failed=%v", invalid, failed)
	}
}

// TestScheduleToolsRequireTheService: without a service the four tools are not
// offered and a direct call fails closed.
func TestScheduleToolsRequireTheService(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	for _, tool := range executor.Definitions() {
		if strings.HasPrefix(tool.Name, "schedule_") {
			t.Fatalf("%s offered without a service", tool.Name)
		}
	}
	if _, failed := callSchedule(t, executor, root, scheduleListToolName, map[string]any{}); !failed {
		t.Fatal("schedule_list succeeded without a service")
	}
}
