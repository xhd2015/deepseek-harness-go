package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/schedule"
)

// The four schedule tools, DSH's tool-schedule package.
//
// schedule_create / list / view / edit act on the Host's schedule service; this
// backend keeps the same four calls and the same field names, so a model that
// learned one tool sees the other unchanged.

const (
	scheduleCreateToolName = "schedule_create"
	scheduleListToolName   = "schedule_list"
	scheduleViewToolName   = "schedule_view"
	scheduleEditToolName   = "schedule_edit"
)

const scheduleGuidance = "Only create or modify scheduled tasks at the user's explicit request; " +
	"prior explicit authorization for the running scheduled task remains valid."

func scheduleDefinitions() []llm.ToolDef {
	return []llm.ToolDef{
		{
			Name: scheduleCreateToolName,
			Description: "Create one scheduled task: an instruction the Host delivers at each occurrence of a recurrence rule. " +
				"`title` names the action and object; `prompt` is the instruction delivered each time; `rrule` is one DTSTART line " +
				"and one RRULE line (RFC 5545 subset); `target` selects the conversation: this_session, new_once or new.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"title":  map[string]any{"type": "string", "description": "Task name: the action plus object, at most 120 characters."},
					"prompt": map[string]any{"type": "string", "description": "The instruction delivered at each occurrence."},
					"rrule":  map[string]any{"type": "string", "description": "One DTSTART line and one RRULE line, for example \"DTSTART;TZID=Asia/Shanghai:20261201T0800\\nRRULE:FREQ=DAILY\"."},
					"target": map[string]any{"type": "string", "enum": []any{"this_session", "new_once", "new"},
						"description": "Delivery destination: this_session delivers to the calling session, new_once creates one session at the first delivery and reuses it, new creates a session for every delivery."},
				},
				"required":             []any{"title", "prompt", "rrule", "target"},
				"additionalProperties": false,
			},
		},
		{
			Name: scheduleListToolName,
			Description: "List one page of every Host task, including tasks other sessions created. " +
				"Active tasks come first by next occurrence, then paused and ended tasks, newest first.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"active": map[string]any{"type": "boolean", "description": "true keeps only active tasks, false only paused and ended tasks."},
					"limit":  map[string]any{"type": "integer", "minimum": 1, "maximum": 500, "description": "Page size, 1 through 500; defaults to 100."},
					"offset": map[string]any{"type": "integer", "minimum": 0, "description": "Number of tasks to skip."},
				},
				"additionalProperties": false,
			},
		},
		{
			Name:        scheduleViewToolName,
			Description: "Read one task by id.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"id": map[string]any{"type": "string", "description": "Task id."},
				},
				"required":             []any{"id"},
				"additionalProperties": false,
			},
		},
		{
			Name: scheduleEditToolName,
			Description: "Update, pause, resume or delete one task. An update changes at least one field; " +
				"`active: false` pauses and `active: true` resumes. With `expectedUpdatedAt`, a task that changed after that read returns schedule_conflict and changes nothing.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"id":                map[string]any{"type": "string", "description": "Task id."},
					"action":            map[string]any{"type": "string", "enum": []any{"update", "delete"}, "description": "update changes fields; delete removes the task and accepts no patch field."},
					"title":             map[string]any{"type": "string", "description": "New task name, at most 120 characters."},
					"prompt":            map[string]any{"type": "string", "description": "New instruction."},
					"rrule":             map[string]any{"type": "string", "description": "New recurrence rule."},
					"target":            map[string]any{"type": "string", "enum": []any{"this_session", "new_once", "new"}, "description": "New delivery destination."},
					"active":            map[string]any{"type": "boolean", "description": "false pauses the task, true resumes it."},
					"expectedUpdatedAt": map[string]any{"type": "string", "description": "The updatedAt value from the read this change is based on."},
				},
				"required":             []any{"id", "action"},
				"additionalProperties": false,
			},
		},
	}
}

// SetSchedule installs the schedule service the tools act on.
func (e *ToolExecutor) SetSchedule(service *schedule.Service) {
	if e == nil {
		return
	}
	e.schedule = service
}

func (e *ToolExecutor) scheduleCreate(ctx context.Context, inv ToolInvocation, args map[string]any) (string, ToolOutcome) {
	service, failure := e.requireSchedule()
	if failure != "" {
		return failure, ToolOutcome{IsError: true}
	}
	title, _ := stringArg(args, "title")
	prompt, _ := stringArg(args, "prompt")
	rrule, _ := stringArg(args, "rrule")
	target, _ := stringArg(args, "target")
	task, err := service.Create(schedule.CreateRequest{
		Title: title, Prompt: prompt, RRULE: rrule, Target: schedule.TargetChoice(target),
		Actor: inv.SessionID, CWD: inv.Cwd, Now: time.Now().UTC(),
	})
	if err != nil {
		return err.Error(), ToolOutcome{IsError: true}
	}
	return encodeScheduleTask(task), ToolOutcome{}
}

func (e *ToolExecutor) scheduleList(args map[string]any) (string, ToolOutcome) {
	service, failure := e.requireSchedule()
	if failure != "" {
		return failure, ToolOutcome{IsError: true}
	}
	request := schedule.ListRequest{}
	if value, ok := boolArgStrict(args, "active"); ok {
		request.Active = &value
	}
	if value, ok := intArg(args, "limit"); ok {
		request.Limit = value
	}
	if value, ok := intArg(args, "offset"); ok {
		request.Offset = value
	}
	tasks, err := service.List(request)
	if err != nil {
		return err.Error(), ToolOutcome{IsError: true}
	}
	items := make([]any, 0, len(tasks))
	for _, task := range tasks {
		items = append(items, scheduleTaskValue(task))
	}
	encoded, _ := json.Marshal(map[string]any{"tasks": items})
	return string(encoded), ToolOutcome{}
}

func (e *ToolExecutor) scheduleView(args map[string]any) (string, ToolOutcome) {
	service, failure := e.requireSchedule()
	if failure != "" {
		return failure, ToolOutcome{IsError: true}
	}
	id, _ := stringArg(args, "id")
	task, err := service.View(id)
	if err != nil {
		return scheduleErrorText(id, err), ToolOutcome{IsError: true}
	}
	return encodeScheduleTask(task), ToolOutcome{}
}

func (e *ToolExecutor) scheduleEdit(args map[string]any) (string, ToolOutcome) {
	service, failure := e.requireSchedule()
	if failure != "" {
		return failure, ToolOutcome{IsError: true}
	}
	id, _ := stringArg(args, "id")
	action, _ := stringArg(args, "action")
	request := schedule.EditRequest{ID: id, Action: action, Now: time.Now().UTC()}
	if value, ok := stringArg(args, "title"); ok {
		request.Title = &value
	}
	if value, ok := stringArg(args, "prompt"); ok {
		request.Prompt = &value
	}
	if value, ok := stringArg(args, "rrule"); ok {
		request.RRULE = &value
	}
	if value, ok := stringArg(args, "target"); ok {
		choice := schedule.TargetChoice(value)
		request.Target = &choice
	}
	if value, ok := boolArgStrict(args, "active"); ok {
		request.Active = &value
	}
	if value, ok := stringArg(args, "expectedUpdatedAt"); ok {
		request.ExpectedUpdatedAt = &value
	}
	task, err := service.Edit(request)
	if err != nil {
		return scheduleErrorText(id, err), ToolOutcome{IsError: true}
	}
	if action == "delete" {
		encoded, _ := json.Marshal(map[string]any{"id": id, "deleted": true})
		return string(encoded), ToolOutcome{}
	}
	return encodeScheduleTask(task), ToolOutcome{}
}

func (e *ToolExecutor) requireSchedule() (*schedule.Service, string) {
	if e == nil || e.schedule == nil {
		return nil, "schedule is not configured in this composition"
	}
	return e.schedule, ""
}

// scheduleErrorText returns DSH's structured not-found result and plain text for
// the other codes.
func scheduleErrorText(id string, err error) string {
	var scheduleErr *schedule.Error
	if errorsAs(err, &scheduleErr) {
		encoded, _ := json.Marshal(map[string]any{
			"id": id, "code": scheduleErr.Code, "message": scheduleErr.Message,
		})
		return string(encoded)
	}
	return err.Error()
}

func encodeScheduleTask(task schedule.Task) string {
	encoded, _ := json.Marshal(scheduleTaskValue(task))
	return string(encoded)
}

// scheduleTaskValue is one task's tool-facing shape.
func scheduleTaskValue(task schedule.Task) map[string]any {
	value := map[string]any{
		"id":               task.Record.ID,
		"kind":             task.Record.Kind,
		"title":            task.Record.Title,
		"prompt":           task.Record.Prompt,
		"rrule":            task.Record.RRULE,
		"scheduledAt":      task.Record.At,
		"scheduledAtLocal": task.LocalScheduledAt(),
		"status":           string(task.Status),
		"updatedAt":        task.UpdatedAt,
	}
	if task.Target != nil {
		target := map[string]any{"kind": string(task.Target.Kind)}
		if task.Target.SessionID != "" {
			target["sessionId"] = task.Target.SessionID
		}
		value["target"] = target
	}
	if task.LastDelivery != nil {
		value["lastDelivery"] = map[string]any{
			"scheduledAt": task.LastDelivery.ScheduledAt, "deliveredAt": task.LastDelivery.DeliveredAt,
			"messageId": task.LastDelivery.MessageID, "targetSessionId": task.LastDelivery.TargetSessionID,
		}
	}
	return value
}

// intArg reads an integer argument, accepting the JSON number Go decodes.
func intArg(args map[string]any, name string) (int, bool) {
	value, ok := args[name]
	if !ok {
		return 0, false
	}
	switch typed := value.(type) {
	case float64:
		return int(typed), true
	case int:
		return typed, true
	default:
		return 0, false
	}
}

// boolArgStrict reports presence, so `active: false` is not mistaken for absent.
func boolArgStrict(args map[string]any, name string) (bool, bool) {
	value, ok := args[name]
	if !ok {
		return false, false
	}
	typed, ok := value.(bool)
	if !ok {
		return false, false
	}
	return typed, true
}

// errorsAs is errors.As without importing errors for one call site.
func errorsAs(err error, target **schedule.Error) bool {
	for err != nil {
		if typed, ok := err.(*schedule.Error); ok {
			*target = typed
			return true
		}
		type unwrapper interface{ Unwrap() error }
		unwrapped, ok := err.(unwrapper)
		if !ok {
			return false
		}
		err = unwrapped.Unwrap()
	}
	return false
}

var _ = strings.TrimSpace
var _ = fmt.Sprintf
