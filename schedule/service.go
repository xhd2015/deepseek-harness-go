package schedule

import (
	"fmt"
	"sort"
	"strings"
	"time"
)

// Management of scheduled tasks, DSH's Schedule service surface used by the four
// tools: create, list, view, edit. Storage and timing live in store.go and
// rrule.go; this file applies the rules the tools promise.

// Error codes DSH returns to the model.
const (
	CodeNotFound = "schedule_not_found"
	CodeConflict = "schedule_conflict"
	CodeInvalid  = "invalid_rule"
	CodeInput    = "schedule/input-invalid"
)

// Error is one rejected request.
type Error struct {
	Code    string
	Message string
}

func (e *Error) Error() string { return e.Message }

func newError(code, message string, args ...any) *Error {
	return &Error{Code: code, Message: fmt.Sprintf(message, args...)}
}

// TargetChoice is one tool-facing destination name.
type TargetChoice string

const (
	ChoiceThisSession TargetChoice = "this_session"
	ChoiceNewOnce     TargetChoice = "new_once"
	ChoiceNew         TargetChoice = "new"
)

// CreateRequest is one schedule_create call.
type CreateRequest struct {
	Title  string
	Prompt string
	RRULE  string
	Target TargetChoice
	Actor  string
	CWD    string
	Preset string
	Now    time.Time
}

// ListRequest is one schedule_list call.
type ListRequest struct {
	Active *bool
	Limit  int
	Offset int
}

// EditRequest is one schedule_edit call.
type EditRequest struct {
	ID                string
	Action            string
	Title             *string
	Prompt            *string
	RRULE             *string
	Target            *TargetChoice
	Active            *bool
	ExpectedUpdatedAt *string
	Now               time.Time
}

// Service manages one store.
type Service struct {
	store *Store
	newID func() string
}

// NewService wraps a store.
func NewService(store *Store) *Service {
	return &Service{store: store, newID: NewID}
}

// NewID generates a task id in DSH's spelling.
func NewID() string { return "schedule-" + randomUUID() }

// Store exposes the underlying unit.
func (s *Service) Store() *Store { return s.store }

// Create stores one task and returns it with its generated id.
func (s *Service) Create(req CreateRequest) (Task, error) {
	title := strings.TrimSpace(req.Title)
	if title == "" {
		return Task{}, newError(CodeInput, "title must be a non-empty string")
	}
	if len([]rune(title)) > 120 {
		return Task{}, newError(CodeInput, "title must be at most 120 characters")
	}
	prompt := strings.TrimSpace(req.Prompt)
	if prompt == "" {
		return Task{}, newError(CodeInput, "prompt must be a non-empty string")
	}
	rule, err := ParseRRULE(req.RRULE)
	if err != nil {
		return Task{}, newError(CodeInvalid, "%s", err.Error())
	}
	target, err := resolveTarget(req.Target, req.Actor, req.CWD, req.Preset, "")
	if err != nil {
		return Task{}, err
	}
	now := req.Now
	if now.IsZero() {
		now = time.Now().UTC()
	}
	scheduled, ok := rule.NextOccurrence(now.Add(-time.Second))
	if !ok {
		return Task{}, newError(CodeInvalid, "the rule has no future occurrence")
	}
	id := s.newID()
	if target.Kind == TargetNewOnce && target.SessionID == "" {
		target.SessionID = DefaultSessionID(id)
	}
	stamp := FormatTime(now)
	task := Task{
		Record: Record{
			ID: id, Kind: "rrule", Title: title, Prompt: prompt,
			RRULE: req.RRULE, At: FormatTime(scheduled),
		},
		Target:             &target,
		Status:             StatusActive,
		InvolvedSessionIDs: targetSessions(target),
		CreatedAt:          stamp,
		UpdatedAt:          stamp,
	}
	s.store.Put(task)
	if err := s.store.Save(); err != nil {
		return Task{}, err
	}
	return task, nil
}

func resolveTarget(choice TargetChoice, actor, cwd, preset, existing string) (Target, error) {
	switch choice {
	case ChoiceThisSession, "":
		if actor == "" {
			return Target{}, newError(CodeInput, "this_session requires a calling session")
		}
		return Target{Kind: TargetSession, SessionID: actor}, nil
	case ChoiceNewOnce:
		return Target{Kind: TargetNewOnce, Create: &CreateTarget{CWD: cwd, AgentPreset: preset}}, nil
	case ChoiceNew:
		return Target{Kind: TargetNew, Create: &CreateTarget{CWD: cwd, AgentPreset: preset}}, nil
	default:
		return Target{}, newError(CodeInput, "target must be this_session, new_once or new")
	}
}

func targetSessions(target Target) []string {
	switch target.Kind {
	case TargetSession:
		if target.SessionID != "" {
			return []string{target.SessionID}
		}
	case TargetNewOnce:
		if target.SessionID != "" {
			return []string{target.SessionID}
		}
	}
	return []string{}
}

// List returns one page: active tasks first by next occurrence, then paused and
// ended tasks newest first.
func (s *Service) List(req ListRequest) ([]Task, error) {
	limit := req.Limit
	if limit == 0 {
		limit = 100
	}
	if limit < 1 || limit > 500 {
		return nil, newError(CodeInput, "limit must be between 1 and 500")
	}
	if req.Offset < 0 {
		return nil, newError(CodeInput, "offset must be nonnegative")
	}
	tasks := make([]Task, 0)
	for _, task := range s.store.All() {
		if req.Active != nil {
			active := task.Status == StatusActive
			if active != *req.Active {
				continue
			}
		}
		tasks = append(tasks, task)
	}
	active := make([]Task, 0, len(tasks))
	rest := make([]Task, 0, len(tasks))
	for _, task := range tasks {
		if task.Status == StatusActive {
			active = append(active, task)
			continue
		}
		rest = append(rest, task)
	}
	sort.SliceStable(active, func(i, j int) bool { return active[i].Record.At < active[j].Record.At })
	sort.SliceStable(rest, func(i, j int) bool { return rest[i].UpdatedAt > rest[j].UpdatedAt })
	ordered := append(active, rest...)
	if req.Offset >= len(ordered) {
		return []Task{}, nil
	}
	ordered = ordered[req.Offset:]
	if len(ordered) > limit {
		ordered = ordered[:limit]
	}
	return ordered, nil
}

// View reads one task.
func (s *Service) View(id string) (Task, error) {
	task, ok := s.store.Get(id)
	if !ok {
		return Task{}, newError(CodeNotFound, "no task %q", id)
	}
	return task, nil
}

// Edit applies an update patch or removes the task.
func (s *Service) Edit(req EditRequest) (Task, error) {
	task, ok := s.store.Get(req.ID)
	if !ok {
		return Task{}, newError(CodeNotFound, "no task %q", req.ID)
	}
	if req.ExpectedUpdatedAt != nil && *req.ExpectedUpdatedAt != task.UpdatedAt {
		return Task{}, newError(CodeConflict, "task %q changed since it was read", req.ID)
	}
	switch req.Action {
	case "update":
	case "delete":
		if req.Title != nil || req.Prompt != nil || req.RRULE != nil || req.Target != nil || req.Active != nil {
			return Task{}, newError(CodeInput, "delete accepts no patch fields")
		}
		s.store.Delete(req.ID)
		if err := s.store.Save(); err != nil {
			return Task{}, err
		}
		return Task{}, nil
	default:
		return Task{}, newError(CodeInput, "action must be update or delete")
	}
	changed := false
	if req.Title != nil {
		title := strings.TrimSpace(*req.Title)
		if title == "" || len([]rune(title)) > 120 {
			return Task{}, newError(CodeInput, "title must be non-empty and at most 120 characters")
		}
		task.Record.Title = title
		changed = true
	}
	if req.Prompt != nil {
		prompt := strings.TrimSpace(*req.Prompt)
		if prompt == "" {
			return Task{}, newError(CodeInput, "prompt must be a non-empty string")
		}
		task.Record.Prompt = prompt
		changed = true
	}
	now := req.Now
	if now.IsZero() {
		now = time.Now().UTC()
	}
	if req.RRULE != nil {
		rule, err := ParseRRULE(*req.RRULE)
		if err != nil {
			return Task{}, newError(CodeInvalid, "%s", err.Error())
		}
		scheduled, ok := rule.NextOccurrence(now.Add(-time.Second))
		if !ok {
			return Task{}, newError(CodeInvalid, "the rule has no future occurrence")
		}
		task.Record.RRULE = *req.RRULE
		task.Record.At = FormatTime(scheduled)
		changed = true
	}
	if req.Target != nil {
		target, err := resolveTarget(*req.Target, "", "", "", "")
		if err != nil {
			return Task{}, err
		}
		if target.Kind == TargetNewOnce && target.SessionID == "" {
			target.SessionID = DefaultSessionID(task.Record.ID)
		}
		task.Target = &target
		task.InvolvedSessionIDs = targetSessions(target)
		changed = true
	}
	if req.Active != nil {
		if *req.Active {
			rule, err := ParseRRULE(task.Record.RRULE)
			if err != nil {
				return Task{}, newError(CodeInvalid, "%s", err.Error())
			}
			scheduled, ok := rule.NextOccurrence(now.Add(-time.Second))
			if !ok {
				return Task{}, newError(CodeInvalid, "resume needs a future occurrence; supply a new rrule")
			}
			task.Record.At = FormatTime(scheduled)
			task.Status = StatusActive
		} else {
			task.Status = StatusPaused
		}
		changed = true
	}
	if !changed {
		return Task{}, newError(CodeInput, "update needs at least one field")
	}
	task.UpdatedAt = FormatTime(now)
	s.store.Put(task)
	if err := s.store.Save(); err != nil {
		return Task{}, err
	}
	return task, nil
}

// Due lists active tasks whose occurrence is at or before now.
func (s *Service) Due(now time.Time) []Task {
	tasks := make([]Task, 0)
	for _, task := range s.store.All() {
		if task.Status != StatusActive {
			continue
		}
		at, ok := ParseTime(task.Record.At)
		if !ok || at.After(now) {
			continue
		}
		tasks = append(tasks, task)
	}
	sort.SliceStable(tasks, func(i, j int) bool { return tasks[i].Record.At < tasks[j].Record.At })
	return tasks
}

// RecordDelivery appends one receipt and advances the task.
func (s *Service) RecordDelivery(id string, record HistoryRecord, next *time.Time, ended bool) error {
	task, ok := s.store.Get(id)
	if !ok {
		return newError(CodeNotFound, "no task %q", id)
	}
	now := time.Now().UTC()
	receipt := Receipt{
		ScheduledAt: record.ScheduledAt, DeliveredAt: record.DeliveredAt,
		MessageID: record.MessageID, TargetSessionID: record.TargetSessionID,
	}
	task.LastDelivery = &receipt
	if task.DeliveryHistory == nil {
		task.DeliveryHistory = &DeliveryHistory{}
	}
	task.DeliveryHistory.Records = append(task.DeliveryHistory.Records, record)
	if len(task.DeliveryHistory.Records) > 200 {
		task.DeliveryHistory.Records = task.DeliveryHistory.Records[len(task.DeliveryHistory.Records)-200:]
		task.DeliveryHistory.EarlierRecordsPruned = true
	}
	task.UpdatedAt = FormatTime(now)
	if ended || next == nil {
		task.Status = StatusEnded
	} else {
		task.Record.At = FormatTime(*next)
	}
	s.store.Put(task)
	return s.store.Save()
}
