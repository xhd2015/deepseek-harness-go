package schedule

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"time"
)

// Scheduled tasks, stored the way DSH stores them.
//
// The file is <home>/storages/schedule.json and holds one versioned unit:
//
//	{"unit":{"name":"schedule","version":2},"global":null,
//	 "tables":{"tasks":{<id>:{record,target,status,involvedSessionIds,...}}}}
//
// Timestamps are ISO-8601 UTC strings with milliseconds (2026-12-02T05:28:51.537Z),
// not epoch numbers, and every field this backend writes is one DSH reads. The
// decoder also accepts version 1 rows, because a task created by an older build
// stays valid until it is rewritten.

const (
	// UnitName is the storage unit's name inside the storages directory.
	UnitName = "schedule"
	// FileName is the unit file.
	FileName = "schedule.json"
	// CurrentVersion is the layout this backend writes.
	CurrentVersion = 2
)

// TargetKind is how a delivery picks its conversation.
type TargetKind string

const (
	TargetSession TargetKind = "session"
	TargetNewOnce TargetKind = "new_once"
	TargetNew     TargetKind = "new"
)

// CreateTarget is the optional creation input for a creating target.
type CreateTarget struct {
	CWD         string `json:"cwd,omitempty"`
	AgentPreset string `json:"agentPreset,omitempty"`
}

// Target names the conversation each delivery goes to.
type Target struct {
	Kind      TargetKind    `json:"kind"`
	SessionID string        `json:"sessionId,omitempty"`
	Create    *CreateTarget `json:"create,omitempty"`
}

// Status is a task's lifecycle.
type Status string

const (
	StatusActive Status = "active"
	StatusPaused Status = "paused"
	StatusEnded  Status = "ended"
)

// Record is one timing kind plus the task's text.
type Record struct {
	ID      string `json:"id"`
	Kind    string `json:"kind"`
	Title   string `json:"title"`
	Prompt  string `json:"prompt"`
	RRULE   string `json:"rrule,omitempty"`
	At      string `json:"scheduledAt"`
	Expr    string `json:"expression,omitempty"`
	Zone    string `json:"timeZone,omitempty"`
	After   int    `json:"afterSeconds,omitempty"`
	Every   int    `json:"everySeconds,omitempty"`
	Clock   string `json:"time,omitempty"`
	Weekday []int  `json:"weekdays,omitempty"`
}

// Receipt is one delivery receipt. The newest receipt is stored as
// lastDelivery, whose schema is strict: it carries no prompt.
type Receipt struct {
	ScheduledAt     string `json:"scheduledAt"`
	DeliveredAt     string `json:"deliveredAt"`
	MessageID       string `json:"messageId"`
	TargetSessionID string `json:"targetSessionId"`
}

// HistoryRecord is one receipt in deliveryHistory, which also keeps the
// instruction that was delivered.
type HistoryRecord struct {
	ScheduledAt     string `json:"scheduledAt"`
	DeliveredAt     string `json:"deliveredAt"`
	MessageID       string `json:"messageId"`
	TargetSessionID string `json:"targetSessionId"`
	Prompt          string `json:"prompt"`
}

// DeliveryHistory is the retained receipt list. Both availability flags are
// required booleans: DSH's decoder rejects a history that omits
// earlierRecordsUnavailable, so they are written even when false.
type DeliveryHistory struct {
	Records                   []HistoryRecord `json:"records"`
	EarlierRecordsUnavailable bool            `json:"earlierRecordsUnavailable"`
	EarlierRecordsPruned      bool            `json:"earlierRecordsPruned"`
}

// PendingDelivery reserves a per-delivery Session before it is created.
type PendingDelivery struct {
	TargetSessionID string `json:"targetSessionId"`
}

// Task is one stored task.
type Task struct {
	Record             Record           `json:"record"`
	Target             *Target          `json:"target,omitempty"`
	Status             Status           `json:"status,omitempty"`
	InvolvedSessionIDs []string         `json:"involvedSessionIds,omitempty"`
	CreatedAt          string           `json:"createdAt,omitempty"`
	UpdatedAt          string           `json:"updatedAt,omitempty"`
	LastDelivery       *Receipt         `json:"lastDelivery,omitempty"`
	DeliveryHistory    *DeliveryHistory `json:"deliveryHistory,omitempty"`
	PendingDelivery    *PendingDelivery `json:"pendingDelivery,omitempty"`
}

// storeEnvelope is the file's top level.
type storeEnvelope struct {
	Unit   unitMeta                   `json:"unit"`
	Global any                        `json:"global"`
	Tables map[string]map[string]Task `json:"tables"`
}

type unitMeta struct {
	Name    string `json:"name"`
	Version int    `json:"version"`
}

// Store is one schedule unit on disk.
type Store struct {
	path  string
	tasks map[string]Task
}

// Open loads (or starts) the schedule unit under a storages directory.
func Open(storagesDir string) (*Store, error) {
	store := &Store{path: filepath.Join(storagesDir, FileName), tasks: map[string]Task{}}
	raw, err := os.ReadFile(store.path)
	if err != nil {
		if os.IsNotExist(err) {
			return store, nil
		}
		return nil, err
	}
	var envelope storeEnvelope
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return nil, fmt.Errorf("schedule: read %s: %w", store.path, err)
	}
	if envelope.Unit.Name != "" && envelope.Unit.Name != UnitName {
		return nil, fmt.Errorf("schedule: %s holds unit %q", store.path, envelope.Unit.Name)
	}
	if envelope.Unit.Version > CurrentVersion {
		return nil, fmt.Errorf("schedule: %s is version %d; this build writes %d", store.path, envelope.Unit.Version, CurrentVersion)
	}
	for id, task := range envelope.Tables["tasks"] {
		if task.Record.ID == "" {
			task.Record.ID = id
		}
		if task.Status == "" {
			task.Status = StatusActive
		}
		if task.Status == "inactive" {
			task.Status = StatusEnded
		}
		store.tasks[id] = task
	}
	return store, nil
}

// Path is the unit file.
func (s *Store) Path() string { return s.path }

// All returns every task, ordered by id for a stable read.
func (s *Store) All() []Task {
	ids := make([]string, 0, len(s.tasks))
	for id := range s.tasks {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	tasks := make([]Task, 0, len(ids))
	for _, id := range ids {
		tasks = append(tasks, s.tasks[id])
	}
	return tasks
}

// Get reads one task.
func (s *Store) Get(id string) (Task, bool) {
	task, ok := s.tasks[id]
	return task, ok
}

// Put writes one task into the in-memory unit.
func (s *Store) Put(task Task) {
	if task.Status == "" {
		task.Status = StatusActive
	}
	s.tasks[task.Record.ID] = task
}

// Delete removes one task.
func (s *Store) Delete(id string) { delete(s.tasks, id) }

// Save writes the unit back, atomically.
func (s *Store) Save() error {
	envelope := storeEnvelope{
		Unit:   unitMeta{Name: UnitName, Version: CurrentVersion},
		Global: nil,
		Tables: map[string]map[string]Task{"tasks": s.tasks},
	}
	encoded, err := json.MarshalIndent(envelope, "", "  ")
	if err != nil {
		return err
	}
	encoded = append(encoded, '\n')
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return err
	}
	temp := s.path + ".tmp"
	if err := os.WriteFile(temp, encoded, 0o644); err != nil {
		return err
	}
	return os.Rename(temp, s.path)
}

// LocalScheduledAt renders the committed occurrence in the rule's own zone, the
// way DSH's scheduledAtLocal does: zoned ISO-8601 to the second, with the offset
// and without a zone name.
func (t Task) LocalScheduledAt() string {
	instant, ok := ParseTime(t.Record.At)
	if !ok {
		return ""
	}
	loc := time.UTC
	if t.Record.Kind == "rrule" {
		if rule, err := ParseRRULE(t.Record.RRULE); err == nil {
			loc = rule.Loc
		}
	} else if t.Record.Zone != "" {
		if loaded, err := time.LoadLocation(t.Record.Zone); err == nil {
			loc = loaded
		}
	}
	return instant.In(loc).Format("2006-01-02T15:04:05-07:00")
}

// FormatTime renders one instant in the stored format.
func FormatTime(instant time.Time) string {
	return instant.UTC().Format("2006-01-02T15:04:05.000Z")
}

// ParseTime reads the stored format, tolerating a missing millisecond part.
func ParseTime(value string) (time.Time, bool) {
	if value == "" {
		return time.Time{}, false
	}
	for _, layout := range []string{"2006-01-02T15:04:05.000Z", time.RFC3339} {
		if instant, err := time.Parse(layout, value); err == nil {
			return instant.UTC(), true
		}
	}
	return time.Time{}, false
}

// DefaultSessionID is the reserved destination for an undelivered new_once task.
func DefaultSessionID(taskID string) string {
	sum := sha256Hex(taskID)
	return "session-schedule-" + sum
}

// randomUUID returns a version-4 UUID string.
func randomUUID() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		// A failed read leaves a deterministic value; the caller still gets an id.
		for i := range b {
			b[i] = byte(i)
		}
	}
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

func sha256Hex(value string) string {
	sum := sha256.Sum256([]byte(value))
	return hex.EncodeToString(sum[:])
}
