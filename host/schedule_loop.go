package host

import (
	"context"
	"errors"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/schedule"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// Delivery loop for scheduled tasks.
//
// A task delivers its prompt to a conversation at each occurrence: the calling
// session for `session`/`this_session`, one reserved session for `new_once`, or a
// fresh session per delivery for `new`. The Host must be running to deliver; after
// a restart only the latest missed occurrence is delivered, because the loop
// advances the committed occurrence to the next future one after each delivery.

const scheduleTick = 20 * time.Second

var (
	errSessionMissing  = errors.New("the target session does not exist")
	errDeliveryRefused = errors.New("the target session refused the prompt")
)

// runScheduleLoop delivers due tasks until done closes.
func runScheduleLoop(ctx context.Context, runner *agent.Runner, store *session.Store, service *schedule.Service, logf func(string, ...any)) {
	ticker := time.NewTicker(scheduleTick)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			deliverDue(runner, store, service, logf)
		}
	}
}

// deliverDue delivers each task whose committed occurrence has passed.
func deliverDue(runner *agent.Runner, store *session.Store, service *schedule.Service, logf func(string, ...any)) {
	now := time.Now().UTC()
	for _, task := range service.Due(now) {
		if err := deliverTask(runner, store, service, task, now); err != nil {
			logf("schedule %s: %v", task.Record.ID, err)
		}
	}
}

func deliverTask(runner *agent.Runner, store *session.Store, service *schedule.Service, task schedule.Task, now time.Time) error {
	target := task.Target
	if target == nil {
		return nil
	}
	cwd, preset := "", ""
	if target.Create != nil {
		cwd, preset = target.Create.CWD, target.Create.AgentPreset
	}
	if cwd == "" {
		cwd = task.Record.ID
	}
	var opened *session.Session
	var err error
	switch target.Kind {
	case schedule.TargetSession:
		if !store.Exists(target.SessionID) {
			return errSessionMissing
		}
		opened, err = store.Open(target.SessionID)
		if err != nil {
			return err
		}
	case schedule.TargetNewOnce:
		reserved := target.SessionID
		if reserved == "" {
			reserved = schedule.DefaultSessionID(task.Record.ID)
		}
		if store.Exists(reserved) {
			opened, err = store.Open(reserved)
		} else {
			opened, err = store.CreateWithID(cwd, preset, reserved)
		}
		if err != nil {
			return err
		}
		// A delivered new_once becomes an ordinary destination, so a restart
		// reuses it instead of reserving another id.
		task.Target = &schedule.Target{Kind: schedule.TargetSession, SessionID: opened.ID()}
		service.Store().Put(task)
	case schedule.TargetNew:
		opened, err = store.Create(cwd, preset)
		if err != nil {
			return err
		}
	default:
		return nil
	}
	messageID := schedule.NewID()
	accepted := runner.Start(context.Background(), agent.PromptRequest{
		Session:   opened,
		Content:   []agent.ContentPart{{Type: "text", Text: task.Record.Prompt}},
		RPCID:     messageID,
		MessageID: messageID,
		Source:    map[string]any{"kind": "schedule", "taskId": task.Record.ID},
	})
	if !accepted {
		return errDeliveryRefused
	}
	rule, err := schedule.ParseRRULE(task.Record.RRULE)
	if err != nil {
		return err
	}
	next, ok := rule.NextOccurrence(now)
	receipt := schedule.HistoryRecord{
		ScheduledAt: task.Record.At, DeliveredAt: schedule.FormatTime(now),
		MessageID: messageID, TargetSessionID: opened.ID(), Prompt: task.Record.Prompt,
	}
	var nextAt *time.Time
	if ok {
		nextAt = &next
	}
	return service.RecordDelivery(task.Record.ID, receipt, nextAt, !ok)
}
