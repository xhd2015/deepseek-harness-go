package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/mux"
	"github.com/xhd2015/deepseek-harness-go/session"
)

const defaultSideChatTitle = "Side conversation"

type sideChatSeedEvent struct {
	typ  string
	data any
}

type sideChatSeedEvents struct {
	inbox []sideChatSeedEvent
	todo  []sideChatSeedEvent
}

// sideChatFork answers sidechat/fork. It creates a child at the source's
// latest stored event when at least one turn has started, marks the child as a
// side conversation, and clears the child's inherited inbox/todo without
// changing the source. The source may be running.
func (s *Service) sideChatFork(args json.RawMessage) (any, error) {
	if s.draining() {
		return nil, fail(CodeShuttingDown, "server is shutting down; no new sessions until it restarts")
	}
	var request struct {
		SessionID   string `json:"sessionId"`
		TitlePrefix string `json:"titlePrefix"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	source, err := s.openSession(request.SessionID)
	if err != nil {
		return nil, err
	}
	switch source.Header().Origin {
	case "subagent", "side":
		return nil, fail(CodeBadRequest, "side chat cannot be forked from a subagent or side conversation")
	}
	last := source.LastSeq()
	if last < 0 {
		return nil, sideChatForkUnavailable(source.ID(), "the session has no started turn to fork")
	}
	if _, found, err := source.FindEvent(context.Background(), session.EventTurnStart, last, nil); err != nil {
		return nil, fail(CodeInternal, err.Error())
	} else if !found {
		return nil, sideChatForkUnavailable(source.ID(), "the session has no started turn to fork")
	}
	cwd := source.Cwd()
	info, err := os.Stat(cwd)
	if err != nil || !info.IsDir() {
		return nil, &mux.Failure{
			Code:    CodeForkUnavailable,
			Message: fmt.Sprintf("side chat cwd %q is not a directory", cwd),
			Details: map[string]any{"cwd": cwd},
		}
	}
	cleanup, err := sideChatSeedEventsFor(context.Background(), source, last)
	if err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	title, err := sideChatInitialTitle(request.TitlePrefix, source.ID(), s.cfg.Store)
	if err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	child, err := s.cfg.Store.ForkSideChat(context.Background(), cwd, source, last, func(child *session.Session) error {
		for _, event := range cleanup.inbox {
			if _, err := child.Append(event.typ, event.data); err != nil {
				return err
			}
		}
		if _, err := child.Append(session.EventSessionTitle, map[string]any{
			"title":       title,
			"messageSeqs": []int64{},
			"source":      map[string]any{"kind": "user"},
		}); err != nil {
			return err
		}
		for _, event := range cleanup.todo {
			if _, err := child.Append(event.typ, event.data); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		if errors.Is(err, session.ErrAlreadyOwned) {
			return nil, fail(CodeAlreadyOwned, err.Error())
		}
		return nil, fail(CodeInternal, err.Error())
	}
	s.Workspaces.Add(cwd)
	return map[string]any{"sessionId": child.ID()}, nil
}

func sideChatForkUnavailable(sessionID, message string) error {
	return &mux.Failure{
		Code:    CodeForkUnavailable,
		Message: message,
		Details: map[string]any{"sessionId": sessionID},
	}
}

func sideChatInitialTitle(prefix, sourceID string, store *session.Store) (string, error) {
	title := strings.TrimSpace(prefix)
	if title == "" {
		title = defaultSideChatTitle
	}
	entries, err := store.List()
	if err != nil {
		return "", err
	}
	siblings := 0
	for _, entry := range entries {
		if entry.Header.Origin == "side" && entry.Header.ParentSession == sourceID {
			siblings++
		}
	}
	if siblings > 0 {
		return fmt.Sprintf("%s (%d)", title, siblings), nil
	}
	return title, nil
}

// sideChatSeedEventsFor reads the fixed prefix once and reports the events a
// side child appends after its seed marker: cancel inherited inbox queues and
// clear an active inherited todo list. Source state is only read.
func sideChatSeedEventsFor(ctx context.Context, source *session.Session, through int64) (sideChatSeedEvents, error) {
	var inboxEvents []session.Event
	var todos []json.RawMessage
	lastTodoUnfinished := false
	err := source.WalkThrough(ctx, through, func(event session.Event) error {
		switch event.Type {
		case session.EventAgentInboxSpliced, session.EventStepStart, session.EventTurnEnd, session.EventSessionEndSeed:
			inboxEvents = append(inboxEvents, session.Event{
				Type: event.Type,
				Seq:  event.Seq,
				Time: event.Time,
				Data: append(json.RawMessage(nil), event.Data...),
			})
		}
		switch event.Type {
		case session.EventTurnStart:
			todos = nil
		case session.EventTodoWrite:
			var payload struct {
				Todos []json.RawMessage `json:"todos"`
			}
			if json.Unmarshal(event.Data, &payload) != nil {
				return nil
			}
			todos = payload.Todos
			lastTodoUnfinished = false
			for _, raw := range todos {
				var item struct {
					Status string `json:"status"`
				}
				if json.Unmarshal(raw, &item) == nil && item.Status != "completed" {
					lastTodoUnfinished = true
				}
			}
		}
		return nil
	})
	if err != nil {
		return sideChatSeedEvents{}, err
	}
	inbox, err := session.FoldInbox(inboxEvents)
	if err != nil {
		return sideChatSeedEvents{}, err
	}
	var out sideChatSeedEvents
	if len(inbox.NextTurn) > 0 {
		out.inbox = append(out.inbox, sideChatSeedEvent{
			typ: session.EventAgentInboxSpliced,
			data: session.InboxSplice{
				Target:       session.InboxNextTurn,
				Start:        0,
				RemovedCount: len(inbox.NextTurn),
				Inserted:     []session.InboxMessage{},
				Outcome:      session.InboxOutcomeCanceled,
			},
		})
	}
	if len(inbox.NextStep) > 0 {
		out.inbox = append(out.inbox, sideChatSeedEvent{
			typ: session.EventAgentInboxSpliced,
			data: session.InboxSplice{
				Target:       session.InboxNextStep,
				Start:        0,
				RemovedCount: len(inbox.NextStep),
				Inserted:     []session.InboxMessage{},
				Outcome:      session.InboxOutcomeCanceled,
			},
		})
	}
	if len(todos) > 0 || lastTodoUnfinished {
		out.todo = append(out.todo, sideChatSeedEvent{
			typ:  session.EventTodoWrite,
			data: map[string]any{"todos": []any{}},
		})
	}
	return out, nil
}
