package api

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/mux"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// list answers session/list.
func (s *Service) list(json.RawMessage) (any, error) {
	entries, err := s.cfg.Store.List()
	if err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	items := make([]map[string]any, 0, len(entries))
	for _, entry := range entries {
		items = append(items, summaryOf(entry))
	}
	return map[string]any{"items": items}, nil
}

// summaryOf renders one SessionSummary row.
func summaryOf(entry session.ListEntry) map[string]any {
	summary := map[string]any{
		"agentAvailable": true,
		"sessionId":      entry.Header.ID,
		"updatedAt":      entry.UpdatedAt,
		"running":        entry.Busy,
		"blank":          entry.Blank,
		"cwd":            entry.Header.Cwd,
		"projections":    session.SummaryProjections(entry),
	}
	if entry.Header.ParentSession != "" {
		summary["parentSessionId"] = entry.Header.ParentSession
	}
	if entry.Header.Origin != "" {
		summary["origin"] = entry.Header.Origin
	}
	return summary
}

// createRequest is SessionCreateRequest.
type createRequest struct {
	WorkspaceID    string                  `json:"workspaceId"`
	Cwd            string                  `json:"cwd"`
	SessionID      string                  `json:"sessionId"`
	AgentPreset    string                  `json:"agentPreset"`
	ModelSelection *session.ModelSelection `json:"modelSelection"`
}

// create answers session/create.
func (s *Service) create(args json.RawMessage) (any, error) {
	if s.draining() {
		return nil, fail(CodeShuttingDown, "server is shutting down; no new sessions until it restarts")
	}
	var request createRequest
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if request.WorkspaceID != "" && strings.TrimSpace(request.Cwd) != "" {
		return nil, fail(CodeBadRequest, "session.create accepts workspaceId or cwd, not both")
	}
	cwd := strings.TrimSpace(request.Cwd)
	if request.WorkspaceID != "" {
		item, ok := s.Workspaces.Get(request.WorkspaceID)
		if !ok {
			return nil, &mux.Failure{
				Code:    CodeWorkspaceNotFound,
				Message: fmt.Sprintf("workspace %q does not exist", request.WorkspaceID),
				Details: map[string]any{"workspaceId": request.WorkspaceID},
			}
		}
		cwd = item.Path
	}
	if cwd == "" {
		cwd = s.defaultCwd()
	}
	preset := strings.TrimSpace(request.AgentPreset)
	if preset == "" {
		preset = s.cfg.AgentPreset
	}
	// An explicit initial selection is validated before anything exists, so a
	// bad route never leaves a half-created session behind.
	if request.ModelSelection != nil {
		selection := modelconfig.Selection{
			Provider:        request.ModelSelection.Provider,
			Model:           request.ModelSelection.Model,
			ReasoningEffort: request.ModelSelection.ReasoningEffort,
		}
		if _, err := s.catalog().Resolve(selection); err != nil {
			return nil, modelRouteFailure(err, selection)
		}
	}
	var (
		opened *session.Session
		err    error
	)
	if request.SessionID != "" {
		opened, err = s.cfg.Store.CreateWithID(cwd, preset, request.SessionID)
	} else {
		opened, err = s.cfg.Store.Create(cwd, preset)
	}
	if err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if _, created := s.Workspaces.Add(cwd); !created {
		s.Workspaces.Touch(cwd)
	}
	accepted, err := s.applyInitialSelection(opened, request.ModelSelection)
	if err != nil {
		return nil, err
	}
	result := map[string]any{"sessionId": opened.ID(), "agentPreset": preset}
	if accepted != nil {
		result["modelSelection"] = accepted
	}
	return result, nil
}

// rename answers session/rename.
func (s *Service) rename(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
		Title     string `json:"title"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	opened, err := s.openSession(request.SessionID)
	if err != nil {
		return nil, err
	}
	title := strings.TrimSpace(request.Title)
	if title == "" {
		return nil, fail(CodeBadRequest, "title is required")
	}
	// A title is not a surface node: DSH appends it bare (session-title/src/
	// index.ts), and a surfaceOp on it makes the client reject the whole log.
	event, err := opened.Append(session.EventSessionTitle, map[string]any{
		"title":       title,
		"messageSeqs": []int64{},
		"source":      map[string]any{"kind": "user"},
	})
	if err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	return map[string]any{"title": title, "seq": event.Seq}, nil
}

// prompt answers session/prompt.
func (s *Service) prompt(args json.RawMessage) (any, error) {
	var request struct {
		RequestID      string              `json:"requestId"`
		SessionID      string              `json:"sessionId"`
		Mode           string              `json:"mode"`
		Content        []agent.ContentPart `json:"content"`
		ClientTimeZone string              `json:"clientTimeZone"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	parts := make([]agent.ContentPart, 0, len(request.Content))
	images := 0
	for _, part := range request.Content {
		switch part.Type {
		case "text":
			if strings.TrimSpace(part.Text) == "" {
				continue
			}
			parts = append(parts, part)
		case "image":
			images++
			if images > maxPromptImagesPerMessage {
				return nil, fail(CodeBadRequest, fmt.Sprintf(
					"prompt carries more than %d images", maxPromptImagesPerMessage))
			}
			// The caller sends bytes; the log keeps an attachment reference. A log
			// that inlined base64 would grow by the image on every turn and would
			// re-send every past image with each request (see agent/history.go,
			// which rebuilds the history from these events).
			stored, err := s.storePromptImage(part)
			if err != nil {
				return nil, err
			}
			parts = append(parts, stored)
		case "file":
			// A file reference needs a reader the model is told about, which this
			// backend has no encoding for. Answering it as an image or as text
			// would silently change what the model sees.
			return nil, fail(CodeUnimplemented, "file prompt content is not implemented by dsh-go")
		default:
			return nil, fail(CodeBadRequest, fmt.Sprintf("unsupported prompt content type %q", part.Type))
		}
	}
	if len(parts) == 0 {
		return nil, fail(CodeBadRequest, "prompt needs at least one text part")
	}
	if images > 0 {
		// A route that declared itself text-only is refused here, with a sentence
		// that names the model, instead of sending it bytes its decoder rejects
		// and surfacing the provider's parse error. An undeclared route is let
		// through: the catalog is generated from a gateway that publishes no
		// modalities, so refusing those would break every screenshot.
		if route, ok := s.sessionRoute(request.SessionID); ok && !route.AcceptsImage() {
			return nil, fail(CodeBadRequest, fmt.Sprintf(
				"model %s/%s does not accept image input", route.Provider, route.Model))
		}
	}
	// A slash command sent as prose is still a command. The composer sends
	// `/compact` both ways depending on the surface, and treating the prose form as
	// a chat message would hand the model a line it cannot execute.
	if len(parts) == 1 && strings.HasPrefix(strings.TrimSpace(parts[0].Text), "/") {
		if handled, outcome, err := s.runPromptCommand(request.SessionID, parts[0].Text); handled {
			return outcome, err
		}
	}
	if s.cfg.Runner == nil {
		return nil, fail(CodeUnimplemented, "prompting is not configured")
	}
	opened, err := s.openSession(request.SessionID)
	if err != nil {
		return nil, err
	}
	// The mode decides where a prompt goes when the session is already running:
	// "steer" is inserted at the current turn's next step boundary, "queue" waits for
	// the next turn. Neither cancels the running turn -- cancelling would discard the
	// tool call in flight, which is what this used to do.
	started := s.cfg.Runner.Start(context.Background(), agent.PromptRequest{
		Session:        opened,
		Content:        parts,
		RPCID:          request.RequestID,
		ClientTimeZone: request.ClientTimeZone,
		Mode:           request.Mode,
	})
	if !started {
		return nil, &mux.Failure{
			Code:    CodeBusy,
			Message: "session is already running a turn",
			Details: map[string]any{"sessionId": request.SessionID},
		}
	}
	return map[string]any{"accepted": true}, nil
}

// updateQueue answers session/updateQueue: edit, remove, or steer one pending
// message. The action is an object with a `kind`, the shape DSH's controller
// accepts, so a caller written against DSH works against this backend unchanged.
func (s *Service) updateQueue(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
		ItemID    string `json:"itemId"`
		Action    struct {
			Kind    string `json:"kind"`
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"action"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if s.cfg.Runner == nil {
		return nil, fail(CodeUnimplemented, "prompting is not configured")
	}
	opened, err := s.openSession(request.SessionID)
	if err != nil {
		return nil, err
	}
	content := make([]any, 0, len(request.Action.Content))
	for _, block := range request.Action.Content {
		content = append(content, map[string]any{"type": block.Type, "text": block.Text})
	}
	if err := s.cfg.Runner.UpdateQueue(opened, request.ItemID, request.Action.Kind, content); err != nil {
		switch {
		case errors.Is(err, agent.ErrQueueItemNotFound):
			return nil, &mux.Failure{Code: "session/queue-item-not-found", Message: err.Error(),
				Details: map[string]any{"itemId": request.ItemID}}
		case errors.Is(err, agent.ErrSteerUnavailable):
			return nil, &mux.Failure{Code: "session/steer-unavailable", Message: err.Error(),
				Details: map[string]any{"itemId": request.ItemID}}
		case errors.Is(err, agent.ErrQueueTextOnly):
			return nil, &mux.Failure{Code: "session/attachment-invalid", Message: err.Error(),
				Details: map[string]any{"reason": "QUEUE_EDIT_NON_TEXT"}}
		case errors.Is(err, agent.ErrQueueEditEmpty), errors.Is(err, agent.ErrQueueActionUnknown):
			return nil, fail(CodeBadRequest, err.Error())
		}
		return nil, err
	}
	return map[string]any{"accepted": true}, nil
}

// cancel answers session/cancel.
func (s *Service) cancel(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if s.cfg.Runner != nil {
		s.cfg.Runner.Cancel(request.SessionID)
	}
	return map[string]any{"accepted": true}, nil
}

// pause answers session/pause: the running turn is suspended and its queued input
// kept, so a later resume continues from the same history.
func (s *Service) pause(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if s.cfg.Runner == nil {
		return map[string]any{"paused": false}, nil
	}
	return map[string]any{"paused": s.cfg.Runner.Pause(request.SessionID)}, nil
}

// unpause answers session/unpause: a paused session opens a new turn on the
// history it already has, with no message injected.
//
// The name is the contract. `resume` in this codebase means "open a stored
// session", which is a different step that may also have to load it; naming this
// transition after it made a phone's Continue button a coin flip depending on
// which server answered.
func (s *Service) unpause(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if s.cfg.Runner == nil {
		return map[string]any{"resumed": false}, nil
	}
	opened, err := s.openSession(request.SessionID)
	if err != nil {
		return nil, err
	}
	return map[string]any{"resumed": s.cfg.Runner.Resume(request.SessionID, opened)}, nil
}

// breakdown answers session/breakdown: the request frame a session would send now, for
// a reader whose log predates the request/frame row. Read-only and cached by the caller.
func (s *Service) breakdown(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if s.cfg.Runner == nil {
		return nil, fail(CodeUnimplemented, "no runner is configured")
	}
	opened, err := s.openSession(request.SessionID)
	if err != nil {
		return nil, err
	}
	surface, system, tools := s.cfg.Runner.RequestFrameBreakdown(opened)
	return map[string]any{"surface": surface, "system": system, "tools": tools}, nil
}

// page answers session/page.
func (s *Service) page(args json.RawMessage) (any, error) {
	var request pageRequest
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	opened, err := s.resolveAddress(request.Address)
	if err != nil {
		return nil, err
	}
	opts := request.pageRequest()
	opts.ThroughSeq = math.MaxInt64
	if request.ThroughSeq != nil {
		opts.ThroughSeq = *request.ThroughSeq
	}
	window, err := opened.ReadPage(context.Background(), opts)
	if err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	return map[string]any{
		"records": recordsOf(window.Records),
		"hasMore": window.HasMore,
	}, nil
}

// projections answers session/projections.
func (s *Service) projections(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	opened, err := s.openSession(request.SessionID)
	if err != nil {
		return nil, err
	}
	baseline, err := opened.IndexBaseline(context.Background())
	if err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	values := baseline.Values
	if values == nil {
		values = map[string]any{}
	}
	// The inbox is live state, so it cannot be derived from the log like the other
	// values. It rides in `values` under DSH's projection names because that is the
	// shape a client already reads (`inbox` → `next-turn` / `next-step`): without
	// it a prompt is invisible until it lands in the transcript.
	// The inbox is a fold of this session's own log, so it answers without the
	// runner and after a restart: a queue that only lived in the driver would
	// disappear exactly when the reader needs to know what is still waiting.
	if nextTurn, nextStep := inboxProjection(opened); nextTurn != nil || nextStep != nil {
		values["inbox"] = map[string]any{"next-turn": nextTurn, "next-step": nextStep}
	}
	return map[string]any{
		"kind":    "sequenced",
		"asOfSeq": baseline.AsOfSeq,
		"values":  values,
	}, nil
}

// inboxProjection renders the pending queues of one session from its log.
func inboxProjection(opened *session.Session) (nextTurn, nextStep []agent.QueuedPrompt) {
	state, err := opened.InboxState()
	if err != nil {
		return nil, nil
	}
	render := func(messages []session.InboxMessage) []agent.QueuedPrompt {
		out := make([]agent.QueuedPrompt, 0, len(messages))
		for index, message := range messages {
			out = append(out, agent.QueuedPrompt{ID: message.ID, Index: index + 1, Content: message.Content, Source: message.Source})
		}
		return out
	}
	return render(state.NextTurn), render(state.NextStep)
}

// follow answers session/follow with a snapshot plus the live tail.
func (s *Service) follow(ctx context.Context, args json.RawMessage) (mux.Stream, error) {
	var request struct {
		Address         address     `json:"address"`
		MaxMessages     int         `json:"maxMessages"`
		TurnWindow      *turnWindow `json:"turnWindow"`
		AssistantStream bool        `json:"assistantStream"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	opened, err := s.resolveAddress(request.Address)
	if err != nil {
		return nil, err
	}
	window, baseline, assistantBaseline, live, cancel, err := opened.FollowPage(ctx, session.PageRequest{
		MaxMessages: request.MaxMessages,
		TurnWindow:  turnWindowOf(request.TurnWindow),
	})
	if err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	cursor := baseline.AsOfSeq
	snapshotData := map[string]any{
		"type":        "snapshot",
		"header":      session.WireHeaderOf(opened.Header()),
		"cursor":      cursor,
		"records":     recordsOf(window.Records),
		"hasMore":     window.HasMore,
		"projections": baseline,
	}
	if request.AssistantStream {
		// The web client opts into assistant presentation frames and rejects a
		// snapshot that omits the baseline, even when no attempt is active.
		snapshotData["assistantStream"] = assistantBaseline
	}
	snapshot, err := encodeValue(snapshotData)
	if err != nil {
		cancel()
		return nil, fail(CodeInternal, err.Error())
	}
	s.logf("follow %s from cursor %d", request.Address.SessionID, cursor)
	return &sessionEventStream{
		snapshot: snapshot,
		feed:     live,
		cancel:   cancel,
	}, nil
}

// control answers session/control with one empty projection baseline.
func (s *Service) control() (mux.Stream, error) {
	baseline, err := encodeValue(map[string]any{
		"type":  "baseline",
		"value": map[string]any{"projections": map[string]any{}},
	})
	if err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	return &controlStream{baseline: baseline}, nil
}

func turnWindowOf(window *turnWindow) *session.TurnWindow {
	if window == nil {
		return nil
	}
	return &session.TurnWindow{MinMessages: window.MinMessages, MinTurns: window.MinTurns}
}

func (s *Service) defaultCwd() string {
	if s.cfg.DefaultCwd != "" {
		return s.cfg.DefaultCwd
	}
	if cwd, err := os.Getwd(); err == nil {
		return cwd
	}
	return "/"
}

// attachment answers session/attachment. Only attachments referenced by the
// session are served, so a caller cannot probe unrelated content-addressed
// objects by id.
func (s *Service) attachment(args json.RawMessage) (any, error) {
	var request struct {
		SessionID    string `json:"sessionId"`
		AttachmentID string `json:"attachmentId"`
		// Attachment is the typed reference the Harness client sends; the flat
		// attachmentId stays for older callers.
		Attachment *struct {
			AttachmentID string `json:"attachmentId"`
		} `json:"attachment"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if request.Attachment != nil && strings.TrimSpace(request.Attachment.AttachmentID) != "" {
		request.AttachmentID = request.Attachment.AttachmentID
	}
	if strings.TrimSpace(request.AttachmentID) == "" {
		return nil, fail(CodeBadRequest, "attachmentId is required")
	}
	opened, err := s.openSession(request.SessionID)
	if err != nil {
		return nil, err
	}
	var ref map[string]any
	_, referenced, err := opened.FindEvent(context.Background(), "", -1, func(event session.Event) bool {
		var found bool
		ref, found = referencedAttachment([]session.Event{event}, request.AttachmentID)
		return found
	})
	if err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	if !referenced {
		return nil, fail("ATTACHMENT_NOT_REFERENCED", "Image is not referenced by this session.")
	}
	home := s.cfg.DSHHome
	if home == "" {
		home = filepath.Join(s.cfg.HomeDir, ".dsh-go")
	}
	data, err := agent.LoadStoredAttachment(home, request.AttachmentID)
	if err != nil {
		return nil, fail(CodeInternal, fmt.Sprintf("cannot read attachment %s: %v", request.AttachmentID, err))
	}
	return map[string]any{
		"attachment": ref,
		"data":       base64.StdEncoding.EncodeToString(data),
	}, nil
}

// referencedAttachment finds the durable attachment reference in a session's
// events. Tool results carry the full ref next to the image block.
func referencedAttachment(events []session.Event, attachmentID string) (map[string]any, bool) {
	for _, event := range events {
		var value any
		if err := json.Unmarshal(event.Data, &value); err != nil {
			continue
		}
		if ref := findAttachmentValue(value, attachmentID); ref != nil {
			return ref, true
		}
	}
	return nil, false
}

func findAttachmentValue(value any, attachmentID string) map[string]any {
	switch typed := value.(type) {
	case map[string]any:
		if id, _ := typed["attachmentId"].(string); id == attachmentID {
			return typed
		}
		for _, child := range typed {
			if ref := findAttachmentValue(child, attachmentID); ref != nil {
				return ref
			}
		}
	case []any:
		for _, child := range typed {
			if ref := findAttachmentValue(child, attachmentID); ref != nil {
				return ref
			}
		}
	}
	return nil
}
