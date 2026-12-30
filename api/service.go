// Package api maps the Gateway wire endpoints the web client opens onto the
// session store and the turn runner.
package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/mux"
	"github.com/xhd2015/deepseek-harness-go/session"
	"github.com/xhd2015/deepseek-harness-go/workspace"
)

// Gateway-internal endpoints.
const (
	EndpointInvoke = "$invoke"
	EndpointEvents = "$events"
)

// Error codes reported by this backend.
const (
	CodeBadRequest    = "gateway/bad-request"
	CodeShuttingDown  = "server/shutting-down"
	CodeInternal      = "gateway/internal"
	CodeUnimplemented = "unimplemented"
	CodeNotFound      = "session/not-found"
	CodeBusy          = "session/busy"
	// CodeSessionActive is DSH's refusal for archiving work that is still running.
	// A surface maps this to "still running" rather than to a generic failure, so
	// the code is part of the contract and not an internal choice.
	CodeSessionActive = "workspace/session-active"
)

// Config configures the service.
type Config struct {
	Store       *session.Store
	Runner      *agent.Runner
	Catalog     *modelconfig.Catalog
	DefaultCwd  string
	AgentPreset string
	HomeDir     string
	// DataDir is this backend's data directory. It defaults to
	// HomeDir/.dsh-go and is deliberately distinct from DSH's ~/.dsh.
	DataDir string
	// DSHHome is the harness state directory holding attachments. It defaults
	// to DataDir.
	DSHHome string
	// Drafts is the durable composer draft store; nil uses an in-memory one.
	Drafts *Drafts
	// ReloadModels re-reads the model catalog for models/refreshModelCatalog.
	ReloadModels func(path string) (*modelconfig.Catalog, map[string]*llm.Client, error)
	// RefreshLive re-probes the runtime listing shells, ignoring max-age. A failed
	// probe keeps both the previous overlay and the static layer, which is DSH's
	// rule; there is no "fall back to the file" branch, because the file was never
	// withdrawn.
	RefreshLive func(ctx context.Context) error
	// EventWait bounds how long a waterfall waits for the page to answer. Zero
	// uses the default; a test shortens it rather than waiting five minutes.
	EventWait time.Duration
	// SaveDefaultModel persists models/selectDefaultModel.
	SaveDefaultModel func(selection modelconfig.Selection) error
	// SaveCompactionRules persists compaction/rules/set. Nil keeps the rules in
	// memory for this process only, like SaveDefaultModel.
	SaveCompactionRules func(rules agent.CompactionRules) error
	// SaveApprovalTimeout persists approval/timeout/set. Nil keeps the policy in
	// memory for this process only, like SaveCompactionRules.
	SaveApprovalTimeout func(policy agent.ApprovalTimeout) error
	// Settings is the settings document the host loaded from its data
	// directory. Nil means no user override: the composed defaults are in force.
	Settings *Settings
	// SaveSettings persists a settings write. Nil keeps the values in memory for
	// this process only, like the other save hooks.
	SaveSettings func(settings Settings) error
	// SetDefaultPermission applies a new deployment default permission preset
	// for sessions created after this call.
	SetDefaultPermission func(preset string)
	// SetDefaultModel applies a new deployment default for sessions created
	// after this call.
	SetDefaultModel func(selection modelconfig.Selection)
	// Workspaces holds the directories the client groups Sessions by. A nil
	// registry gets a fresh in-memory one seeded with DefaultCwd.
	Workspaces *workspace.Registry
	// Draining reports whether a graceful shutdown has begun. While it is true the
	// server refuses to create sessions: a new one would be suspended seconds
	// after it opened, and a restart polling for "everything stopped" would never
	// see the set settle.
	Draining func() bool
	Logf     func(format string, args ...any)
}

// Service serves mux streams for the web client.
type Service struct {
	cfg Config
	// Workspaces is the Workspace registry this service answers with.
	Workspaces *workspace.Registry
	drafts     *Drafts
	receipts   requestReceipts
	events     *eventHub
	// waterfalls carries pending client questions the host is blocked on.
	waterfalls *waterfallGate
	// questionFrames maps a published question waterfall to the ask it names.
	questionFrames *questionFrames
	// archived is the registry-global archive set. Nil when the service has no
	// data directory to persist it in.
	archived *archiveStore
	// approvalFrames maps a waterfall frame to the approval it asks about.
	approvalFrames *approvalFrames
	// settings is this process's copy of the settings document the page edits.
	settings settingsStore
}

// New builds the endpoint service.
func New(cfg Config) *Service {
	if cfg.HomeDir == "" {
		cfg.HomeDir, _ = os.UserHomeDir()
	}
	if cfg.DataDir == "" {
		cfg.DataDir = filepath.Join(cfg.HomeDir, ".dsh-go")
	}
	if cfg.DSHHome == "" {
		cfg.DSHHome = cfg.DataDir
	}
	if cfg.Workspaces == nil {
		cfg.Workspaces = workspace.NewRegistry()
	}
	if cfg.DefaultCwd != "" {
		cfg.Workspaces.Add(cfg.DefaultCwd)
	}
	if cfg.Drafts == nil {
		cfg.Drafts = &Drafts{texts: map[string]string{}}
	}
	service := &Service{
		cfg:            cfg,
		Workspaces:     cfg.Workspaces,
		events:         newEventHub(),
		waterfalls:     newWaterfallGate(),
		approvalFrames: newApprovalFrames(),
		questionFrames: newQuestionFrames(),
		archived:       archiveOrNil(cfg.DataDir),
		drafts:         cfg.Drafts,
	}
	if cfg.Settings != nil {
		service.settings.set(cfg.Settings.PermissionDefaultPreset, cfg.Settings.Revision)
	}
	if cfg.Runner != nil {
		cfg.Runner.SetOnStatus(func(sessionID string, running bool) {
			service.Emit(EventSessionStatus, sessionID, running)
		})
	}
	return service
}

// EventSessionStatus is the forwarded event that carries one Agent's
// running-state transition.
const EventSessionStatus = "api-session/status"

// Emit forwards one process-local event to every connected browser.
func (s *Service) Emit(event string, args ...any) {
	if s.events == nil || event == "" {
		return
	}
	frame, err := encodeValue(map[string]any{
		"type":  "emit",
		"event": event,
		"args":  args,
	})
	if err != nil {
		s.logf("encode forwarded event %q: %v", event, err)
		return
	}
	s.events.publish(frame)
}

// Open dispatches one logical stream.
func (s *Service) Open(ctx context.Context, endpoint string, payload []byte, uplink mux.Uplink) (mux.Stream, error) {
	args, err := envelopeArgs(payload)
	if err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	switch endpoint {
	case EndpointInvoke:
		return s.openInvoke(args)
	case EndpointEvents:
		ready, err := encodeValue(map[string]any{
			"type":     "ready",
			"clientId": session.NewID(),
			"host":     map[string]any{"home": s.cfg.HomeDir},
		})
		if err != nil {
			return nil, fail(CodeInternal, err.Error())
		}
		// The replay is what makes a question asked before this page connected
		// answerable: the frame carries the eventId `$events/result` must name.
		feed := s.events.subscribe(s.waterfalls.pendingFrames())
		return &eventsStream{
			ready:  ready,
			feed:   feed,
			cancel: func() { s.events.unsubscribe(feed) },
		}, nil
	case "userQuestions/attachWait":
		return s.attachWaitStream(args)
	case "session/follow":
		return s.follow(ctx, args)
	case "session/control":
		return s.control()
	case "workspace/follow":
		return s.followWorkspaces(ctx)
	}
	return nil, s.unimplemented(endpoint)
}

// Unary answers one Gateway unary method for the HTTP bridge. Stream methods
// belong to the WebSocket carrier and are rejected here.
func (s *Service) Unary(endpoint string, args json.RawMessage) (any, error) {
	switch endpoint {
	case "session/follow", "session/control", "workspace/follow", "userQuestions/attachWait", EndpointEvents:
		return nil, fail(CodeUnimplemented, fmt.Sprintf("%s streams over /api/remote.mux", endpoint))
	}
	return s.unary(endpoint, args)
}

// unary answers one Gateway unary method.
func (s *Service) unary(endpoint string, args json.RawMessage) (any, error) {
	switch endpoint {
	case "session/list":
		return s.list(args)
	case "session/create":
		return s.create(args)
	case "session/export":
		return s.exportSession(args)
	case "session/import":
		return s.importSession(args)
	case "session/delete":
		return s.deleteSession(args)
	case "session/createWithInput":
		return s.createWithInput(args)
	case "session/rename":
		return s.rename(args)
	case "session/prompt":
		return s.prompt(args)
	case "session/updateQueue":
		return s.updateQueue(args)
	case "session/cancel":
		return s.cancel(args)
	case "session/breakdown":
		return s.breakdown(args)
	case "session/pause":
		return s.pause(args)
	// Continuing a paused turn is `unpause`, not `resume`. The two read alike and
	// are different transitions: this one opens a new turn on the history the
	// session already has, while a session that is not loaded has to be reopened
	// first. The project's own orchestrator spec reserves the word for the second
	// meaning, and a client that followed that spec sent `session/unpause` to a
	// server answering `session/resume`, so Continue looked broken on dsh-go and
	// worked on DSH.
	case "session/unpause":
		return s.unpause(args)
	case "session/page":
		return s.page(args)
	case "session/projections":
		return s.projections(args)
	// The model catalog lives in the models namespace since DSH 0.2.3-alpha.4
	// (docs/upgrade-guide/v0.2.3-alpha.3/models-remote/guide.md). The session/*
	// names stay as a bridge while the embedded frontend is the alpha.3 capture
	// (assets/dist/manifest.json), which still calls them.
	case "models/catalog", "session/modelCatalog":
		return s.modelCatalog(args)
	case "session/selectModel":
		return s.selectModel(args)
	case "session/getDraft":
		return s.getDraft(args)
	case "session/setDraft":
		return s.setDraft(args)
	case "session/attachment":
		return s.attachment(args)
	case "workspace/initializeDefault":
		return s.initializeDefaultWorkspace(args)
	case "workspace/create":
		return s.createWorkspace(args)
	case "session/status":
		return s.status(args)
	case "models/refreshModelCatalog", "session/refreshModelCatalog":
		return s.refreshModelCatalog(args)
	case "models/selectDefaultModel", "session/selectDefaultModel":
		return s.selectDefaultModel(args)
	case "models/initializeDefaultModel", "session/initializeDefaultModel":
		return s.initializeDefaultModel(args)
	case "session/inject":
		return s.inject(args)
	case "session/edit":
		return s.edit(args)
	case "session/fork":
		return s.fork(args)
	case "sidechat/fork":
		return s.sideChatFork(args)
	case "userQuestions/answer":
		return s.answerQuestion(args)
	case "session/compact":
		return s.compact(args)
	case "session/compaction":
		return s.compaction(args)
	case "session/compactionSummary":
		return s.compactionSummary(args)
	case "compaction/rules":
		return s.compactionRules(args)
	case "compaction/rules/set":
		return s.setCompactionRules(args)
	case "approval/timeout":
		return s.approvalTimeout(args)
	case "approval/timeout/set":
		return s.setApprovalTimeout(args)
	case "session/compactIntoNew":
		return s.compactIntoNew(args)
	case "workspace/archiveSession":
		return s.archiveSession(args)
	case "workspace/unarchiveSession":
		return s.unarchiveSession(args)
	case "session/setThinkingCapAutoContinue":
		return s.setThinkingCapAutoContinue(args)
	case "permissionPresets/catalog":
		return s.permissionPresetsCatalog(args)
	case "permissionPresets/set":
		return s.permissionPresetsSet(args)
	case "$events/result":
		return s.eventResult(args)
	case "agentPresets/list":
		return s.agentPresetsList(args)
	case "agentPresets/read":
		return s.agentPresetsRead(args)
	case "agentPresets/select":
		return s.agentPresetsSelect(args)
	case "pluginManager/listBundles":
		return s.pluginManagerListBundles(args)
	case "pluginManager/listPlugins":
		return s.pluginManagerListPlugins(args)
	case "pluginManager/registries":
		return s.pluginManagerRegistries(args)
	case "pluginManager/installBundle", "pluginManager/updateBundle",
		"pluginManager/setBundleEnabled", "pluginManager/setPluginEnabled",
		"pluginManager/removeBundle", "pluginManager/inspect",
		"pluginManager/listVersions", "pluginManager/readBundleDetail",
		"pluginManager/listVersionExemptions", "pluginManager/setVersionExemption":
		return s.pluginManagerRefuse(args)
	case "commands/list":
		return s.commandsList(args)
	case "commands/execute":
		return s.commandsExecute(args)
	case "settings/describe":
		return s.settingsDescribe(args)
	case "settings/update":
		return s.settingsUpdate(args)
	case "settings/replace":
		return s.settingsReplace(args)
	case "settings/mutate":
		return s.settingsMutate(args)
	}
	return nil, s.unimplemented(endpoint)
}

// openInvoke serves the one-item unary mux stream.
func (s *Service) openInvoke(args json.RawMessage) (mux.Stream, error) {
	var request struct {
		Endpoint string          `json:"endpoint"`
		Payload  json.RawMessage `json:"payload"`
	}
	if err := decodeArgs(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if request.Endpoint == "" {
		return nil, fail(CodeBadRequest, "unary request is missing endpoint")
	}
	inner, err := envelopeArgs(request.Payload)
	if err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	value, err := s.unary(request.Endpoint, inner)
	if err != nil {
		var failure *mux.Failure
		if !errors.As(err, &failure) {
			failure = fail(CodeInternal, err.Error())
		}
		if failure.Details == nil {
			failure.Details = map[string]any{}
		}
		item, encodeErr := encodeValue(map[string]any{"ok": false, "error": failure})
		if encodeErr != nil {
			return nil, fail(CodeInternal, encodeErr.Error())
		}
		return valueStream(item), nil
	}
	item, err := encodeValue(map[string]any{"ok": true, "value": value})
	if err != nil {
		return nil, fail(CodeInternal, err.Error())
	}
	return valueStream(item), nil
}

// envelopeArgs validates the `{"args": {...}}` wire envelope every Remote
// request uses and returns the inner args object.
func envelopeArgs(payload []byte) (json.RawMessage, error) {
	if len(payload) == 0 {
		return nil, errors.New("request payload is empty")
	}
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(payload, &envelope); err != nil {
		return nil, fmt.Errorf("request payload is not an object: %w", err)
	}
	if len(envelope) != 1 {
		return nil, errors.New("request payload must contain exactly one args field")
	}
	args, ok := envelope["args"]
	if !ok {
		return nil, errors.New("request payload must contain exactly one args field")
	}
	trimmed := strings.TrimSpace(string(args))
	if !strings.HasPrefix(trimmed, "{") {
		return nil, errors.New("request args must be an object")
	}
	return args, nil
}

// decodeRequest unwraps the single positional parameter the typed Remote client
// sends for one-argument methods (`{"request": {...}}`) and decodes it. A
// missing wrapper is an error so a shape change can never be mistaken for an
// empty request.
func decodeRequest(args json.RawMessage, target any) error {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(args, &envelope); err != nil {
		return fmt.Errorf("request args are not an object: %w", err)
	}
	raw, ok := envelope["request"]
	if !ok || len(envelope) != 1 {
		return errors.New("request args must contain exactly one request field")
	}
	return decodeArgs(raw, target)
}

// decodeArgs unmarshals one args object.
func decodeArgs(args json.RawMessage, target any) error {
	decoder := json.NewDecoder(strings.NewReader(string(args)))
	if err := decoder.Decode(target); err != nil {
		return fmt.Errorf("invalid request args: %w", err)
	}
	return nil
}

func (s *Service) unimplemented(endpoint string) error {
	s.logf("unimplemented endpoint %q", endpoint)
	return fail(CodeUnimplemented, fmt.Sprintf("endpoint %q is not implemented by dsh-go", endpoint))
}

// fail builds a structured wire failure.
func fail(code, message string) *mux.Failure {
	return &mux.Failure{Code: code, Message: message, Details: map[string]any{}}
}

// notFound reports an unknown session id, carrying it in details the way the
// client's session/not-found error expects.
func notFound(sessionID string) error {
	return &mux.Failure{
		Code:    CodeNotFound,
		Message: fmt.Sprintf("session %s does not exist", sessionID),
		Details: map[string]any{"sessionId": sessionID},
	}
}

func (s *Service) logf(format string, args ...any) {
	if s.cfg.Logf != nil {
		s.cfg.Logf(format, args...)
	}
}

// address is SessionAddress.
type address struct {
	Kind            string `json:"kind"`
	SessionID       string `json:"sessionId,omitempty"`
	ParentSessionID string `json:"parentSessionId,omitempty"`
	ChildSessionID  string `json:"childSessionId,omitempty"`
	Mode            string `json:"mode,omitempty"`
}

// resolveAddress opens the session one page or follow request names.
func (s *Service) resolveAddress(value address) (*session.Session, error) {
	switch value.Kind {
	case "", "session":
		if strings.TrimSpace(value.SessionID) == "" {
			return nil, fail(CodeBadRequest, "address is missing sessionId")
		}
		return s.openSession(value.SessionID)
	case "subagent":
		return nil, fail(CodeUnimplemented, "subagent sessions are not implemented by dsh-go")
	}
	return nil, fail(CodeBadRequest, fmt.Sprintf("unsupported session address kind %q", value.Kind))
}

func (s *Service) openSession(id string) (*session.Session, error) {
	if strings.TrimSpace(id) == "" {
		return nil, fail(CodeBadRequest, "sessionId is required")
	}
	opened, err := s.cfg.Store.Open(id)
	if err != nil {
		if errors.Is(err, session.ErrNotFound) {
			return nil, notFound(id)
		}
		return nil, fail(CodeInternal, err.Error())
	}
	return opened, nil
}

// turnWindow is SessionPageRequest.turnWindow.
type turnWindow struct {
	MinMessages int `json:"minMessages"`
	MinTurns    int `json:"minTurns"`
}

// pageRequest is SessionPageRequest.
type pageRequest struct {
	Address     address     `json:"address"`
	ThroughSeq  *int64      `json:"throughSeq"`
	BeforeSeq   *int64      `json:"beforeSeq"`
	MaxMessages int         `json:"maxMessages"`
	TurnWindow  *turnWindow `json:"turnWindow"`
}

func (request pageRequest) pageRequest() session.PageRequest {
	out := session.PageRequest{MaxMessages: request.MaxMessages}
	if request.BeforeSeq != nil {
		out.BeforeSeq = request.BeforeSeq
	}
	if request.TurnWindow != nil {
		out.TurnWindow = &session.TurnWindow{
			MinMessages: request.TurnWindow.MinMessages,
			MinTurns:    request.TurnWindow.MinTurns,
		}
	}
	return out
}

// pageOf slices one window out of the durable log.
func pageOf(request pageRequest, events []session.Event) session.Page {
	through := int64(-1)
	if len(events) > 0 {
		through = events[len(events)-1].Seq
	}
	if request.ThroughSeq != nil {
		through = *request.ThroughSeq
	}
	options := request.pageRequest()
	options.ThroughSeq = through
	return session.PageEvents(events, options)
}

// draining reports whether new sessions are refused, and is false when no hook
// is installed: a host that cannot shut down gracefully never drains.
func (s *Service) draining() bool {
	return s != nil && s.cfg.Draining != nil && s.cfg.Draining()
}
