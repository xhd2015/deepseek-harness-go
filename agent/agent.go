// Package agent runs one chat turn at a time per session on top of the raw
// session event log and the llm client.
package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/schedule"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// DefaultSystemPrompt is the instruction sent ahead of the transcript.
const DefaultSystemPrompt = "You are a helpful assistant. Answer the user directly and concisely."

// ContentPart is one prompt content part.
type ContentPart struct {
	Type      string `json:"type"`
	Text      string `json:"text,omitempty"`
	MediaType string `json:"mediaType,omitempty"`
	// Data is the caller's bytes on the way in; the log never keeps them. An
	// image whose bytes are stored carries AttachmentID instead.
	Data string `json:"data,omitempty"`
	Name string `json:"name,omitempty"`
	// AttachmentID records the content-addressed store entry holding the bytes,
	// `sha256:<hex>`. This is the form the durable history keeps, so a later
	// turn reads the image without re-inlining it.
	AttachmentID string `json:"attachmentId,omitempty"`
}

// TextContent returns the concatenated text parts.
func TextContent(parts []ContentPart) string {
	var builder strings.Builder
	for _, part := range parts {
		if part.Type == "text" && part.Text != "" {
			if builder.Len() > 0 {
				builder.WriteString("\n\n")
			}
			builder.WriteString(part.Text)
		}
	}
	return builder.String()
}

// Config configures the runner.
type Config struct {
	// Client is the legacy single-route client. It is used for every catalog
	// route when Clients is nil, which keeps tests and single-model setups
	// working.
	Client *llm.Client
	// Clients maps "<provider>\x00<model>" to the client that speaks its wire
	// protocol and endpoint.
	Clients map[string]*llm.Client
	// Catalog is the model surface the runner may route to. A nil catalog is
	// synthesized from Provider/Model/ReasoningEffort.
	Catalog *modelconfig.Catalog
	// AwaitCatalog, when set, blocks until the catalog is as complete as its
	// source can make it — the runtime listing's first probe in this host. DSH
	// awaits its live catalog on every route-touching path
	// (`awaitLiveCatalog` in packages/llm/llm-pi-ai/src/live-catalog.ts, called
	// from listModels, resolveModel and prepareCall); without one here a turn that
	// begins during boot resolves against the static snapshot and can name a model
	// whose client does not exist yet. A nil hook means the catalog is already
	// final, which is the static-only case.
	AwaitCatalog    func(ctx context.Context) error
	Provider        string
	Model           string
	ReasoningEffort string
	// PermissionPreset is the gear a new session starts in. Empty keeps the
	// composed default (session.DefaultPermission()). A host seeds it from the
	// deployment's stored default, and SetDefaultPermissionPreset replaces it
	// when the page changes that default.
	PermissionPreset string
	SandboxMode      string
	ApprovalPolicy   string
	SystemPrompt     string
	// Compaction configures the pressure-driven compaction of long sessions. Nil
	// leaves it off, which is what a caller that manages its own window wants.
	Compaction *CompactionConfig
	// Schedule is the Host's scheduled-task service. Nil leaves the four schedule
	// tools unregistered, the way a composition that mounts no service offers none.
	Schedule *schedule.Service
	// Store opens a session by id for work that has no handle in hand, such as a
	// manual compaction request. Nil disables the manual path.
	Store *session.Store
	// Skills is the catalog the skill tool may load from.
	Skills []SkillDefinition
	// ResolveSkills re-resolves the catalog for a session whose cwd differs from
	// the boot directory. Nil keeps the boot-time catalog.
	ResolveSkills func(cwd string) []SkillDefinition
	// ToolRoot is the fallback workspace for tool calls whose session has no
	// recorded cwd, and the directory validated at startup. It does not limit
	// reads. Empty uses the process working directory.
	ToolRoot string
	// DSHHome is the harness home exported to bash children as DSH_HOME.
	// Empty omits the variable.
	DSHHome string
	// HarnessSource is the implementation checkout this deployment runs, named
	// in the runtime context. It is a deployment fact the launcher supplies: a
	// Go binary's module path is not a filesystem location, so deriving one
	// here would point the model at a directory that may not exist. Empty omits
	// the section.
	HarnessSource string
	// WebSurfaceURL is the Web GUI this deployment serves, named in the runtime
	// context. Empty omits the section for the same reason: the GUI a person
	// sees may be another process in front of this backend, and only the
	// launcher knows which.
	WebSurfaceURL string
	// DisableHarnessContext drops both deployment sections, the way DSH's
	// `DSH_WEB_OPEN=1` disables its harness-dev-context row
	// (packages/bundle/web-app/cordis.patch.yml:241).
	DisableHarnessContext bool
	// TimeContext configures the per-step clock reading. Zero values keep DSH's
	// defaults: one reading every ten minutes in the process zone.
	TimeContext TimeContextConfig
	// ModelsPath is the patch file the catalog was loaded from. Empty means the
	// catalog came from the single-route fallback.
	ModelsPath string
	// Prune is the tool-result pruner policy. Zero fields keep DSH's defaults
	// (8192 chars kept as output, 4096 from the head, 1024 from the tail).
	Prune PruneConfig
	// RetryPolicy is the provider retry policy for model calls. Zero values fall
	// back to llm.DefaultRetryPolicy(), which is DSH's factory policy.
	RetryPolicy llm.RetryPolicy
	// DisableTitleProvider turns off the model-backed session title, leaving the
	// deterministic placeholder written from the first message. The provider is on
	// by default because DSH ships it in its base composition.
	DisableTitleProvider bool
	// QuestionMode selects the model-facing ask_user_question schema, mirroring
	// DSH's tool-ask-user row: "legacy" blocks until the page answers, "timed"
	// waits a foreground window and then lets the turn continue. Empty keeps DSH's
	// default, the blocking schema.
	QuestionMode string
	// QuestionTimeout is the timed schema's default foreground window. Zero keeps
	// DSH's 120 seconds.
	QuestionTimeout time.Duration
	Logf            func(format string, args ...any)
}

// maxOverflowRetries bounds the context-overflow recovery DSH also defaults to 1.
const maxOverflowRetries = 1

// Surface is one immutable routing snapshot: the catalog and the clients built
// for it.
//
// They are one value on purpose. A background refresh replaces whole providers,
// so a catalog that gained a model while the client map did not is a route the
// page offers and the runner cannot call. Nothing in this type is mutated after
// construction; a refresh installs a new Surface and running turns keep the one
// they already resolved.
type Surface struct {
	catalog *modelconfig.Catalog
	clients map[string]*llm.Client
}

// NewSurface pairs a catalog with its clients.
func NewSurface(catalog *modelconfig.Catalog, clients map[string]*llm.Client) *Surface {
	return &Surface{catalog: catalog, clients: clients}
}

// Catalog is the routing catalog this snapshot holds.
func (s *Surface) Catalog() *modelconfig.Catalog {
	if s == nil {
		return nil
	}
	return s.catalog
}

// snapshot reads the current surface. The pointer load is the only synchronization
// a reader needs: every field behind it was written before the store.
func (r *Runner) snapshot() *Surface { return r.surface.Load() }

// PromptRequest is one accepted prompt.
type PromptRequest struct {
	Session        *session.Session
	Content        []ContentPart
	RPCID          string
	ClientTimeZone string
	// Source replaces the default user-message source. Background-job
	// completion notices use it to identify themselves as tool-jobs notices.
	Source map[string]any
	// Continuation opens a turn without appending a user message. History
	// injection and editing use it to let the agent act on committed events.
	Continuation bool
	// Mode is where a prompt goes when the session is already running: "queue"
	// (the default) waits for the next turn, "steer" is inserted at the current
	// turn's next step boundary. DSH keeps the same two queues
	// (packages/core/agent-loop/src/inbox.ts).
	Mode string
	// MessageID is the id this prompt is committed under. A queued prompt gets
	// one when it is accepted, before it is visible in the transcript, so a
	// reader can follow the queue row to the message it becomes instead of
	// matching on text.
	MessageID string
	// fromInbox marks a prompt that was already recorded and claimed, so the turn
	// it opens does not queue it a second time.
	fromInbox bool
}

// Runner serializes turns per session.
type Runner struct {
	cfg Config

	// surface is the routed catalog together with the clients built for it,
	// replaced as one value. Splitting them is what let a refreshed catalog name a
	// model the old client map had never heard of, and the next turn failed with
	// "no client configured" for a route the page had just offered.
	surface atomic.Pointer[Surface]
	// compactionRules is the caller-configured rule pair, swapped atomically so a
	// running turn measures one consistent policy.
	compactionRules atomic.Pointer[CompactionRules]
	// defaultPermission is the gear a session with no permission records starts
	// in, swapped atomically because the page can change it while turns run. Nil
	// means the composed default (session.DefaultPermission()).
	defaultPermission atomic.Pointer[session.PermissionState]
	tools             *ToolExecutor
	// appendToolCallEvent writes one tool/call row. Nil appends directly to the
	// session; a test replaces it to make the write fail at a chosen call, which
	// is the state a disk-full append leaves behind.
	appendToolCallEvent func(sess *session.Session, data map[string]any) (session.Event, error)

	mu             sync.Mutex
	cancels        map[string]context.CancelCauseFunc
	onStatus       func(sessionID string, running bool)
	pendingNotices map[string][]string
	waking         map[string]bool
	// pendingFollowup marks a session whose next turn is already committed to the
	// log. The follow-up must start only after the current turn has fully unwound,
	// because Start refuses a session that is still running.
	pendingFollowup map[string]bool
	// paused marks a session whose last turn was suspended rather than stopped.
	paused map[string]bool
	// instructionCache keeps the last read of each instruction file per session, so
	// a step that changes nothing costs one stat per candidate instead of a read
	// of every one. A cache entry is keyed by scope and validated by path, size and
	// modification time, which is the same version a filesystem reports.
	instructionCache map[string]cachedInstruction
	// stepTouches records the files this step's tools touched successfully, so the
	// instruction chain can reach a subdirectory's AGENTS.md that the working
	// directory alone would never name. DSH keeps the same set
	// (agent-instructions: FILE_TOUCH_TOOL_NAMES) and consumes it once per step.
	stepTouches map[string][]string
	// pausePending marks a session that asked to suspend at its next checkpoint
	// rather than immediately: a graceful shutdown waits for the tool it cannot
	// interrupt and for the response it cannot un-read.
	pausePending map[string]bool
	// handingOff marks a session whose turn a graceful shutdown is passing to the
	// next process. The turn stops without closing its step, and the tool-result
	// backfill skips it: a result written there would end the call on disk and the
	// next process could not resume the wait it inherits.
	handingOff map[string]bool
	// maintenance marks a session whose agent is busy with work that opens no turn.
	maintenance        map[string]bool
	maintenanceCancels map[string]context.CancelCauseFunc
	// maintenanceWake latches prompt/notice wakes during maintenance, the Go
	// counterpart of DSH's maintenance.wakeRequested. It is consumed when the
	// maintenance job settles (success or failure), after which queued input opens
	// the next turn.
	maintenanceWake map[string]bool
	// approvals carries pending escalation questions between a tool call and the
	// page that answers it.
	approvals *approvalGate
	// answerer, when set, decides approvals in-process instead of waiting for the
	// page. Nil means the page owns the decision.
	answerer func(ApprovalRequest) ApprovalOutcome
	// notifyApproval tells the page a question is waiting.
	notifyApproval func(ApprovalRequest)
	// withdrawApproval tells the page a question is no longer waiting.
	withdrawApproval func(ApprovalRequest, ApprovalOutcome)
	// approvalWait is the source's approval window: zero waits indefinitely (the
	// default, and DSH's behaviour); a positive window ends an unanswered ask as
	// `unavailable`.
	approvalWait time.Duration
	// approvalWaitBySession overrides the window for one session. Absent means the
	// session follows the source default.
	approvalWaitBySession map[string]time.Duration
	// questions carries the asks in flight between a tool call and the page, so a
	// waterfall answer reaches the call that asked. The set is small on purpose: an
	// entry lives exactly as long as its call, and a question that outlived its call
	// is answered through the session's projection instead.
	questions *questionGate
	// yields wakes the calls blocked in this session when a steer arrives. It is
	// the one signal a running step can act on mid-step; see agent/yield.go.
	yields *yieldSignals
	// notifyQuestion shows one ask to the page. Nil means this deployment cannot
	// ask, so the call fails closed instead of waiting for nobody.
	notifyQuestion func(QuestionRequest)
	// withdrawQuestion tells the page an ask is no longer waiting, whatever ended it.
	withdrawQuestion func(QuestionRequest, QuestionReply)
}

// New builds a runner.
func New(cfg Config) *Runner {
	// A new session starts where DSH's web/base bundle does. Starting wider would
	// be a drift in the unsafe direction: the user would be told nothing and a
	// workspace-write profile would silently not apply.
	if cfg.PermissionPreset == "" {
		cfg.PermissionPreset = session.PresetWorkspaceWrite
	}
	if cfg.SandboxMode == "" {
		cfg.SandboxMode = session.SandboxWorkspaceWrite
	}
	if cfg.ApprovalPolicy == "" {
		cfg.ApprovalPolicy = session.ApprovalAsk
	}
	if cfg.SystemPrompt == "" {
		cfg.SystemPrompt = DefaultSystemPrompt
	}
	tools := NewToolExecutor(cfg.ToolRoot)
	tools.SetPolicy(cfg.PermissionPreset, cfg.SandboxMode)
	tools.SetApproval(cfg.ApprovalPolicy)
	initialPermission := session.PermissionState{
		Preset:   cfg.PermissionPreset,
		Sandbox:  cfg.SandboxMode,
		Approval: cfg.ApprovalPolicy,
	}
	// A widened retry is the one path that may reach outside the workspace, and it
	// must be a user decision. The hook closes over the runner so the ask lands on
	// the session's own log.
	var runner *Runner
	tools.askApproval = func(ctx context.Context, inv ToolInvocation, requested, effective, command string) ApprovalOutcome {
		if runner == nil || inv.Session == nil {
			// No session to record the pair on: fail closed rather than grant.
			return ApprovalUnavailable
		}
		return runner.requestApproval(ctx, inv.Session, requested, effective, inv, command)
	}
	// A question is the same shape of decision: the call waits, the page answers,
	// and the wait belongs to the caller rather than to the notifier.
	tools.askQuestion = func(inv ToolInvocation, items []QuestionItem, timed bool, timeout time.Duration) (QuestionReply, error) {
		if runner == nil || inv.Session == nil {
			return QuestionReply{}, ErrQuestionNoPage
		}
		return runner.askQuestion(inv.Session, inv.CallID, items, timed, timeout)
	}
	tools.SetQuestionMode(cfg.QuestionMode, cfg.QuestionTimeout)
	tools.SetSchedule(cfg.Schedule)
	tools.SetDSHHome(cfg.DSHHome)
	// Skills are resolved once per runner: a load must not walk the directories
	// again on every tool call, and a catalog that changes mid-session would make
	// the model's earlier choices look wrong.
	tools.SetSkills(cfg.Skills)
	if cfg.ToolRoot != "" && tools.InitError() != nil && cfg.Logf != nil {
		cfg.Logf("tools disabled: %v", tools.InitError())
	}
	if cfg.Provider == "" {
		cfg.Provider = "deepseek"
	}
	catalog := cfg.Catalog
	if catalog == nil {
		catalog = modelconfig.Single(cfg.Provider, cfg.Model, cfg.ReasoningEffort)
	}
	if selection, err := catalog.Resolve(modelconfig.Selection{
		Provider:        cfg.Provider,
		Model:           cfg.Model,
		ReasoningEffort: cfg.ReasoningEffort,
	}); err == nil {
		cfg.Provider = selection.Provider
		cfg.Model = selection.Model
		cfg.ReasoningEffort = selection.ReasoningEffort
	} else {
		cfg.Provider = catalog.Default.Provider
		cfg.Model = catalog.Default.Model
		cfg.ReasoningEffort = catalog.Default.ReasoningEffort
	}
	clients := cfg.Clients
	if clients == nil {
		clients = map[string]*llm.Client{}
	}
	if cfg.Client != nil && len(clients) == 0 {
		for _, provider := range catalog.Providers {
			for _, model := range provider.Models {
				clients[routeKey(provider.ID, model.ID)] = cfg.Client
			}
		}
	}
	// The approval hook closes over the runner, so the runner has to exist before
	// the hook can be used. Building it first and assigning here is what makes an
	// escalation reach the page instead of failing closed forever.
	created := &Runner{
		cfg:                cfg,
		tools:              tools,
		cancels:            map[string]context.CancelCauseFunc{},
		paused:             map[string]bool{},
		maintenance:        map[string]bool{},
		maintenanceCancels: map[string]context.CancelCauseFunc{},
		maintenanceWake:    map[string]bool{},
		pendingNotices:     map[string][]string{},
		pendingFollowup:    map[string]bool{},
		approvals:          newApprovalGate(),
		approvalWait:       0,
		questions:          newQuestionGate(),
		yields:             newYieldSignals(),
		waking:             map[string]bool{},
	}
	created.surface.Store(NewSurface(catalog, clients))
	created.defaultPermission.Store(&initialPermission)
	if cfg.Compaction != nil {
		created.compactionRules.Store(&CompactionRules{
			Percent:        cfg.Compaction.ThresholdRatio,
			AbsoluteTokens: cfg.Compaction.AbsoluteThresholdTokens,
		})
	}
	// The steer hook closes over the runner for the same reason the approval hook
	// does: the signal belongs to the session's runner, not to the executor.
	tools.yieldWait = created.registerYieldWait
	runner = created
	return created
}

// Catalog returns the model catalog this runner routes over.
func (r *Runner) Catalog() *modelconfig.Catalog { return r.snapshot().Catalog() }

// History is the model-visible transcript this session would be sent, which is
// what a surface verifying "did the model see this" must read. Exported for
// tests and for hosts that render the projection themselves.
func (r *Runner) History(sess *session.Session) []llm.Message { return r.history(sess) }

// ModelsPath returns the patch file the catalog was loaded from, or "" when it
// came from the single-route fallback.
func (r *Runner) ModelsPath() string { return r.cfg.ModelsPath }

// ReplaceSurface installs a new routing snapshot after a successful refresh.
//
// The catalog and its clients arrive together because a reader resolves both
// from one load; replacing them separately would let a turn read a new catalog
// against an old client map. Running turns keep the snapshot they already
// resolved, which is why a model switch takes effect at the next step boundary
// rather than mid-request.
func (r *Runner) ReplaceSurface(surface *Surface) {
	if surface == nil {
		return
	}
	r.surface.Store(surface)
}

// SetAwaitCatalog installs the hook a turn awaits before it resolves a route.
//
// It lives behind a setter rather than in Config because the host builds the
// runtime listing after the runner: the controller's first probe is wired to the
// runner's surface, so the runner has to exist before there is anything to wait
// on. A nil hook leaves resolve() reading whatever surface is installed, which is
// the static-only case.
func (r *Runner) SetAwaitCatalog(fn func(ctx context.Context) error) {
	r.mu.Lock()
	r.cfg.AwaitCatalog = fn
	r.mu.Unlock()
}

// awaitCatalog runs the installed hook, if any.
//
// The read is guarded because the host installs the hook after construction while
// turns may already be running; reading r.cfg.AwaitCatalog directly from the turn
// path raced that assignment.
func (r *Runner) awaitCatalog(ctx context.Context) error {
	r.mu.Lock()
	hook := r.cfg.AwaitCatalog
	r.mu.Unlock()
	if hook == nil {
		return nil
	}
	return hook(ctx)
}

// ReplaceCatalog keeps the older two-argument form working for a host that has a
// catalog and clients in hand.
func (r *Runner) ReplaceCatalog(catalog *modelconfig.Catalog, clients map[string]*llm.Client) {
	r.ReplaceSurface(NewSurface(catalog, clients))
}

// Model returns the configured model name.
func (r *Runner) Model() string { return r.cfg.Model }

// Provider returns the configured provider name.
func (r *Runner) Provider() string { return r.cfg.Provider }

// ReasoningEffort returns the configured reasoning effort, empty when unset.
func (r *Runner) ReasoningEffort() string { return r.cfg.ReasoningEffort }

// Busy reports whether the session is running a turn.
func (r *Runner) Busy(sessionID string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	_, ok := r.cancels[sessionID]
	return ok
}

// SetOnStatus installs the callback that observes per-session running-state
// transitions. It must be set before turns start.
func (r *Runner) SetOnStatus(callback func(sessionID string, running bool)) {
	r.mu.Lock()
	r.onStatus = callback
	r.mu.Unlock()
}

// Start begins a turn in the background. It reports false only when the prompt
// could not be accepted at all. A session already running a turn or held by a
// maintenance job accepts the prompt into its durable inbox and returns true; the
// queued message opens the next turn when that activity settles.
func (r *Runner) Start(parent context.Context, req PromptRequest) bool {
	id := req.Session.ID()
	// A caller may still point at a handle the store has closed while it held
	// it — the idle sweep closes a session that was idle for IdleTTL, and a job
	// notice or a late answer still names that session by its old pointer.
	// Reopen the session by id before reserving a turn: a closed handle cannot
	// record the preamble, and the turn would be refused for a reason that is
	// neither the user's nor a real failure.
	if r.cfg.Store != nil {
		if opened, err := r.cfg.Store.Open(id); err == nil {
			req.Session = opened
		} else if req.Session.Closed() {
			r.logf("session %s: reopen closed session: %v", id, err)
		}
	}
	r.mu.Lock()
	if req.RPCID != "" && r.promptAlreadyAccepted(req.Session, req.RPCID) {
		r.mu.Unlock()
		return true
	}
	if _, running := r.cancels[id]; running {
		// Busy is not an error: the prompt waits in the queue its mode names, the
		// way DSH's inbox does. The turn claims it at its next boundary.
		if err := r.enqueue(req.Session, req); err != nil {
			r.logf("session %s: enqueue prompt: %v", id, err)
			r.mu.Unlock()
			return false
		}
		r.mu.Unlock()
		return true
	}
	if r.maintenance[id] {
		// Maintenance owns the agent until it settles. A prompt waits in the inbox
		// and the release wakes it; a continuation has no durable message to queue,
		// so it is latched for the wake pass instead.
		r.maintenanceWake[id] = true
		if req.Continuation {
			r.mu.Unlock()
			return false
		}
		// No turn is running, so there is no step to join: a steer waits as the
		// next turn's message, exactly like a queued prompt.
		if req.Mode == QueueNextStep {
			req.Mode = QueueNextTurn
		}
		if err := r.enqueue(req.Session, req); err != nil {
			r.logf("session %s: enqueue prompt during maintenance: %v", id, err)
			r.mu.Unlock()
			return false
		}
		r.mu.Unlock()
		return true
	}
	ctx, cancel := context.WithCancelCause(parent)
	r.cancels[id] = cancel
	req.Session.SetBusy(true)
	r.notifyStatusLocked(id, true)

	// The session's opening rows precede the first prompt's queue row, the way DSH
	// records them when the session is created rather than at its first turn.
	if err := r.ensurePreamble(req.Session); err != nil {
		r.logf("session %s: preamble: %v", id, err)
		delete(r.cancels, id)
		req.Session.SetBusy(false)
		r.notifyStatusLocked(id, false)
		r.mu.Unlock()
		return false
	}
	// The prompt is recorded before the turn opens and taken back out as the
	// turn's first claim: a queue row, then the claim that moves it into the
	// transcript. Recording it here rather than in the goroutine below is what
	// keeps arrival order when a second prompt lands in the same instant.
	if !req.Continuation {
		// Nothing is running, so there is no step to join: a steer is delivered as
		// the prompt that opens the turn.
		if req.Mode == QueueNextStep {
			req.Mode = QueueNextTurn
		}
		if err := r.enqueue(req.Session, req); err != nil {
			r.logf("session %s: enqueue prompt: %v", id, err)
			delete(r.cancels, id)
			req.Session.SetBusy(false)
			r.notifyStatusLocked(id, false)
			r.mu.Unlock()
			return false
		}
	}
	r.mu.Unlock()
	r.launchTurn(ctx, req)
	return true
}

// launchTurn runs the reserved turn and leaves the session idle afterwards. The
// wake pass drains input that arrived during the race between the turn's last
// queue read and its release, or starts the notice/follow-up turn that was
// latched behind it.
func (r *Runner) launchTurn(ctx context.Context, req PromptRequest) {
	id := req.Session.ID()
	go func() {
		stopQueue := false
		defer func() {
			r.mu.Lock()
			delete(r.cancels, id)
			delete(r.pausePending, id)
			req.Session.SetBusy(false)
			r.notifyStatusLocked(id, false)
			r.mu.Unlock()
			if !stopQueue {
				if ctx.Err() == nil {
					r.wakeAfterIdle(req.Session)
				} else {
					// A paused or cancelled turn keeps its inbox for the reader; only
					// the non-prompt wake paths (notices, committed follow-ups) run.
					r.wakeIdle(req.Session)
				}
			}
		}()
		stopQueue = r.run(ctx, req)
	}()
}

// inboxHasPending reports whether the session's durable inbox holds input that
// still owes a turn.
func (r *Runner) inboxHasPending(sess *session.Session) bool {
	state, err := r.inboxState(sess)
	if err != nil {
		return false
	}
	return len(state.NextTurn) > 0 || len(state.NextStep) > 0
}

// wakeAfterIdle resumes the work a settled turn or maintenance job may have
// latched: a queued prompt first, then the notice/follow-up path.
func (r *Runner) wakeAfterIdle(sess *session.Session) {
	if sess == nil {
		return
	}
	id := sess.ID()
	r.mu.Lock()
	if _, running := r.cancels[id]; running || r.maintenance[id] || r.waking[id] {
		r.mu.Unlock()
		return
	}
	r.mu.Unlock()
	if r.inboxHasPending(sess) {
		r.startQueuedTurn(sess)
		return
	}
	r.wakeIdle(sess)
}

// startQueuedTurn opens one turn for input that is already durable in the
// session's inbox. It is the release point of maintenance and the safety net
// for a queue message that landed after a turn read the queue empty.
func (r *Runner) startQueuedTurn(sess *session.Session) {
	id := sess.ID()
	r.mu.Lock()
	if _, running := r.cancels[id]; running || r.maintenance[id] || r.waking[id] {
		r.mu.Unlock()
		return
	}
	state, err := r.inboxState(sess)
	if err != nil || (len(state.NextTurn) == 0 && len(state.NextStep) == 0) {
		r.mu.Unlock()
		return
	}
	var req PromptRequest
	if len(state.NextTurn) > 0 {
		claimed, ok, claimErr := r.claimNextTurnPrompt(sess)
		if claimErr != nil {
			r.logf("session %s: claim queued prompt: %v", id, claimErr)
			r.mu.Unlock()
			return
		}
		if ok {
			req = promptFromInboxMessage(sess, claimed)
		}
	}
	if req.Session == nil {
		// Only steered input is waiting: the turn claims it at its first step and
		// opens as a continuation, with no opening prompt of its own.
		req = PromptRequest{Session: sess, Continuation: true}
	}
	ctx, cancel := context.WithCancelCause(context.Background())
	r.cancels[id] = cancel
	sess.SetBusy(true)
	r.notifyStatusLocked(id, true)
	r.mu.Unlock()
	r.launchTurn(ctx, req)
}

// notifyStatusLocked reports one transition while the runner lock serializes
// it against adjacent turns, so a stale false can never overtake a true.
func (r *Runner) notifyStatusLocked(sessionID string, running bool) {
	if r.onStatus != nil {
		r.onStatus(sessionID, running)
	}
}

// Cancel aborts a running turn or a maintenance job and reports whether either
// was active. The durable inbox is kept, so a prompt waiting behind the stopped
// activity runs once the runner settles.
func (r *Runner) Cancel(sessionID string) bool {
	r.mu.Lock()
	cancel, ok := r.cancels[sessionID]
	if !ok {
		cancel, ok = r.maintenanceCancels[sessionID]
	}
	r.mu.Unlock()
	if !ok {
		return false
	}
	cancel(errUserCancel)
	return true
}

// Close aborts every running turn.
func (r *Runner) Close() {
	r.mu.Lock()
	pending := r.cancels
	r.cancels = map[string]context.CancelCauseFunc{}
	maintenance := r.maintenanceCancels
	r.maintenanceCancels = map[string]context.CancelCauseFunc{}
	r.maintenanceWake = map[string]bool{}
	r.instructionCache = nil
	r.stepTouches = nil
	r.mu.Unlock()
	for _, cancel := range pending {
		cancel(errDisposed)
	}
	for _, cancel := range maintenance {
		cancel(errDisposed)
	}
	r.tools.closeJobs()
}

// SetDefaultPermissionPreset is the deployment default a session with no
// permission records starts in, as the settings page wrote it. An empty or
// unknown name falls back to the composed default; a session that already
// recorded a gear is never rewritten, so the next session is the one that
// moves.
func (r *Runner) SetDefaultPermissionPreset(preset string) {
	preset = strings.TrimSpace(preset)
	spec, ok := session.PresetNamed(preset)
	if !ok {
		r.defaultPermission.Store(nil)
		return
	}
	state := session.PermissionState{
		Preset:   spec.Name,
		Sandbox:  spec.Sandbox,
		Approval: spec.Approval,
	}
	r.defaultPermission.Store(&state)
}

// DefaultPermission is the gear a session with no permission records starts
// in: the deployment default when one is set, otherwise the composed default.
func (r *Runner) DefaultPermission() session.PermissionState {
	if state := r.defaultPermission.Load(); state != nil {
		return *state
	}
	return session.DefaultPermission()
}

func (r *Runner) ensurePreamble(sess *session.Session) error {
	seen := map[string]bool{}
	for _, event := range sess.Events(session.EventPermissionPreset, session.EventSandboxMode, session.EventApprovalPolicy, session.EventModelSelection) {
		seen[event.Type] = true
	}
	// A session with no permission records starts in the deployment default. A
	// session that recorded any of the three keeps that gear: the facts it is
	// missing come from its own fold, never from the current default, or
	// changing the default would move a session a reader already chose.
	permission := r.DefaultPermission()
	if seen[session.EventPermissionPreset] || seen[session.EventSandboxMode] || seen[session.EventApprovalPolicy] {
		permission = session.FoldPermission(sess.Events(session.EventPermissionPreset, session.EventSandboxMode, session.EventApprovalPolicy))
	}
	steps := []struct {
		typ  string
		data any
	}{
		{session.EventPermissionPreset, map[string]any{"preset": permission.Preset}},
		{session.EventSandboxMode, map[string]any{"mode": permission.Sandbox}},
		{session.EventApprovalPolicy, map[string]any{"policy": permission.Approval}},
	}
	for _, step := range steps {
		if seen[step.typ] {
			continue
		}
		if _, err := sess.Append(step.typ, step.data); err != nil {
			return err
		}
	}
	// Older sessions predate the model catalog. Give them a valid selection
	// instead of leaving the composer stuck on an unusable route.
	catalog := r.Catalog()
	if _, err := catalog.Resolve(modelconfig.Selection{
		Provider:        selectionProvider(sess),
		Model:           selectionModel(sess),
		ReasoningEffort: selectionEffort(sess),
	}); err != nil || !seen[session.EventModelSelection] {
		selection := catalog.Default
		// An empty catalog has no default to give: writing provider "" would
		// record an unusable selection. A later turn, once routes exist, fills it.
		if _, err := catalog.Resolve(selection); err != nil {
			return nil
		}
		if _, err := sess.Append(session.EventModelSelection, session.ModelSelection{
			Provider:        selection.Provider,
			Model:           selection.Model,
			ReasoningEffort: selection.ReasoningEffort,
		}); err != nil {
			return err
		}
	}
	return nil
}

// currentSelection reads the last selection that this catalog can serve.
func (r *Runner) currentSelection(sess *session.Session) modelconfig.Selection {
	var (
		selection modelconfig.Selection
		seq       int64 = -1
	)
	catalog := r.Catalog()
	for _, event := range sess.Events(session.EventModelSelection) {
		if event.Type != session.EventModelSelection || event.Seq <= seq {
			continue
		}
		var stored session.ModelSelection
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			continue
		}
		candidate := modelconfig.Selection{
			Provider:        stored.Provider,
			Model:           stored.Model,
			ReasoningEffort: stored.ReasoningEffort,
		}
		if _, err := catalog.Resolve(candidate); err != nil {
			continue
		}
		selection, seq = candidate, event.Seq
	}
	if seq >= 0 {
		return selection
	}
	return catalog.Default
}

// resolve reads one snapshot for both halves of the answer.
//
// The catalog and the client map come from the same load on purpose: a refresh
// that installed a new provider while a reader still held the old map would
// report "no client configured" for a model the catalog had just listed.
func (r *Runner) resolve(selection modelconfig.Selection) (modelconfig.Route, *llm.Client, error) {
	surface := r.snapshot()
	if surface == nil || surface.Catalog() == nil {
		return modelconfig.Route{}, nil, fmt.Errorf("no model catalog configured")
	}
	route, err := surface.Catalog().Resolve(selection)
	if err != nil {
		return modelconfig.Route{}, nil, err
	}
	client := surface.clients[routeKey(route.Provider, route.Model)]
	if client == nil {
		return modelconfig.Route{}, nil, fmt.Errorf("no client configured for %s/%s", route.Provider, route.Model)
	}
	return route, client, nil
}

func routeKey(provider, model string) string { return provider + "\x00" + model }

func selectionProvider(sess *session.Session) string { return lastSelection(sess).Provider }
func selectionModel(sess *session.Session) string    { return lastSelection(sess).Model }
func selectionEffort(sess *session.Session) string   { return lastSelection(sess).ReasoningEffort }

func lastSelection(sess *session.Session) modelconfig.Selection {
	var selection modelconfig.Selection
	for _, event := range sess.Events(session.EventModelSelection) {
		if event.Type != session.EventModelSelection {
			continue
		}
		var stored session.ModelSelection
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			continue
		}
		selection = modelconfig.Selection{
			Provider:        stored.Provider,
			Model:           stored.Model,
			ReasoningEffort: stored.ReasoningEffort,
		}
	}
	return selection
}

// startTurn opens a turn, but does not commit the message it opens with.
//
// DSH appends turn/start, runs the pre-step hook (which may compact), and only
// then commits the claimed input (core/agent-loop/src/agent.ts: turn/start, then
// preStep, then step/start). Keeping the message out of the opening is what makes
// a turn-starting compaction sit in front of the input: a checkpoint written
// after it belongs to the turn's process fold instead of the turn itself, and the
// transcript hides it with the collapsed process row.
//
// It returns the request the turn actually opens with, which may be a queued
// prompt rather than the caller's.
func (r *Runner) startTurn(sess *session.Session, req PromptRequest, turn int) (PromptRequest, error) {
	// A log whose tail turn was never closed came back from a crash. Closing it
	// before this turn opens keeps the request sendable -- providers reject a
	// dangling tool call -- and tells the model an interrupted call's outcome is
	// unknown rather than safe to retry. It runs here, before turn/start, because
	// after that this very turn is the open one.
	closers, err := sess.OpenTurnClosers(context.Background(), session.CloseCauseInterrupted)
	if err != nil {
		return req, err
	}
	if len(closers) > 0 {
		if _, err := sess.AppendEvents(closers); err != nil {
			return req, err
		}
	}
	// A turn that was interrupted while holding a batch for a step it never opened
	// parked that batch on turn/end. Opening the next turn is when it goes back in
	// front of the queue, so the reader's message is not lost with the claim.
	if err := r.restoreInterruptedClaims(sess); err != nil {
		r.logf("session %s: restore interrupted claims: %v", sess.ID(), err)
	}
	// The message this turn opens with is the one the queue hands back, not the one
	// the caller passed: the queue is FIFO, so a prompt that arrived while work was
	// still waiting goes out after it, and the id and the content must come from
	// the same message.
	if !req.fromInbox {
		if claimed, ok, err := r.claimNextTurnPrompt(sess); err != nil {
			r.logf("session %s: claim prompt: %v", sess.ID(), err)
		} else if ok {
			req = promptFromInboxMessage(sess, claimed)
		}
	}
	if _, err := sess.Append(session.EventTurnStart, map[string]any{"turn": turn}); err != nil {
		return req, err
	}
	return req, nil
}

// commitTurnInput writes the message the turn opens with, after the pre-step
// compaction has had its say.
func (r *Runner) commitTurnInput(sess *session.Session, req PromptRequest, turn int, text string) error {
	content := contentPartsJSON(req.Content)
	if content == nil {
		content = []any{map[string]any{"type": "text", "text": ""}}
	}
	source := queuedSource(req)
	// A prompt that waited in the inbox was announced under its id before it could
	// be read here; committing it under a different one would break the only link
	// between the queue row and this message.
	messageID := req.MessageID
	if messageID == "" {
		messageID = session.NewID()
	}
	message, err := sess.AppendSurface(session.EventUserMessage, map[string]any{
		"content": content,
		"source":  source,
		"role":    "user",
		"id":      messageID,
	})
	if err != nil {
		return err
	}
	if err := r.ensureTitle(sess, text, message.Seq); err != nil {
		r.logf("session %s: title: %v", sess.ID(), err)
	}
	return nil
}

// notifyCompletion queues a background-job completion notice. An idle session
// is woken with a new turn; a busy session receives the notice before its next
// model step, which keeps the running turn's tool sequence intact.
func (r *Runner) notifyCompletion(sess *session.Session, text string) {
	text = strings.TrimSpace(text)
	if text == "" {
		return
	}
	r.mu.Lock()
	r.pendingNotices[sess.ID()] = append(r.pendingNotices[sess.ID()], text)
	r.mu.Unlock()
	r.wakeIdle(sess)
}

func (r *Runner) takeNotices(sessionID string) []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	notices := r.pendingNotices[sessionID]
	if len(notices) == 0 {
		return nil
	}
	delete(r.pendingNotices, sessionID)
	return notices
}

// wakeIdle starts a notice turn when no turn is running. The waking marker
// prevents two settling jobs from opening duplicate notice turns.
func (r *Runner) wakeIdle(sess *session.Session) {
	id := sess.ID()
	r.mu.Lock()
	if _, running := r.cancels[id]; running || r.waking[id] {
		r.mu.Unlock()
		return
	}
	if r.maintenance[id] {
		r.maintenanceWake[id] = true
		r.mu.Unlock()
		return
	}
	r.waking[id] = true
	r.mu.Unlock()

	go func() {
		// A committed follow-up runs before any notice: the person's conversation
		// should not be interrupted by a job report that arrived a moment earlier.
		if r.takeFollowup(id) {
			if !r.Start(context.Background(), PromptRequest{
				Session:      sess,
				Content:      []ContentPart{{Type: "text", Text: session.ThinkingCapAutoContinueText}},
				Source:       map[string]any{"kind": "thinking-cap-auto-continue"},
				Continuation: true,
			}) {
				// Lost the race to another turn; the log still holds the message,
				// so the next prompt reads it as history rather than as a new turn.
				r.mu.Lock()
				delete(r.waking, id)
				r.mu.Unlock()
				return
			}
			r.mu.Lock()
			delete(r.waking, id)
			r.mu.Unlock()
			return
		}
		notices := r.takeNotices(id)
		r.mu.Lock()
		delete(r.waking, id)
		r.mu.Unlock()
		if len(notices) == 0 {
			return
		}
		text := strings.Join(notices, "\n\n")
		if !r.Start(context.Background(), PromptRequest{
			Session: sess,
			Content: []ContentPart{{Type: "text", Text: text}},
			Source: map[string]any{
				"kind":    "tool-jobs",
				"form":    "notice",
				"summary": boundContextSummary(text),
			},
		}) {
			r.mu.Lock()
			r.pendingNotices[id] = append(notices, r.pendingNotices[id]...)
			r.mu.Unlock()
		}
	}()
}

// appendPendingNotices writes queued completion notices into the transcript
// between steps of an already-running turn.
func (r *Runner) appendPendingNotices(sess *session.Session) {
	notices := r.takeNotices(sess.ID())
	if len(notices) == 0 {
		return
	}
	text := strings.Join(notices, "\n\n")
	if _, err := sess.AppendSurface(session.EventUserMessage, map[string]any{
		"content": []any{map[string]any{"type": "text", "text": text}},
		"source":  map[string]any{"kind": "tool-jobs", "form": "notice", "summary": boundContextSummary(text)},
		"role":    "user",
		"id":      session.NewID(),
	}); err != nil {
		r.logf("session %s: append job notice: %v", sess.ID(), err)
	}
}

func (r *Runner) ensureTitle(sess *session.Session, text string, messageSeq int64) error {
	for _, event := range sess.Events(session.EventSessionTitle) {
		if event.Type == session.EventSessionTitle {
			return nil
		}
	}
	title := firstLine(text)
	if title == "" {
		title = "New session"
	}
	_, err := sess.Append(session.EventSessionTitle, map[string]any{
		"title":       title,
		"messageSeqs": []int64{messageSeq},
		"source":      map[string]any{"kind": "fallback"},
	})
	return err
}

func failureOf(err error) map[string]any {
	if errors.Is(err, ErrCompactionSummary) {
		return map[string]any{"code": "COMPACTION_FAILED", "message": err.Error()}
	}
	var failure *llm.Failure
	if errors.As(err, &failure) && failure != nil {
		code := failure.Code
		if code == "" {
			code = "UNKNOWN"
		}
		record := map[string]any{"code": code, "message": failure.Message}
		if failure.ProviderCode != "" {
			record["providerCode"] = failure.ProviderCode
		}
		return record
	}
	return map[string]any{"code": "UNKNOWN", "message": err.Error()}
}

func contentPartsJSON(parts []ContentPart) []any {
	var out []any
	for _, part := range parts {
		switch part.Type {
		case "text":
			out = append(out, map[string]any{"type": "text", "text": part.Text})
		case "image":
			// The durable form is an attachment reference, never the bytes: the
			// history is rebuilt from these events on every turn, so an inlined
			// base64 payload would be re-sent to the model with each request.
			entry := map[string]any{"type": "image", "mediaType": part.MediaType}
			if part.Name != "" {
				entry["name"] = part.Name
			}
			if part.AttachmentID != "" {
				entry["attachment"] = map[string]any{
					"attachmentId": part.AttachmentID,
					"mediaType":    part.MediaType,
					"name":         part.Name,
				}
			} else if part.Data != "" {
				// Only reachable for a caller that stores its own bytes; the
				// prompt RPC always stores first.
				entry["data"] = part.Data
			}
			out = append(out, entry)
		default:
			continue
		}
	}
	return out
}

func nextTurn(events []session.Event) int {
	turn := 0
	for _, event := range events {
		if event.Type == session.EventTurnStart {
			var data struct {
				Turn int `json:"turn"`
			}
			if err := json.Unmarshal(event.Data, &data); err == nil && data.Turn > turn {
				turn = data.Turn
			}
		}
	}
	return turn + 1
}

func firstLine(text string) string {
	line := strings.TrimSpace(strings.SplitN(strings.TrimSpace(text), "\n", 2)[0])
	if utf8.RuneCountInString(line) > 80 {
		runes := []rune(line)
		line = string(runes[:80]) + "…"
	}
	return line
}

func (r *Runner) logf(format string, args ...any) {
	if r.cfg.Logf != nil {
		r.cfg.Logf(format, args...)
	}
}

// queueFollowup marks one session whose next turn is already in the log.
func (r *Runner) queueFollowup(sessionID string) {
	r.mu.Lock()
	r.pendingFollowup[sessionID] = true
	r.mu.Unlock()
}

// takeFollowup consumes and reports the pending follow-up flag.
func (r *Runner) takeFollowup(sessionID string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.pendingFollowup[sessionID] {
		return false
	}
	delete(r.pendingFollowup, sessionID)
	return true
}
