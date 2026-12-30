// Package host wires a complete dsh-go backend — session store, workspaces,
// drafts, the model catalog, the turn runner, and the HTTP surface — without
// the embedded frontend and without a command line.
//
// It exists so another Go program (eluc) can mount the same backend dsh-go
// serves, sharing one set of functions instead of reimplementing the wiring.
// Importing this package never links the 18 MiB frontend capture: the page is
// whatever Frontend the host supplies, and `run` is the only package that
// loads the embedded copy.
package host

import (
	"context"
	"fmt"
	"github.com/xhd2015/deepseek-harness-go/schedule"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/api"
	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/server"
	"github.com/xhd2015/deepseek-harness-go/session"
	"github.com/xhd2015/deepseek-harness-go/version"
	"github.com/xhd2015/deepseek-harness-go/workspace"
	"github.com/xhd2015/dot-pkgs/go-pkgs/server/pprof"
)

// Defaults for one host.
const (
	DefaultPort   = 8300
	DefaultHost   = "127.0.0.1"
	DefaultPreset = "std-no-subagent"
	// DefaultAddr is the loopback address DefaultHost and DefaultPort spell.
	DefaultAddr = "127.0.0.1:8300"
)

// Environment variables read by the command line and this package.
const (
	EnvHome         = "DSH_GO_HOME"
	EnvSessionsRoot = "DSH_GO_SESSIONS_ROOT"
	EnvToken        = "DSH_GO_TOKEN"
	EnvProvider     = "DSH_GO_PROVIDER"
	EnvModel        = "DSH_GO_MODEL"
	EnvReasoning    = "DSH_GO_REASONING_EFFORT"
	EnvProtocol     = "DSH_GO_PROTOCOL"
	EnvModels       = "DSH_GO_MODELS"
	EnvToolRoot     = "DSH_GO_TOOL_ROOT"
	// EnvQuestionMode selects the model-facing ask_user_question schema, the way DSH's
	// tool-ask-user row does: "legacy" (the default) blocks until the page answers,
	// "timed" waits a foreground window and then lets the turn continue.
	EnvQuestionMode = "DSH_GO_QUESTION_MODE"
	// EnvQuestionTimeout is the timed schema's default window, in seconds. Empty keeps
	// DSH's 120.
	EnvQuestionTimeout = "DSH_GO_QUESTION_TIMEOUT"
	EnvAssetsDir       = "DSH_GO_ASSETS_DIR"
	EnvBaseURL         = "DEEPSEEK_BASE_URL"
	EnvAPIKey          = "DEEPSEEK_API_KEY"
)

// Options configures one dsh-go process.
type Options struct {
	Host string
	Port int
	// Addr overrides Host and Port when set, for a host that lets the OS pick
	// (127.0.0.1:0) or binds somewhere the port number cannot express.
	Addr string
	// DataDir holds sessions, attachments, storages and the listen record. It
	// defaults to ~/.dsh-go and is deliberately distinct from DSH's ~/.dsh.
	DataDir string
	// Compression is the session artifact encoding: zstd, none, or empty to
	// detect an existing root and otherwise write zstd.
	Compression string
	// SessionReadMiB sets the per-session storage read budget. Zero uses 32 MiB.
	SessionReadMiB int
	// ListenRecord asks the server to write a listen record under the data dir.
	ListenRecord bool
	// PublishListenTo additionally writes the record into this directory, so
	// agent-pro and dsh web open can find this process without DSH_HOME.
	PublishListenTo string
	SessionsRoot    string
	// AssetsDir is the frontend capture directory the CLI loads. A host that
	// brings its own frontend leaves it empty and sets Frontend instead.
	AssetsDir string
	// Frontend answers page requests. Nil serves the setup page; the CLI fills
	// it from the embedded capture, a host from whatever it wants to show.
	Frontend server.Frontend
	// Pprof is the diagnostics switch for a standalone server. An embedded
	// host leaves this nil and serves diagnostics for its own process.
	Pprof pprof.Switch
	// PprofMemoryDeltaHandler provides interval captures for standalone diagnostics.
	PprofMemoryDeltaHandler func(string) http.Handler
	Token                   string
	ProxyTo                 string
	Provider                string
	Model                   string
	Reasoning               string
	Protocol                string
	// Models points at the cordis patch that describes every route llm-proxy
	// serves. An empty value uses ~/.dsh/profiles/web/cordis.patch.yml.
	Models     string
	BaseURL    string
	APIKey     string
	DefaultCwd string
	// UserHome is the operating-system home directory.
	UserHome string
	// DrainTimeout bounds how long a graceful shutdown waits for sessions to reach
	// a checkpoint. Zero uses three minutes. It is a host option rather than a
	// flag on purpose: the route has one behaviour, and a test shortens the wait
	// rather than a caller choosing a different shutdown.
	DrainTimeout time.Duration
	// QuestionMode selects the model-facing ask_user_question schema: "legacy" (the
	// default, and DSH's) blocks until the page answers, "timed" waits a foreground
	// window and then keeps the questions answerable through userQuestions/answer.
	QuestionMode string
	// QuestionTimeout is the timed schema's default window, in seconds. Zero keeps
	// DSH's 120.
	QuestionTimeout int
	// ToolRoot is the fallback workspace for tool calls whose session has no
	// recorded cwd, and the directory validated at startup. It is not a read
	// jail. Empty uses the process working directory.
	ToolRoot string
	// MaxFileBytes bounds one media response on /api/file. Zero uses the
	// Harness image limit, which is also the attachment limit.
	MaxFileBytes int64
	// HarnessSource is the implementation checkout this deployment runs, named
	// in the runtime context the model reads. Empty omits the section: a Go
	// binary's module path is not a filesystem location, so only the launcher
	// that built this process knows which tree it came from.
	HarnessSource string
	// WebSurfaceURL is the Web GUI this deployment serves, named in the same
	// runtime context. Empty omits it for the same reason: the GUI a person sees
	// may be another process in front of this backend.
	WebSurfaceURL string
	// DisableHarnessContext drops both deployment sections, the way DSH's
	// `DSH_WEB_OPEN=1` disables its harness-dev-context row
	// (packages/bundle/web-app/cordis.patch.yml:241).
	DisableHarnessContext bool

	Stdout io.Writer
	Stderr io.Writer

	// ModelListingDynamic lists runtime model-listing shells, the Go half of
	// DSH's `--model-listing-dynamic`. Empty means the deployment default (see
	// ApplyDefaults); "off" or "none" serves the static patch only.
	ModelListingDynamic []string
	// ModelListingBaseURL overrides the default shell's gateway for a host that
	// runs the gateway somewhere else. Empty keeps the default.
	ModelListingBaseURL string

	// routeExplicit is set when the provider/model came from a flag or the
	// environment rather than from the built-in single-route default.
	routeExplicit bool
	// sharedHarnessHome records that the data directory is DSH's own home, so
	// startup can warn about two hosts sharing one state tree.
	sharedHarnessHome bool
}

// listenAddr is the address this host binds: the explicit Addr, else Host:Port.
func (opts Options) listenAddr() string {
	if addr := strings.TrimSpace(opts.Addr); addr != "" {
		return addr
	}
	return net.JoinHostPort(opts.Host, strconv.Itoa(opts.Port))
}

// ApplyDefaults fills every unset field from the environment and the built-in
// defaults. Callers that build an Options directly use it; NewServer calls it
// for them.
func (opts *Options) ApplyDefaults() error {
	opts.applyEnv()
	opts.routeExplicit = strings.TrimSpace(opts.Provider) != "" || strings.TrimSpace(opts.Model) != ""
	if opts.Host == "" {
		opts.Host = DefaultHost
	}
	if opts.Port == 0 && strings.TrimSpace(opts.Addr) == "" {
		opts.Port = DefaultPort
	}
	if opts.Port < 0 || opts.Port > 65535 {
		return fmt.Errorf("port %d is out of range", opts.Port)
	}
	if opts.UserHome == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return fmt.Errorf("locate home directory: %w", err)
		}
		opts.UserHome = home
	}
	if opts.DataDir == "" {
		opts.DataDir = filepath.Join(opts.UserHome, ".dsh-go")
	}
	if opts.SessionsRoot == "" {
		opts.SessionsRoot = filepath.Join(opts.DataDir, "sessions")
	}
	// The two deployment facts the runtime context names can come from the
	// launcher's environment instead of a flag, which is what a service manager
	// that starts this process can set. They are never derived: only the
	// deployment knows which tree it built and which GUI it serves.
	if opts.HarnessSource == "" {
		opts.HarnessSource = strings.TrimSpace(os.Getenv("DSH_HARNESS_SOURCE"))
	}
	if opts.WebSurfaceURL == "" {
		opts.WebSurfaceURL = strings.TrimSpace(os.Getenv("DSH_WEB_SURFACE"))
	}
	if sameDir(opts.DataDir, filepath.Join(opts.UserHome, ".dsh")) {
		opts.sharedHarnessHome = true
	}
	if opts.Compression == "auto" {
		opts.Compression = ""
	}
	switch session.Compression(opts.Compression) {
	case "", session.CompressionZstd, session.CompressionNone:
	default:
		return fmt.Errorf("--session-compression must be zstd, none, or auto")
	}
	if opts.DefaultCwd == "" {
		if cwd, err := os.Getwd(); err == nil {
			opts.DefaultCwd = cwd
		} else {
			opts.DefaultCwd = opts.UserHome
		}
	}
	if opts.Provider == "" {
		opts.Provider = "deepseek"
	}
	if opts.Model == "" {
		opts.Model = "deepseek-chat"
	}
	if opts.BaseURL == "" {
		opts.BaseURL = llm.DefaultBaseURL
	}
	if opts.Protocol == "" {
		opts.Protocol = llm.ProtocolOpenAIChat
	}
	if opts.Stdout == nil {
		opts.Stdout = os.Stdout
	}
	if opts.Stderr == nil {
		opts.Stderr = os.Stderr
	}
	opts.applyModelListingDefaults()
	return nil
}

// DefaultModelListingSpec is the shell this deployment probes when a host names
// none.
//
// It is spelled out rather than derived because two of its parts cannot be
// defaulted later: `groupByProviders=true` is the flag's default and not the
// profile's, and without it every grouped route would be named `llm-proxy`
// instead of `llm-proxy-opencode`, orphaning the selections existing sessions
// already recorded. `agent-runner=dsh` is what narrows a gateway that serves one
// upstream per client variant to this client's rows.
const (
	DefaultModelListingBaseURL = "http://127.0.0.1:8890"
	DefaultModelListingID      = "llm-proxy"
)

// applyModelListingDefaults fills the runtime listing shells.
func (opts *Options) applyModelListingDefaults() {
	if len(opts.ModelListingDynamic) == 1 {
		switch strings.ToLower(strings.TrimSpace(opts.ModelListingDynamic[0])) {
		case "off", "none":
			// An explicit opt-out. It exists because the default is on: a
			// deployment with no gateway, and every test that wants the static
			// layer alone, needs a way to say so.
			opts.ModelListingDynamic = []string{}
			return
		}
	}
	if len(opts.ModelListingDynamic) > 0 {
		return
	}
	baseURL := strings.TrimSpace(opts.ModelListingBaseURL)
	if baseURL == "" {
		baseURL = DefaultModelListingBaseURL
	}
	opts.ModelListingDynamic = []string{
		DefaultModelListingID + "=" + baseURL +
			",groupByProviders=true,agent-runner=" + modelconfig.DefaultLiveAgentRunner,
	}
}

// OpenStore opens the session store a data directory holds, configured exactly
// as NewServer configures it, for a command line that reads or writes sessions
// without starting a server.
func OpenStore(opts Options) (*session.Store, error) {
	if err := opts.ApplyDefaults(); err != nil {
		return nil, err
	}
	return openStore(opts)
}

// openStore turns the options' store settings into a Store. One function so a
// command line and the server can never open the same directory differently.
func openStore(opts Options) (*session.Store, error) {
	if opts.SessionReadMiB < 0 || opts.SessionReadMiB > int(^uint(0)>>1)/(1<<20) {
		return nil, fmt.Errorf("session read budget is out of range")
	}
	return session.NewStoreWithConfig(session.Config{
		Root:         opts.SessionsRoot,
		Compression:  session.Compression(opts.Compression),
		SessionBytes: opts.SessionReadMiB * (1 << 20),
	})
}

// NewServer builds a server and its cleanup function.
func NewServer(opts Options) (*server.Server, func(), error) {
	if err := opts.ApplyDefaults(); err != nil {
		return nil, nil, err
	}
	store, err := openStore(opts)
	if err != nil {
		return nil, nil, err
	}
	workspaces, err := workspace.Open(filepath.Join(opts.DataDir, "storages"))
	if err != nil {
		_ = store.Close()
		return nil, nil, err
	}
	scheduleStore, err := schedule.Open(filepath.Join(opts.DataDir, "storages"))
	if err != nil {
		_ = store.Close()
		return nil, nil, err
	}
	scheduleService := schedule.NewService(scheduleStore)
	drafts, err := api.OpenDrafts(filepath.Join(opts.DataDir, "storages"))
	if err != nil {
		_ = store.Close()
		return nil, nil, err
	}
	logf := opts.logf()
	// The boot report starts before anything else it reports on: its first record
	// describes this process, and the file it writes is truncated here so a reader
	// never sees two boots interleaved.
	reporter := newBootReporter(opts.DataDir, logf, map[string]any{
		"version": version.Version,
		"port":    opts.Port,
		"dataDir": opts.DataDir,
	})
	catalog, clients, err := buildModelSurface(opts, logf)
	if err != nil {
		_ = store.Close()
		return nil, nil, err
	}
	// The runtime listing overlays the static catalog. Boot does not wait for it:
	// a probe that cannot answer leaves the static routes served, which is exactly
	// what DSH does with its own hand-declared providers. Nothing here depends on
	// the patch having been rewritten into a dynamic route.
	staticCatalog := catalog
	shells, overridesPath, err := liveShells(opts, catalog, logf)
	if err != nil {
		_ = store.Close()
		return nil, nil, err
	}
	warnedReplacements := map[string]bool{}
	// mergeOverlay is pure: it takes the overlay it should apply, so the first
	// surface and every later one come through the same function.
	mergeOverlay := func(providers []modelconfig.Provider, failures []modelconfig.Failure) (*modelconfig.Catalog, map[string]*llm.Client) {
		merged := mergeLive(staticCatalog, providers, failures, logf, warnedReplacements)
		return merged, buildClients(merged, logf)
	}
	// The compaction rules are deployment configuration saved by
	// compaction/rules/set. A file that cannot be read or lies outside the
	// valid ranges fails boot instead of silently reverting to defaults.
	compactionRules, err := api.LoadCompactionRules(opts.DataDir)
	if err != nil {
		_ = store.Close()
		return nil, nil, err
	}
	// The approval wait policy is the same kind of deployment configuration: no
	// window unless the file or the API set one, and a corrupt file fails boot
	// rather than silently changing how long a call blocks.
	approvalTimeout, err := api.LoadApprovalTimeout(opts.DataDir)
	if err != nil {
		_ = store.Close()
		return nil, nil, err
	}
	// The settings document is the deployment configuration the page edits: the
	// default permission a new session starts in. A corrupt file, an unknown
	// version or a preset this build does not offer fails boot rather than
	// quietly starting sessions in some other gear.
	settings, err := api.LoadSettings(opts.DataDir)
	if err != nil {
		_ = store.Close()
		return nil, nil, err
	}
	var live *liveSurface
	// The session store is handed to the runner as well: compaction and the
	// manual /compact path open a session by id, with no handle in hand.
	runner := agent.New(agent.Config{
		Catalog:         catalog,
		Clients:         clients,
		Provider:        catalog.Default.Provider,
		Model:           catalog.Default.Model,
		ReasoningEffort: catalog.Default.ReasoningEffort,
		ToolRoot:        opts.ToolRoot,
		QuestionMode:    opts.QuestionMode,
		QuestionTimeout: questionTimeoutFrom(opts.QuestionTimeout),
		DSHHome:         opts.DataDir,
		// A new session starts in the stored default; the composed default is
		// the fallback when the document carries none.
		PermissionPreset: settings.PermissionDefaultPreset,
		// The two deployment facts the runtime context names. Both come from the
		// launcher; nothing here derives them, because a guessed checkout or URL
		// would point the model at something that may not exist.
		HarnessSource:         opts.HarnessSource,
		WebSurfaceURL:         opts.WebSurfaceURL,
		DisableHarnessContext: opts.DisableHarnessContext || os.Getenv("DSH_WEB_OPEN") == "1",
		// The clock reads the same profile row DSH's time-context plugin reads;
		// without one it keeps DSH's defaults.
		TimeContext: timeContextConfig(catalog.TimeContext),
		ModelsPath:  opts.Models,
		Store:       store,
		// The window here is only the fallback for a session that never selected a
		// model: the runner re-resolves it per session, because a session routed to
		// a smaller model must be compacted against that model's capacity.
		//
		// Summarize is model-written. A call that fails records the attempt and folds
		// nothing, the way DSH's summarizer does: a fold without its summary would
		// replace the model's history with a line saying a fold happened, and the log
		// would then call a failure a success.
		Compaction: &agent.CompactionConfig{
			ContextWindowTokens:     compactionWindow(catalog),
			ThresholdRatio:          compactionRules.Percent,
			AbsoluteThresholdTokens: compactionRules.AbsoluteTokens,
		},
		// Scheduled tasks live in the Host's storages directory; the runner only
		// needs the service to answer the four tools.
		Schedule: scheduleService,
		Skills:   loadSkillsFor(opts, logf),
		// The catalog is per project, so it is re-resolved for a session whose cwd
		// differs from the boot directory. Boot-time resolution alone would give a
		// session the skills of whatever directory the server happened to start in.
		ResolveSkills: func(cwd string) []agent.SkillDefinition {
			if cwd == "" || cwd == opts.ToolRoot {
				return nil
			}
			return loadSkillsFor(Options{ToolRoot: cwd, DataDir: opts.DataDir}, logf)
		},
		Logf: logf,
	})
	// The controller is built here, wired below, and only then told to probe: its
	// callback closes over the runner, so the runner has to exist first. The routes
	// arrive as the callback's argument rather than through a shared variable,
	// which is what makes a probe that finishes before this line still correct.
	live = startLiveOverlay(opts, shells, overridesPath, logf)
	if live != nil {
		live.install(func(providers []modelconfig.Provider) {
			// Read through the controller, not the callback: the probe has already
			// published this round's failures under the same lock that produced the
			// routes, so the two cannot describe different probes.
			merged, mergedClients := mergeOverlay(providers, live.controller.Failures())
			runner.ReplaceSurface(agent.NewSurface(merged, mergedClients))
		})
		if merged, mergedClients := mergeOverlay(live.controller.Routes(), live.controller.Failures()); merged != nil {
			catalog, clients = merged, mergedClients
			runner.ReplaceSurface(agent.NewSurface(catalog, clients))
		}
		// Installed after the callback so a wait that returns immediately still
		// finds the surface it was waiting for already in place.
		runner.SetAwaitCatalog(live.awaitReady)
	}
	// The summarizer needs the runner it belongs to, so it is installed after
	// construction and before the runner serves anything. Installing it here rather
	// than inside the literal is what lets a compaction write a real summary instead
	// of the 40-character placeholder that made `/compact` look successful while the
	// next prompt still did not fit.
	runner.SetSummarizeRouteCall(runner.SummarizeSpanCallWithRoute)
	runner.ApplyApprovalTimeout(approvalTimeout)
	// The page decides approvals; the runner only records and waits. Without this
	// hook an escalation would be recorded and then fail closed on timeout, which
	// looks to the user like a hang rather than a question.
	var serviceRef *api.Service
	runner.SetApprovalNotifier(func(request agent.ApprovalRequest) {
		if serviceRef == nil {
			return
		}
		// Publish only. The answer arrives through $events/result and is settled
		// against the same wait the tool call is blocked on, so there is one chain
		// from question to decision rather than two that can disagree.
		serviceRef.PublishApproval(request)
	})
	// When the wait ends without a grant the question is over, and the page must be
	// told: a card that outlived its question invites a decision already recorded.
	runner.SetApprovalWithdrawer(func(request agent.ApprovalRequest, outcome agent.ApprovalOutcome) {
		if serviceRef == nil {
			return
		}
		serviceRef.WithdrawApproval(request, outcome)
	})
	// A question takes the same chain: publish only, and let the answer settle the
	// wait the tool call is blocked on. The difference is the route a caller takes
	// afterwards — an answered call keeps its batch as the result, while a timed-out
	// one keeps the questions answerable through `userQuestions/answer`.
	runner.SetQuestionNotifier(func(request agent.QuestionRequest) {
		if serviceRef == nil {
			return
		}
		serviceRef.PublishQuestion(request)
	})
	runner.SetQuestionWithdrawer(func(request agent.QuestionRequest, reply agent.QuestionReply) {
		if serviceRef == nil {
			return
		}
		serviceRef.WithdrawQuestion(request, reply)
	})
	// The drain controller is built before the service so the API can refuse new
	// sessions the moment a shutdown is asked for, and before the server exists so
	// its stop hook can be filled in below.
	drain := &drainController{
		dataDir: opts.DataDir, runner: runner, store: store, logf: logf,
		timeout: opts.drainTimeout(),
	}
	service := api.New(api.Config{
		Draining:    drain.isDraining,
		Store:       store,
		Runner:      runner,
		Catalog:     catalog,
		DefaultCwd:  opts.DefaultCwd,
		AgentPreset: DefaultPreset,
		HomeDir:     opts.UserHome,
		DataDir:     opts.DataDir,
		DSHHome:     opts.DataDir,
		Workspaces:  workspaces,
		Drafts:      drafts,
		SaveCompactionRules: func(rules agent.CompactionRules) error {
			return api.SaveCompactionRules(opts.DataDir, rules)
		},
		SaveApprovalTimeout: func(policy agent.ApprovalTimeout) error {
			return api.SaveApprovalTimeout(opts.DataDir, policy)
		},
		Settings: &settings,
		SaveSettings: func(next api.Settings) error {
			return api.SaveSettings(opts.DataDir, next)
		},
		// The stored default reaches the runner that seeds new sessions, so a
		// write applies to the next session without a restart.
		SetDefaultPermission: func(preset string) {
			runner.SetDefaultPermissionPreset(preset)
		},
		ReloadModels: func(path string) (*modelconfig.Catalog, map[string]*llm.Client, error) {
			return buildModelSurface(Options{
				DataDir:   opts.DataDir,
				UserHome:  opts.UserHome,
				Models:    path,
				Provider:  opts.Provider,
				Model:     opts.Model,
				Reasoning: opts.Reasoning,
				Protocol:  opts.Protocol,
				BaseURL:   opts.BaseURL,
				APIKey:    opts.APIKey,
			}, logf)
		},
		RefreshLive: func(ctx context.Context) error {
			if live == nil {
				return nil
			}
			return live.refresh(ctx)
		},
		Logf: logf,
	})
	serviceRef = service
	srv, err := server.New(server.Config{
		Addr:                    opts.listenAddr(),
		Service:                 service,
		Frontend:                opts.Frontend,
		ProxyTo:                 opts.ProxyTo,
		Token:                   opts.Token,
		Pprof:                   opts.Pprof,
		PprofMemoryDeltaHandler: opts.PprofMemoryDeltaHandler,
		// Zero means the Harness image limit, so a host that never thinks about
		// media still answers its own media route with the usual bound.
		MaxFileBytes: opts.MaxFileBytes,
		// The listen record is how external clients find this process.
		ListenRecord:    opts.ListenRecord,
		ListenRecordDir: opts.DataDir,
		PublishListenTo: opts.PublishListenTo,
		Shutdown:        drain.begin,
		ShutdownEvents:  drain.eventsPath,
		StartupEvents:   reporter.path,
		OnListening:     reporter.listeningOn,
		Logf:            logf,
	})
	if err != nil {
		_ = store.Close()
		return nil, nil, err
	}

	// This is a snapshot taken BEFORE the asynchronous live probe can have returned, so it reports
	// the static layer only. It is logged as such: an operator reading "0 routes" needs to know the
	// probe is still running, because otherwise it reads as "the gateway listed nothing".
	logf("models: %d static routes, default %s/%s (live probe running)", catalog.RouteCount(), catalog.Default.Provider, catalog.Default.Model)
	logf("data dir %s", opts.DataDir)
	if opts.sharedHarnessHome {
		logf("warning: sharing a harness home with a running DSH host; the write lease is required and this root's encoding must match")
	}
	logf("sessions in %s (%s)", opts.SessionsRoot, store.Compression())
	if opts.Frontend != nil && opts.Frontend.Responses() > 0 {
		logf("frontend: %d responses", opts.Frontend.Responses())
	}

	drain.stop = srv.Shutdown
	reporter.event("store", map[string]any{
		"sessions": opts.SessionsRoot, "compression": string(store.Compression()),
	})
	// Restoring what the previous process paused is ordinary startup work, so it
	// runs here whether or not anybody watches. It is a goroutine because a
	// provider slow to answer must not delay the port.
	go reporter.restoreFromHandoff(opts.DataDir, store, runner, drain.isDraining)

	// Scheduled tasks deliver while the Host runs; the loop stops with the server.
	loopCtx, stopLoop := context.WithCancel(context.Background())
	go runScheduleLoop(loopCtx, runner, store, scheduleService, logf)
	cleanup := func() {
		stopLoop()
		if live != nil {
			live.stop()
		}
		runner.Close()
		_ = store.Close()
		reporter.log.Close()
	}
	return srv, cleanup, nil
}

// NewHandler builds only the HTTP handler, for a host that owns its listener.
func NewHandler(opts Options) (http.Handler, func(), error) {
	srv, cleanup, err := NewServer(opts)
	if err != nil {
		return nil, nil, err
	}
	return srv.Handler(), cleanup, nil
}

// Mount is NewHandler for a host that serves its own page (eluc). It never
// loads a frontend, so the caller's binary carries no capture.
func Mount(opts Options) (http.Handler, func(), error) {
	opts.Frontend = nil
	return NewHandler(opts)
}

// applyEnv fills unset options from the environment. The command line parses
// flags after the environment, and the development server builds options
// directly, so both entry points share this single source of defaults.
func (opts *Options) applyEnv() {
	set := func(target *string, name string) {
		if *target == "" {
			*target = os.Getenv(name)
		}
	}
	set(&opts.DataDir, EnvHome)
	set(&opts.SessionsRoot, EnvSessionsRoot)
	set(&opts.Token, EnvToken)
	set(&opts.Provider, EnvProvider)
	set(&opts.Model, EnvModel)
	set(&opts.Reasoning, EnvReasoning)
	set(&opts.Protocol, EnvProtocol)
	set(&opts.Models, EnvModels)
	set(&opts.ToolRoot, EnvToolRoot)
	set(&opts.QuestionMode, EnvQuestionMode)
	set(&opts.AssetsDir, EnvAssetsDir)
	set(&opts.BaseURL, EnvBaseURL)
	set(&opts.APIKey, EnvAPIKey)
	if opts.QuestionTimeout == 0 {
		if raw := strings.TrimSpace(os.Getenv(EnvQuestionTimeout)); raw != "" {
			if seconds, err := strconv.Atoi(raw); err == nil {
				opts.QuestionTimeout = seconds
			}
		}
	}
}

// questionTimeoutFrom reads the timed schema's window, in seconds, from its option.
//
// Zero keeps DSH's 120: a deployment that configures nothing behaves like DSH
// configured with nothing.
func questionTimeoutFrom(seconds int) time.Duration {
	if seconds <= 0 {
		return 0
	}
	return time.Duration(seconds) * time.Second
}

func (opts Options) logf() func(format string, args ...any) {
	return func(format string, args ...any) {
		fmt.Fprintf(opts.Stderr, "dsh-go: "+format+"\n", args...)
	}
}

// buildModelSurface loads the cordis model patch and builds one client per
// provider. A missing or empty patch falls back to the legacy single route,
// which keeps old deployments working while the patch is being rolled out.
func buildModelSurface(opts Options, logf func(format string, args ...any)) (*modelconfig.Catalog, map[string]*llm.Client, error) {
	legacy := func() (*modelconfig.Catalog, map[string]*llm.Client) {
		catalog := modelconfig.Single(opts.Provider, opts.Model, opts.Reasoning)
		client := llm.New(llm.Config{
			BaseURL:  opts.BaseURL,
			APIKey:   opts.APIKey,
			Model:    opts.Model,
			Protocol: opts.Protocol,
			Provider: opts.Provider,
			Logf:     logf,
		})
		return catalog, map[string]*llm.Client{
			modelRouteKey(opts.Provider, opts.Model): client,
		}
	}

	models := strings.TrimSpace(opts.Models)
	if models == "off" || models == "none" {
		catalog, clients := legacy()
		return catalog, clients, nil
	}
	if models == "" {
		models = filepath.Join(opts.DataDir, "profiles", "web", "cordis.patch.yml")
		if _, statErr := os.Stat(models); statErr != nil {
			// The model catalog predates the split data directory; keep reading
			// the existing Harness profile rather than silently dropping it.
			legacy := filepath.Join(opts.UserHome, ".dsh", "profiles", "web", "cordis.patch.yml")
			if _, legacyErr := os.Stat(legacy); legacyErr == nil {
				logf("models: %s not found, reading %s", models, legacy)
				models = legacy
			}
		}
	}
	catalog, err := modelconfig.LoadPatch(models)
	if err != nil {
		return nil, nil, fmt.Errorf("load model catalog: %w", err)
	}
	// A patch that declares no providers is not a request for a vendor default
	// when this host runs a runtime listing: the gateway is where the catalog
	// lives, and an empty patch is how a deployment says so. Only a host with
	// neither a patch nor a listing falls back to the single deepseek route,
	// which is the deployment that has nothing else to serve.
	//
	// Falling back in both cases made "0 lines of patch" indistinguishable from
	// "no catalog at all": the picker gained a deepseek/deepseek-chat route no
	// gateway serves, and mergeLive kept it as the default because it preserves
	// the static selection.
	//
	// A patch may also carry only `agent-default-model`, which LoadPatch keeps
	// even with no provider blocks. That selection has to survive into the merged
	// catalog, so the empty catalog keeps it rather than starting from zero.
	if catalog == nil {
		catalog = &modelconfig.Catalog{}
	}
	if len(catalog.Providers) == 0 {
		if len(opts.ModelListingDynamic) == 0 {
			if catalog.Default.Provider == "" && catalog.Default.Model == "" {
				logf("models: %s has no providers, using %s/%s", models, opts.Provider, opts.Model)
				catalog, clients := legacy()
				return catalog, clients, nil
			}
			// A default with no routes to resolve it against is not a catalog: the
			// host has to serve something, so the vendor route fills the gap and
			// the declared default names it.
			logf("models: %s names %s/%s but declares no providers; using %s/%s",
				models, catalog.Default.Provider, catalog.Default.Model, opts.Provider, opts.Model)
			catalog, clients := legacy()
			return catalog, clients, nil
		}
		logf("models: %s declares no providers; the runtime listing supplies every route", models)
	}

	if opts.routeExplicit {
		selection := modelconfig.Selection{
			Provider:        opts.Provider,
			Model:           opts.Model,
			ReasoningEffort: opts.Reasoning,
		}
		route, resolveErr := catalog.Resolve(selection)
		if resolveErr != nil && strings.Contains(resolveErr.Error(), "unknown reasoning effort") {
			selection.ReasoningEffort = ""
			route, resolveErr = catalog.Resolve(selection)
		}
		if resolveErr != nil && selection.Provider != "" && !catalog.HasProvider(selection.Provider) {
			// The deployment predates the patch and names a provider the patch
			// spells differently. Keep that route alive instead of silently
			// switching the public default to another vendor.
			catalog.Providers = append(catalog.Providers, modelconfig.Provider{
				ID:       selection.Provider,
				Name:     selection.Provider,
				Protocol: opts.Protocol,
				BaseURL:  opts.BaseURL,
				Models: []modelconfig.Model{{
					ID:            selection.Model,
					Name:          selection.Model,
					DefaultEffort: selection.ReasoningEffort,
				}},
			})
			route, resolveErr = catalog.Resolve(selection)
			if resolveErr == nil {
				logf("models: kept legacy route %s/%s", route.Provider, route.Model)
			}
		}
		if resolveErr != nil {
			logf("models: configured route %s/%s is unavailable: %v; using %s/%s",
				selection.Provider, selection.Model, resolveErr,
				catalog.Default.Provider, catalog.Default.Model)
		} else {
			catalog.Default = route.Selection
		}
	}

	clients := buildClients(catalog, logf)
	return catalog, clients, nil
}

// buildClients builds one client per route.
//
// One client per route, not per provider: the compat flags belong to the model,
// so a provider with one quirk-free model and one that always names its finish
// reason cannot share a client. The protocol belongs to the model for the same
// reason and one more: a gateway may serve an Anthropic-shaped route beside an
// OpenAI Responses route under one provider name, and a client built from the
// provider's default would post half those models to a wire they do not speak.
//
// A catalog and the clients built for it are always produced together — a
// refresh that swapped one without the other would resolve a new model against
// a map that never heard of it.
func buildClients(catalog *modelconfig.Catalog, logf func(string, ...any)) map[string]*llm.Client {
	if catalog == nil {
		return nil
	}
	clients := make(map[string]*llm.Client, catalog.RouteCount())
	for providerIndex := range catalog.Providers {
		provider := &catalog.Providers[providerIndex]
		for modelIndex := range provider.Models {
			model := &provider.Models[modelIndex]
			protocol := model.Protocol
			if protocol == "" {
				protocol = provider.Protocol
			}
			clients[modelRouteKey(provider.ID, model.ID)] = llm.New(llm.Config{
				BaseURL:  provider.BaseURL,
				APIKey:   provider.APIKey,
				Protocol: protocol,
				// The provider name decides provider-specific attribution headers: an
				// OpenCode route rejects a request that omits its session header.
				Provider:             provider.ID,
				AuthHeader:           provider.AuthHeader,
				SupportsFinishReason: model.Compat.SupportsFinishReason,
				Logf:                 logf,
			})
		}
	}
	return clients
}

func modelRouteKey(provider, model string) string { return provider + "\x00" + model }

// sameDir compares two directory paths after cleaning.
func sameDir(a, b string) bool {
	left, err := filepath.Abs(a)
	if err != nil {
		return false
	}
	right, err := filepath.Abs(b)
	if err != nil {
		return false
	}
	return filepath.Clean(left) == filepath.Clean(right)
}

// compactionWindow reports the window the routed model declares, or zero when it
// declares none.
//
// Zero deliberately disables the automatic trigger: without a capacity there is no
// pressure to measure, and firing compaction on a guess would replace history the
// session still fits.
func compactionWindow(catalog *modelconfig.Catalog) int64 {
	if catalog == nil {
		return 0
	}
	for _, provider := range catalog.Providers {
		if provider.ID != catalog.Default.Provider {
			continue
		}
		for _, model := range provider.Models {
			if model.ID == catalog.Default.Model {
				return int64(model.ContextWindow)
			}
		}
	}
	return 0
}

// loadSkillsFor reads the skill catalog once at boot.
//
// The roots are the ones DSH searches: the project's own directories, then the
// user's, so a repository can pin instructions without renaming them.
func loadSkillsFor(opts Options, logf func(format string, args ...any)) []agent.SkillDefinition {
	roots := agent.SkillRoots(opts.ToolRoot, opts.DataDir, agent.AgentsHome(), nil)
	skills, err := agent.LoadSkills(roots)
	if err != nil && logf != nil {
		logf("skills: %v", err)
	}
	return skills
}

// timeContextConfig maps the profile's clock row onto the runner's configuration.
//
// Nil keeps DSH's defaults: one reading every ten minutes, in the process zone.
// `refreshIntervalMs: 0` is meaningful — it reads the clock at every step — so the
// pointer is preserved rather than collapsed into a zero value.
func timeContextConfig(patch *modelconfig.TimeContextPatch) agent.TimeContextConfig {
	if patch == nil {
		return agent.TimeContextConfig{}
	}
	config := agent.TimeContextConfig{TimeZone: patch.TimeZone}
	if patch.RefreshIntervalMs != nil {
		interval := time.Duration(*patch.RefreshIntervalMs) * time.Millisecond
		config.RefreshInterval = &interval
	}
	return config
}

// drainTimeout is the graceful-shutdown bound this host runs with.
func (opts Options) drainTimeout() time.Duration {
	if opts.DrainTimeout > 0 {
		return opts.DrainTimeout
	}
	return defaultDrainTimeout
}
