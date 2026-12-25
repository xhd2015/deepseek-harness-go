// Package run is the dsh-go command line: it parses flags, loads the embedded
// frontend, and serves the backend that package host wires.
package run

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	httppprof "net/http/pprof"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/xhd2015/dot-pkgs/go-pkgs/server/pprof"
	lessflags "github.com/xhd2015/less-flags"

	"github.com/xhd2015/deepseek-harness-go/assets"
	"github.com/xhd2015/deepseek-harness-go/config"
	"github.com/xhd2015/deepseek-harness-go/host"
	"github.com/xhd2015/deepseek-harness-go/server"
	"github.com/xhd2015/deepseek-harness-go/version"
)

// Re-exported settings so a host and this command line cannot drift.
const (
	DefaultPort   = host.DefaultPort
	DefaultHost   = host.DefaultHost
	DefaultPreset = host.DefaultPreset

	EnvHome         = host.EnvHome
	EnvSessionsRoot = host.EnvSessionsRoot
	EnvToken        = host.EnvToken
	EnvProvider     = host.EnvProvider
	EnvModel        = host.EnvModel
	EnvReasoning    = host.EnvReasoning
	EnvProtocol     = host.EnvProtocol
	EnvModels       = host.EnvModels
	EnvToolRoot     = host.EnvToolRoot
	EnvAssetsDir    = host.EnvAssetsDir
	EnvBaseURL      = host.EnvBaseURL
	EnvAPIKey       = host.EnvAPIKey

	// DefaultAddr is the loopback listen address the server falls back to.
	DefaultAddr = host.DefaultAddr
)

// Options is the host configuration plus the CLI's frontend source.
type Options = host.Options

// NewServer builds the CLI's server: the host backend plus the embedded
// frontend. A host that serves its own page calls host.NewServer directly.
func NewServer(opts Options) (*server.Server, func(), error) {
	// The CLI always publishes discovery: a `dsh-go serve` on this machine is
	// something another process should be able to find.
	opts.ListenRecord = true
	captured, err := assets.Load(opts.AssetsDir)
	if err != nil {
		return nil, nil, err
	}
	opts.Frontend = captured
	if opts.Pprof == nil {
		opts.Pprof = pprof.NewMemorySwitch(false)
	}
	if opts.PprofMemoryDeltaHandler == nil {
		opts.PprofMemoryDeltaHandler = httppprof.Handler
	}
	return host.NewServer(opts)
}

// NewHandler builds only the HTTP handler, for the development server.
func NewHandler(opts Options) (http.Handler, func(), error) {
	srv, cleanup, err := NewServer(opts)
	if err != nil {
		return nil, nil, err
	}
	return srv.Handler(), cleanup, nil
}

// serveHelp documents every flag this command accepts.
const serveHelp = `
Usage: dsh-go [serve] [options]

Serve the DeepSeek Harness web client backed by a Go session store.

Options:
  -p, --port PORT          listen port (default 8300)
  -H, --host HOST          listen host (default 127.0.0.1)
      --home DIR           data directory for sessions, attachments, storages
                           and the listen record (default $DSH_GO_HOME or
                           ~/.dsh-go; DSH_HOME is deliberately not inherited)
      --data-dir DIR       alias for --home
      --sessions-root DIR  override only the session storage directory
                           (default <home>/sessions)
      --session-read-mib MIB
                           per-session storage read budget (default 32)
      --session-compression zstd|none|auto
                           session artifact encoding (default auto: keep an
                           existing root's encoding, otherwise zstd)
      --publish-listen-to DIR
                           also write DIR/web-listen.json so a client that
                           resolves DSH_HOME=D data dir finds this process
      --assets-dir DIR     serve a captured frontend from DIR instead of the
                           embedded copy
      --token TOKEN        require a token; open /?token=TOKEN once to set the
                           auth cookie (default: no authentication)
      --pprof              start with runtime profiling enabled
      --proxy-to URL       forward non-API requests to a running web UI, for
                           development
      --provider NAME      model provider label (default deepseek)
      --model NAME         model name (default deepseek-chat)
      --reasoning LEVEL    reasoning effort passed to the model
      --protocol NAME      model wire protocol: openai-chat or
                           anthropic-messages (default openai-chat)
      --models FILE        cordis patch that defines every model route
                           (default <home>/profiles/web/cordis.patch.yml,
                           falling back to ~/.dsh/profiles/web/cordis.patch.yml)
      --base-url URL       model endpoint base URL
                           (default https://api.deepseek.com/v1)
      --tool-root DIR      fallback workspace when a session has no cwd
                           (default: process working directory)
      --harness-source DIR the implementation checkout this deployment runs,
                           named in the model's runtime context (default: omit
                           the line; a launcher that knows its tree passes it)
      --web-surface URL    the Web GUI this deployment serves, named in the
                           same runtime context (default: omit the line)
      --no-harness-context drop both deployment lines, like DSH_WEB_OPEN=1
      --model-listing-dynamic ID=URL
                           discover providers and models from GET {url}/v1/models
                           at runtime (repeatable; optional ,groupByProviders=true|false,
                           ,keyEnv=ENV and ,agent-runner=NAME). Defaults to
                           llm-proxy=http://127.0.0.1:8890,groupByProviders=true,
                           agent-runner=dsh; pass "off" to serve the patch only
  -v, --version            print the version
  -h, --help               show this help

Environment:
  DEEPSEEK_API_KEY         API key for the model provider
  DEEPSEEK_BASE_URL        alternative OpenAI-compatible base URL
  DSH_GO_HOME              data directory (default ~/.dsh-go)
  DSH_GO_SESSIONS_ROOT     session storage directory
  DSH_GO_TOKEN             auth token
  DSH_GO_PROVIDER          provider label
  DSH_GO_MODEL             model name
  DSH_GO_REASONING_EFFORT  reasoning effort
  DSH_GO_PROTOCOL         model wire protocol (openai-chat or anthropic-messages)
  DSH_GO_MODELS           cordis patch that defines every model route
  DSH_GO_TOOL_ROOT        fallback tool workspace (default: process cwd)
  DSH_GO_ASSETS_DIR        captured frontend directory

Commands:
  serve                    run the web server (default)
  server pprof             manage runtime profiling on a running server
  models sync              regenerate the model route patch from llm-proxy
  session export|import|delete
                           move a session between data directories as one archive
  version                  print the version
`

// valueFlags are the serve flags that consume the token after them. A
// subcommand split has to skip those, or `--home models` would look like the
// `models` command.
var valueFlags = map[string]bool{
	"-p": true, "--port": true, "-H": true, "--host": true,
	"--home": true, "--data-dir": true, "--sessions-root": true,
	"--session-compression": true, "--session-read-mib": true, "--publish-listen-to": true,
	"--assets-dir": true, "--token": true, "--proxy-to": true,
	"--provider": true, "--model": true, "--reasoning": true,
	"--protocol": true, "--models": true, "--base-url": true,
	"--tool-root": true, "--model-listing-dynamic": true,
	"--harness-source": true, "--web-surface": true,
}

// splitCommand separates a subcommand and its own flags from the serve flags.
//
// The serve parser rejects a flag it does not declare, so `models sync
// --dry-run` cannot reach the subcommand while the whole line goes through it:
// the subcommand's flags are not serve flags. Splitting first keeps each parser
// honest about what it accepts.
// ownParser names the subcommands that parse their own flags. `serve` is not
// one of them: its flags are the serve flags, so splitting there would drop
// `serve --port 8399` on the floor.
var ownParser = map[string]bool{"models": true, "parity-side": true, "server": true, "session": true}

func splitCommand(args []string) (head []string, command string, tail []string) {
	for index := 0; index < len(args); index++ {
		token := args[index]
		if strings.HasPrefix(token, "-") {
			if valueFlags[token] {
				index++
			}
			continue
		}
		if !ownParser[token] {
			continue
		}
		return args[:index], token, args[index+1:]
	}
	return args, "", nil
}

// Main runs the command line.
func Main(args []string) {
	head, subcommand, rest := splitCommand(args)
	// `parity-side` owns its own flags, so it is dispatched BEFORE the shared parser: the parser
	// rejects an unknown flag, and a subcommand with its own contract must not have to be expressible
	// in the serve options.
	if subcommand == "parity-side" || (subcommand == "" && len(head) > 0 && head[0] == "parity-side") {
		parityArgs := rest
		if subcommand == "" {
			parityArgs = head[1:]
		}
		// The driver passes its contract flags after `--`, so the separator is dropped here: it
		// exists to stop a launcher from interpreting them, not to be an argument.
		cleaned := make([]string, 0, len(parityArgs))
		for _, arg := range parityArgs {
			if arg == "--" {
				continue
			}
			cleaned = append(cleaned, arg)
		}
		runParitySide(cleaned)
		return
	}
	var opts Options
	var showVersion, pprofEnabled bool
	remain, err := lessflags.Int("-p,--port", &opts.Port).
		String("-H,--host", &opts.Host).
		String("--home,--data-dir", &opts.DataDir).
		String("--sessions-root", &opts.SessionsRoot).
		String("--session-compression", &opts.Compression).
		Int("--session-read-mib", &opts.SessionReadMiB).
		String("--publish-listen-to", &opts.PublishListenTo).
		String("--assets-dir", &opts.AssetsDir).
		String("--token", &opts.Token).
		String("--proxy-to", &opts.ProxyTo).
		Bool("--pprof", &pprofEnabled).
		String("--provider", &opts.Provider).
		String("--model", &opts.Model).
		String("--reasoning", &opts.Reasoning).
		String("--protocol", &opts.Protocol).
		String("--models", &opts.Models).
		String("--base-url", &opts.BaseURL).
		String("--tool-root", &opts.ToolRoot).
		String("--harness-source", &opts.HarnessSource).
		String("--web-surface", &opts.WebSurfaceURL).
		Bool("--no-harness-context", &opts.DisableHarnessContext).
		StringSlice("--model-listing-dynamic", &opts.ModelListingDynamic).
		Bool("-v,--version", &showVersion).
		Help("-h,--help", serveHelp).
		Parse(head)
	if err != nil {
		if errors.Is(err, lessflags.ErrHelp) {
			return
		}
		fmt.Fprintf(os.Stderr, "dsh-go: %v\n", err)
		fmt.Fprint(os.Stderr, serveHelp)
		os.Exit(2)
	}
	if showVersion {
		printVersion()
		return
	}

	command := subcommand
	subArgs := rest
	if command == "" {
		// No subcommand of its own: the first positional is the command, the
		// way `dsh-go serve --port 8300` has always worked.
		if len(remain) > 0 {
			command = remain[0]
			subArgs = remain[1:]
		} else {
			command = "serve"
		}
	}
	switch command {
	case "serve":
		if len(subArgs) > 0 {
			fmt.Fprintf(os.Stderr, "dsh-go: serve takes no arguments, got %q\n", subArgs)
			os.Exit(2)
		}
		// A packed build carries its gateway, its catalog and the path to its
		// install credential inside the binary; applying them here is what makes
		// `dsh-go serve` on a packed machine work with no flags at all. A
		// normal build leaves every value as it was.
		if err := config.Apply(&opts); err != nil {
			fmt.Fprintf(os.Stderr, "dsh-go: packed config: %v\n", err)
			os.Exit(1)
		}
		opts.Pprof = pprof.NewMemorySwitch(pprofEnabled)
		opts.PprofMemoryDeltaHandler = httppprof.Handler
		serve(opts)
	case "server":
		if len(head) > 0 {
			fmt.Fprintln(os.Stderr, "dsh-go: place server options after 'server pprof <subcommand>'")
			os.Exit(2)
		}
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		err := runServerCommand(ctx, subArgs, os.Stdout)
		stop()
		if err != nil {
			fmt.Fprintf(os.Stderr, "dsh-go: %v\n", err)
			os.Exit(1)
		}
	case "models":
		runModels(subArgs, opts)
	case "session":
		os.Exit(runSession(subArgs, opts, os.Stdout, os.Stderr))
	case "parity-side":
		// The native parity driver's Go side: drive the shared case list and report the facts.
		runParitySide(subArgs)
	case "version":
		printVersion()
	default:
		fmt.Fprintf(os.Stderr, "dsh-go: unknown command %q\n\n%s", command, serveHelp)
		os.Exit(2)
	}
}

func serve(opts host.Options) {
	// Only this command line knows about the embedded capture; a host that
	// mounts the backend brings its own page.
	captured, err := assets.Load(opts.AssetsDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "dsh-go: %v\n", err)
		os.Exit(1)
	}
	opts.Frontend = captured
	srv, cleanup, err := host.NewServer(opts)
	if err != nil {
		fmt.Fprintf(os.Stderr, "dsh-go: %v\n", err)
		os.Exit(1)
	}
	defer cleanup()

	// A signal asks for the same graceful shutdown the route asks for: sessions
	// suspend at their next checkpoint, the record is written, and the process
	// exits. The previous behaviour -- cancel the serve context -- aborted every
	// running turn with a disposal, which is what made a restart look like a
	// crash to every thread it touched.
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(signals)
	go func() {
		if _, ok := <-signals; ok {
			srv.RequestShutdown("signal")
		}
	}()
	if err := srv.Serve(context.Background()); err != nil {
		fmt.Fprintf(os.Stderr, "dsh-go: %v\n", err)
		os.Exit(1)
	}
}

func printVersion() {
	fmt.Printf("dsh-go %s\n", strings.TrimSpace(version.Version))
}
