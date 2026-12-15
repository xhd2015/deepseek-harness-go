// usage: go run ./script/restart/local-agent-managed
//
// Rebuild dsh-go, restart the service local-agent manages, and show both halves of
// the restart while it happens.
//
// This is the behaviour that used to live in a personal ~/Scripts/restart-dsh-go
// shell script, moved into the checkout so the repository is its single source and
// the shim never grows logic again. The name states the precondition: a local-agent
// service owns the process, so this script asks that supervisor to restart it
// rather than replacing itself with a server (which is what `script/restart-eluc`
// does for a self-served process).
//
// Two things it does that the shell version could not:
//
//   - it asks the old process to shut down gracefully over POST /api/shutdown and
//     prints the drain as it happens, so running sessions suspend at their next
//     checkpoint instead of being aborted;
//   - it follows GET /api/startup/events on the new process, so what the boot
//     restored is visible rather than inferred from a health check.
//
// A dsh-go older than those routes still works: the shutdown step warns and the
// restart falls back to a plain supervisor restart.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	lessflags "github.com/xhd2015/less-flags"

	"github.com/xhd2015/deepseek-harness-go/build"
)

const (
	// defaultService is the local-agent service this checkout's server runs as.
	defaultService = "dsh-go"
	// defaultPort is the port that service serves on when nothing says otherwise.
	defaultPort = 8300
	// defaultTimeout bounds the wait for the health endpoint after a restart.
	defaultTimeout = 60 * time.Second
	// pollInterval is how often the health endpoint is asked.
	pollInterval = 250 * time.Millisecond

	shutdownPath      = "/api/shutdown"
	startupEventsPath = "/api/startup/events"
	healthPath        = "/healthz"
	listenHost        = "127.0.0.1"

	// logTailLines is how much of the service log a failed restart shows.
	logTailLines = "40"
)

const help = `
Usage: go run ./script/restart/local-agent-managed [options]

Rebuild dsh-go from this checkout, restart the local-agent service that runs it,
and print the graceful shutdown and the boot that follows.

Run it from anywhere inside the checkout. The repository root is discovered by
walking up from the working directory.

Options:
      --service NAME    local-agent service to restart (default dsh-go)
      --port PORT       port the service serves on (default: the service's own, else 8300)
      --home DIR        data directory passed to serve (default ~/.dsh-go)
      --bin-dir DIR     where script/install writes the binary (default ~/.local/bin)
      --root DIR        the checkout to build (default: discovered from the working directory)
      --timeout SECONDS how long to wait for /healthz after the restart (default 60)
      --no-build        restart whatever is installed, without rebuilding
      --dry-run         print what would happen; change nothing
  -h, --help            show this help

The service is left pointed at the standalone binary (BIN/dsh-go serve --port N
--home DIR); a service running something else is rewritten before it restarts.
`

func main() {
	if err := run(os.Args[1:], defaultDeps()); err != nil {
		fmt.Fprintf(os.Stderr, "restart-dsh-go: %v\n", err)
		os.Exit(1)
	}
}

// deps are the process seams. Every one is replaced in tests, so the whole
// sequence -- drain, build, rewrite, restart, health, startup -- runs without
// local-agent, go, or a live server.
type deps struct {
	stdout io.Writer
	stderr io.Writer
	// run executes one command in dir with its stdio wired to the caller.
	run func(dir string, stdout, stderr io.Writer, name string, args ...string) error
	// lookPath resolves an executable the way the shell would.
	lookPath func(file string) (string, error)
	// client answers HTTP requests; tests hand back canned SSE bodies.
	client *http.Client
	// urlFor builds one endpoint's URL. Ordinary runs address the loopback port;
	// a test addresses its own server, so no test can reach a live dsh-go.
	urlFor func(port int, path string) string
	// sleep waits between health polls.
	sleep func(time.Duration)
	// home is the user's home directory, for the default data dir.
	home string
	// now is the clock, so a test can keep the summary deterministic.
	now func() time.Time
}

func defaultDeps() *deps {
	return &deps{
		stdout:   os.Stdout,
		stderr:   os.Stderr,
		run:      runCommand,
		lookPath: exec.LookPath,
		client:   &http.Client{},
		urlFor:   func(port int, path string) string { return fmt.Sprintf("http://%s:%d%s", listenHost, port, path) },
		sleep:    time.Sleep,
		home:     userHome(),
		now:      time.Now,
	}
}

// service is one block of `local-agent service list`.
type service struct {
	Name    string
	ID      string
	Status  string
	PID     string
	Command string
	WorkDir string
	Port    string
	LogPath string
}

// options is the parsed command line.
type options struct {
	service string
	port    int
	portSet bool
	home    string
	binDir  string
	root    string
	timeout time.Duration
	noBuild bool
	dryRun  bool
}

func run(args []string, d *deps) error {
	opts, err := parseOptions(args, d)
	if err != nil || opts == nil {
		return err
	}
	root, err := resolveRoot(opts.root, d)
	if err != nil {
		return err
	}
	for _, tool := range []string{"go", "local-agent"} {
		if _, err := d.lookPath(tool); err != nil {
			return fmt.Errorf("%s is not on PATH", tool)
		}
	}
	before, err := d.serviceByName(opts.service)
	if err != nil {
		return err
	}
	port := opts.port
	if !opts.portSet {
		if value, ok := parsePort(before.Port); ok {
			port = value
		}
	}
	binDir := opts.binDir
	if binDir == "" {
		binDir = filepath.Join(d.home, ".local", "bin")
	}
	binary := filepath.Join(binDir, "dsh-go")
	command := fmt.Sprintf("%s serve --port %d --home %s", binary, port, opts.home)

	say(d, "restarting %s on port %d", opts.service, port)
	if opts.dryRun {
		say(d, "would: POST %s", d.urlFor(port, shutdownPath))
		say(d, "would: local-agent service stop %s after the drain, so the supervisor does not restart during the build", opts.service)
		if !opts.noBuild {
			say(d, "would: (cd %s && go run ./script/install --dir %s)", root, binDir)
		}
		if strings.TrimSpace(before.Command) != command {
			say(d, "would: local-agent service update %s --command %s", opts.service, command)
		}
		say(d, "would: local-agent service restart %s", opts.service)
		say(d, "would: follow %s", d.urlFor(port, startupEventsPath))
		return nil
	}

	// The old process is asked to stop before anything is built: a build that
	// cannot be installed is wasted work, and the drain is the step that makes a
	// restart survivable for the sessions running in it.
	ranShutdown, err := shutDown(d, port)
	if err != nil {
		return err
	}
	if ranShutdown {
		// The drain reported its own exit, so the supervisor must now agree the
		// process is gone. Asking it, rather than the port, is the difference
		// between "the service stopped" and "somebody else answers on that port".
		if drained, err := d.serviceByName(opts.service); err == nil &&
			strings.EqualFold(drained.Status, "running") && drained.PID == before.PID {
			return fmt.Errorf("the drain finished but the service still runs pid %s; something else is keeping it alive", before.PID)
		}
		// The drain ended the process on its own, so the supervisor saw an
		// unexpected exit and its crash ladder is about to start a replacement
		// while the build replaces the binary that replacement would execute.
		// Keep it stopped until the new build is installed; the explicit
		// restart below is what starts it.
		say(d, "holding the supervisor stopped while the binary is replaced")
		if err := d.run("", d.stdout, d.stderr, "local-agent", "service", "stop", opts.service); err != nil {
			return fmt.Errorf("local-agent service stop %s: %w", opts.service, err)
		}
	}

	if !opts.noBuild {
		say(d, "building from %s", root)
		if err := d.run(root, d.stdout, d.stderr, "go", "run", "./script/install", "--dir", binDir); err != nil {
			return fmt.Errorf("build failed: %w", err)
		}
	}
	if info, err := os.Stat(binary); err != nil || info.IsDir() {
		return fmt.Errorf("no binary at %s after the build", binary)
	}

	if strings.TrimSpace(before.Command) != command {
		say(d, "pointing the service at the built binary")
		if err := d.run("", d.stdout, d.stderr, "local-agent", "service", "update", opts.service, "--command", command); err != nil {
			return fmt.Errorf("local-agent service update %s: %w", opts.service, err)
		}
	}

	say(d, "restarting the service %s", opts.service)
	if err := d.run("", d.stdout, d.stderr, "local-agent", "service", "restart", opts.service); err != nil {
		return fmt.Errorf("local-agent service restart %s: %w", opts.service, err)
	}
	if err := awaitHealth(d, port, opts.timeout); err != nil {
		showServiceLog(d, opts.service)
		return err
	}
	after, err := d.serviceByName(opts.service)
	if err != nil {
		return err
	}
	if before.PID != "" && before.PID != "unavailable" && after.PID == before.PID {
		showServiceLog(d, opts.service)
		return fmt.Errorf("the service still runs pid %s; it was not replaced", before.PID)
	}
	// The boot report is the half a health check cannot see: which sessions the
	// previous process left behind and what this one did with them.
	followStartup(d, port)

	built := versionOf(d, binary)
	source := sourceState(root, d)
	say(d, "done")
	fmt.Fprintf(d.stdout, "  binary    %s\n", built)
	fmt.Fprintf(d.stdout, "  source    %s (%s)\n", root, source)
	fmt.Fprintf(d.stdout, "  server    http://localhost:%d (pid %s, was %s)\n", port, after.PID, orNone(before.PID))
	return nil
}

// parseOptions reads the command line.
func parseOptions(args []string, d *deps) (*options, error) {
	var (
		serviceName string
		port        int
		home        string
		binDir      string
		root        string
		timeout     int
		noBuild     bool
		dryRun      bool
	)
	remain, err := lessflags.String("--service", &serviceName).
		Int("--port", &port).
		String("--home", &home).
		String("--bin-dir", &binDir).
		String("--root", &root).
		Int("--timeout", &timeout).
		Bool("--no-build", &noBuild).
		Bool("--dry-run", &dryRun).
		Help("-h,--help", help).
		Parse(args)
	if err != nil {
		if errors.Is(err, lessflags.ErrHelp) {
			return nil, nil
		}
		return nil, err
	}
	if len(remain) > 0 {
		return nil, fmt.Errorf("unexpected arguments %q", remain)
	}
	opts := &options{
		service: serviceName,
		port:    port,
		home:    home,
		binDir:  binDir,
		root:    root,
		noBuild: noBuild,
		dryRun:  dryRun,
	}
	if opts.service == "" {
		opts.service = defaultService
	}
	opts.portSet = port != 0
	if !opts.portSet {
		opts.port = defaultPort
	}
	if opts.home == "" {
		opts.home = filepath.Join(d.home, ".dsh-go")
	}
	if timeout > 0 {
		opts.timeout = time.Duration(timeout) * time.Second
	} else {
		opts.timeout = defaultTimeout
	}
	return opts, nil
}

// resolveRoot finds the checkout to build.
func resolveRoot(explicit string, d *deps) (string, error) {
	if strings.TrimSpace(explicit) != "" {
		absolute, err := filepath.Abs(explicit)
		if err != nil {
			return "", err
		}
		if _, err := os.Stat(filepath.Join(absolute, "go.mod")); err != nil {
			return "", fmt.Errorf("%s is not a module checkout", absolute)
		}
		return absolute, nil
	}
	return build.FindRoot()
}

// serviceByName reads one service definition from the supervisor.
//
// The listing is captured rather than printed: it is read for Status, PID and
// Port, and a table nobody asked for would bury the steps this command exists to
// show.
func (d *deps) serviceByName(name string) (service, error) {
	captured := &bytes.Buffer{}
	if err := d.run("", captured, d.stderr, "local-agent", "service", "list", "--all"); err != nil {
		return service{}, fmt.Errorf("local-agent service list: %w", err)
	}
	list, err := listServices(captured)
	if err != nil {
		return service{}, err
	}
	for _, item := range list {
		if item.Name == name {
			return item, nil
		}
	}
	names := make([]string, 0, len(list))
	for _, item := range list {
		names = append(names, item.Name)
	}
	sort.Strings(names)
	return service{}, fmt.Errorf("no service named %q (local-agent service list: %s)", name, strings.Join(names, ", "))
}

// listServices parses `local-agent service list` into blocks. The command has no
// JSON form, so the text is the only shape available; it is parsed whole here
// rather than field by field in the caller, so Status, PID and Port are all
// readable instead of re-derived with lsof.
func listServices(r io.Reader) ([]service, error) {
	scanner := bufio.NewScanner(r)
	var out []service
	current := map[string]string{}
	flush := func() {
		if len(current) > 0 && current["Name"] != "" {
			out = append(out, service{
				Name:    current["Name"],
				ID:      current["ID"],
				Status:  current["Status"],
				PID:     current["PID"],
				Command: current["Command"],
				WorkDir: current["Work Dir"],
				Port:    current["Port"],
				LogPath: current["Log Path"],
			})
		}
		current = map[string]string{}
	}
	for scanner.Scan() {
		line := scanner.Text()
		index := strings.Index(line, ":")
		if index < 0 {
			continue
		}
		key := strings.TrimSpace(line[:index])
		value := strings.TrimSpace(line[index+1:])
		if key == "Name" {
			flush()
		}
		current[key] = value
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	flush()
	return out, nil
}

// shutDown asks the old process to drain. It reports whether a stream was
// followed, so the caller can tell "the old server is gone" from "nothing was
// running" or "this build has no such route".
func shutDown(d *deps, port int) (bool, error) {
	request, err := http.NewRequest(http.MethodPost, d.urlFor(port, shutdownPath), nil)
	if err != nil {
		return false, err
	}
	response, err := d.client.Do(request)
	if err != nil {
		// Nothing is listening: a stopped service is not a failure.
		warn(d, "no server answered on port %d; nothing to drain", port)
		return false, nil
	}
	defer response.Body.Close()
	switch response.StatusCode {
	case http.StatusOK:
		say(d, "draining the running sessions")
		follow(d, response.Body, "    ")
		return true, nil
	case http.StatusNotFound, http.StatusMethodNotAllowed, http.StatusNotImplemented:
		warn(d, "this dsh-go has no %s; restarting without a drain (running turns will be aborted)", shutdownPath)
		return false, nil
	case http.StatusUnauthorized:
		warn(d, "the server rejected %s (401); restarting without a drain", shutdownPath)
		return false, nil
	default:
		warn(d, "%s answered %s; restarting without a drain", shutdownPath, response.Status)
		return false, nil
	}
}

// followStartup prints the new process's boot report.
func followStartup(d *deps, port int) {
	response, err := d.client.Get(d.urlFor(port, startupEventsPath))
	if err != nil {
		warn(d, "no startup report: %v", err)
		return
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		warn(d, "this dsh-go has no %s (%s)", startupEventsPath, response.Status)
		return
	}
	say(d, "what the boot restored")
	follow(d, response.Body, "    ")
}

// follow prints one SSE stream until a finished record, so the caller sees the
// phase end for the same reason the server ended it.
func follow(d *deps, body io.Reader, indent string) {
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 64*1024), 1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		switch {
		case strings.HasPrefix(line, "data: "):
			payload := strings.TrimPrefix(line, "data: ")
			fmt.Fprintf(d.stdout, "%s%s\n", indent, describeRecord(payload))
			if recordKind(payload) == "finished" {
				return
			}
		case line == "":
			// A frame boundary: nothing to print.
		}
	}
}

// describeRecord renders one lifecycle record as the line a person reads.
func describeRecord(payload string) string {
	var record map[string]any
	if err := json.Unmarshal([]byte(payload), &record); err != nil {
		return payload
	}
	kind, _ := record["kind"].(string)
	if kind == "" {
		return payload
	}
	parts := []string{kind}
	for _, key := range []string{"id", "action", "state", "error", "addr", "running", "paused", "aborted", "total", "restored", "failed", "ms", "elapsedMs"} {
		value, ok := record[key]
		if !ok {
			continue
		}
		parts = append(parts, fmt.Sprintf("%s=%v", key, value))
	}
	return strings.Join(parts, " ")
}

// recordKind reads one record's kind.
func recordKind(payload string) string {
	var record struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal([]byte(payload), &record); err != nil {
		return ""
	}
	return record.Kind
}

// awaitHealth waits for the port to answer, so a restart is not reported before
// the server is able to.
func awaitHealth(d *deps, port int, timeout time.Duration) error {
	deadline := d.now().Add(timeout)
	for {
		if answers, _ := healthAnswers(d, port); answers {
			return nil
		}
		if d.now().After(deadline) {
			return fmt.Errorf("http://%s:%d%s did not answer within %s", listenHost, port, healthPath, timeout)
		}
		d.sleep(pollInterval)
	}
}

// healthAnswers reports whether the port answers at all.
func healthAnswers(d *deps, port int) (bool, error) {
	response, err := d.client.Get(d.urlFor(port, healthPath))
	if err != nil {
		return false, err
	}
	defer response.Body.Close()
	return true, nil
}

// versionOf reports the installed binary's version line.
func versionOf(d *deps, binary string) string {
	out := &strings.Builder{}
	if err := d.run("", out, d.stderr, binary, "--version"); err != nil {
		return binary
	}
	line := strings.TrimSpace(out.String())
	if line == "" {
		return binary
	}
	return strings.SplitN(line, "\n", 2)[0]
}

// sourceState names what the checkout is at: its tag, else a short revision.
func sourceState(root string, d *deps) string {
	out := &strings.Builder{}
	if err := d.run(root, out, io.Discard, "git", "describe", "--tags", "--exact-match", "HEAD"); err == nil {
		if tag := strings.TrimSpace(out.String()); tag != "" {
			return tag
		}
	}
	out.Reset()
	if err := d.run(root, out, io.Discard, "git", "rev-parse", "--short", "HEAD"); err == nil {
		if rev := strings.TrimSpace(out.String()); rev != "" {
			return rev
		}
	}
	return "unknown"
}

// showServiceLog puts the service's own last lines on screen when a restart
// reported success but the server does not answer.
func showServiceLog(d *deps, name string) {
	warn(d, "last lines of the %s log:", name)
	_ = d.run("", d.stderr, d.stderr, "local-agent", "service", "logs", "--lines", logTailLines, name)
}

// parsePort reads the port from a service's Port field, which may carry an
// annotation after the number.
func parsePort(raw string) (int, bool) {
	fields := strings.Fields(raw)
	if len(fields) == 0 {
		return 0, false
	}
	value, err := strconv.Atoi(fields[0])
	if err != nil || value <= 0 {
		return 0, false
	}
	return value, true
}

// orNone renders an empty pid for the summary.
func orNone(value string) string {
	if value == "" {
		return "none"
	}
	return value
}

// say prints a step marker.
func say(d *deps, format string, args ...any) {
	fmt.Fprintf(d.stdout, "\033[1;34m==>\033[0m "+format+"\n", args...)
}

// warn prints a non-fatal problem.
func warn(d *deps, format string, args ...any) {
	fmt.Fprintf(d.stderr, "warning: "+format+"\n", args...)
}

// runCommand runs one command with the caller's streams, so a build's output is
// the user's output.
func runCommand(dir string, stdout, stderr io.Writer, name string, args ...string) error {
	cmd := exec.Command(name, args...)
	if dir != "" {
		cmd.Dir = dir
	}
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	cmd.Stdin = os.Stdin
	return cmd.Run()
}

// userHome is the user's home directory.
func userHome() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return home
}
