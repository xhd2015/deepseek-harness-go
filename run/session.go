package run

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	lessflags "github.com/xhd2015/less-flags"

	"github.com/xhd2015/deepseek-harness-go/host"
	"github.com/xhd2015/deepseek-harness-go/session"
	"github.com/xhd2015/deepseek-harness-go/sessiontransfer"
)

const sessionHelp = `
Usage: dsh-go session <command> [options]

Move a session between dsh-go data directories as one complete archive, and
delete one. The archive is one deterministic .tar.gz (dsh-session-archive/v1)
holding a manifest, the session log and its referenced attachments.

Commands:
  export SESSION_ID    write one session's archive (-o FILE, default ./<id>.tar.gz)
  import ARCHIVE       create a session from one complete archive
  delete SESSION_ID    remove a session's files

Run 'dsh-go session <command> -h' for that command's options.

Global options (also accepted after the command):
      --home DIR            data directory (default $DSH_GO_HOME or ~/.dsh-go)
      --sessions-root DIR   session storage root (default <home>/sessions)
  -h, --help                show this help

The .tar.gz file is the whole unit. Chunking, progress and retry across machines
belong to the caller (agent-pro's adapter), not to this command line: dsh-go
only exports to a file and imports from a complete file.
`

const sessionExportHelp = `
Usage: dsh-go session export SESSION_ID [-o FILE] [--json]

Write one complete session archive: the session log, a manifest and every
attachment the log references. The session must be idle.

Options:
  -o, --output FILE    target file (default ./<SESSION_ID>.tar.gz in the current
                       directory); an existing file is replaced atomically
      --json           print one JSON descriptor instead of the summary line
      --home DIR       data directory (default $DSH_GO_HOME or ~/.dsh-go)
      --sessions-root DIR
                       session storage root (default <home>/sessions)
  -h, --help           show this help
`

const sessionImportHelp = `
Usage: dsh-go session import ARCHIVE [--cwd DIR] [--create-cwd] [--id SESSION-ID] [--json]

Create a session from one complete archive file. The imported session gets a new
session id and runs in --cwd; when that differs from the archive's source cwd, the
log's cwd is rewritten and a context note is injected:
  session transferred, cwd changed from <source> to <target>

Options:
      --cwd DIR        working directory for the imported session (default: the
                       source cwd recorded in the archive)
      --create-cwd     create --cwd (and its parents) when it does not exist
      --id SESSION-ID  pin the new session id (default: a new 'session-' id);
                       an existing id is refused
      --json           print one JSON result instead of the summary line
      --home DIR       data directory (default $DSH_GO_HOME or ~/.dsh-go)
      --sessions-root DIR
                       session storage root (default <home>/sessions)
  -h, --help           show this help
`

const sessionDeleteHelp = `
Usage: dsh-go session delete SESSION_ID [--json]

Remove one session's files (its log and directory), its entry in the archive set
and its composer draft. A session with a turn in flight, or one a running dsh-go
holds open, is refused. A session that is already absent is a success.

Options:
      --json           print one JSON result instead of the summary line
      --home DIR       data directory (default $DSH_GO_HOME or ~/.dsh-go)
      --sessions-root DIR
                       session storage root (default <home>/sessions)
  -h, --help           show this help
`

// runSession is the `dsh-go session` command line: a thin I/O adapter over the
// sessiontransfer package, which is also what the HTTP unary methods call. All
// rules (archive format, cwd rewrite, context note, attachment placement,
// refusals) live there; this file only parses flags, reads or writes files and
// decides the exit code.
func runSession(args []string, opts Options, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stdout, sessionHelp)
		return 0
	}
	command := args[0]
	rest := args[1:]
	switch command {
	case "-h", "--help", "help":
		fmt.Fprint(stdout, sessionHelp)
		return 0
	case "export":
		return sessionExport(rest, opts, stdout, stderr)
	case "import":
		return sessionImport(rest, opts, stdout, stderr)
	case "delete":
		return sessionDelete(rest, opts, stdout, stderr)
	default:
		fmt.Fprintf(stderr, "dsh-go: unknown session command %q\n\n%s", command, sessionHelp)
		return 2
	}
}

// sessionBuilder builds a parser whose help writes to stdout and returns instead
// of exiting, so a test can drive the command in process.
func sessionBuilder(stdout io.Writer, helpText string) *lessflags.Builder {
	return (&lessflags.Builder{}).
		HelpFunc("-h,--help", func() { fmt.Fprint(stdout, helpText) }).
		HelpNoExit()
}

// sessionUsageError prints one usage message with that command's help.
func sessionUsageError(stderr io.Writer, helpText, format string, args ...any) int {
	fmt.Fprintf(stderr, "dsh-go: "+format+"\n\n%s", append(args, helpText)...)
	return 2
}

// openSessionStore resolves the data directory and opens the same session store
// the server uses for it (host.OpenStore). It returns the resolved home the
// transfer's sidecar files (attachments, archive set, drafts) live under.
func openSessionStore(opts Options, home, sessionsRoot string) (*session.Store, string, error) {
	if strings.TrimSpace(home) != "" {
		opts.DataDir = strings.TrimSpace(home)
	}
	if strings.TrimSpace(sessionsRoot) != "" {
		opts.SessionsRoot = strings.TrimSpace(sessionsRoot)
	}
	if err := opts.ApplyDefaults(); err != nil {
		return nil, "", err
	}
	store, err := host.OpenStore(opts)
	if err != nil {
		return nil, "", err
	}
	return store, opts.DataDir, nil
}

func sessionExport(args []string, opts Options, stdout, stderr io.Writer) int {
	var (
		outFile      string
		asJSON       bool
		home         string
		sessionsRoot string
	)
	remain, err := sessionBuilder(stdout, sessionExportHelp).
		String("-o,--output", &outFile).
		Bool("--json", &asJSON).
		String("--home,--data-dir", &home).
		String("--sessions-root", &sessionsRoot).
		Parse(args)
	if err != nil {
		if errors.Is(err, lessflags.ErrHelp) {
			return 0
		}
		return sessionUsageError(stderr, sessionExportHelp, "%v", err)
	}
	if len(remain) != 1 {
		return sessionUsageError(stderr, sessionExportHelp, "session export takes one SESSION_ID, got %d arguments", len(remain))
	}
	sessionID := strings.TrimSpace(remain[0])
	if sessionID == "" {
		return sessionUsageError(stderr, sessionExportHelp, "session export needs a SESSION_ID")
	}
	target, display, err := exportTarget(outFile, sessionID)
	if err != nil {
		fmt.Fprintf(stderr, "dsh-go: session export: %v\n", err)
		return 1
	}
	store, resolvedHome, err := openSessionStore(opts, home, sessionsRoot)
	if err != nil {
		fmt.Fprintf(stderr, "dsh-go: session export: %v\n", err)
		return 1
	}
	defer store.Close()
	summary, err := sessiontransfer.Export(context.Background(), store, resolvedHome, sessiontransfer.ExportRequest{
		SessionID: sessionID,
		Path:      target,
	})
	if err != nil {
		fmt.Fprintf(stderr, "dsh-go: session export: %v\n", err)
		return 1
	}
	if asJSON {
		describe := struct {
			SessionID          string   `json:"sessionId"`
			File               string   `json:"file"`
			Format             string   `json:"format"`
			Compression        string   `json:"compression"`
			Size               int64    `json:"size"`
			SHA256             string   `json:"sha256"`
			Attachments        int      `json:"attachments"`
			MissingAttachments []string `json:"missingAttachments"`
		}{
			SessionID:          summary.SessionID,
			File:               display,
			Format:             summary.Format,
			Compression:        summary.Compression,
			Size:               summary.Size,
			SHA256:             summary.SHA256,
			Attachments:        summary.Attachments,
			MissingAttachments: summary.MissingAttachments,
		}
		writeJSONLine(stdout, describe)
	} else {
		fmt.Fprintf(stdout, "exported  %s  →  %s  (%s · sha256 %s%s)\n",
			summary.SessionID, display, humanSize(summary.Size), shortSHA(summary.SHA256), attachmentCount(summary.Attachments))
	}
	for _, id := range summary.MissingAttachments {
		fmt.Fprintf(stderr, "warning: referenced attachment %s was not found in this home and is not in the archive\n", id)
	}
	return 0
}

func sessionImport(args []string, opts Options, stdout, stderr io.Writer) int {
	var (
		cwd          string
		createCwd    bool
		sessionID    string
		asJSON       bool
		home         string
		sessionsRoot string
	)
	remain, err := sessionBuilder(stdout, sessionImportHelp).
		String("--cwd", &cwd).
		Bool("--create-cwd", &createCwd).
		String("--id", &sessionID).
		Bool("--json", &asJSON).
		String("--home,--data-dir", &home).
		String("--sessions-root", &sessionsRoot).
		Parse(args)
	if err != nil {
		if errors.Is(err, lessflags.ErrHelp) {
			return 0
		}
		return sessionUsageError(stderr, sessionImportHelp, "%v", err)
	}
	if len(remain) != 1 {
		return sessionUsageError(stderr, sessionImportHelp, "session import takes one ARCHIVE, got %d arguments", len(remain))
	}
	archive := strings.TrimSpace(remain[0])
	if archive == "" {
		return sessionUsageError(stderr, sessionImportHelp, "session import needs an ARCHIVE file")
	}
	absArchive, err := filepath.Abs(archive)
	if err != nil {
		fmt.Fprintf(stderr, "dsh-go: session import: %v\n", err)
		return 1
	}
	targetCwd := strings.TrimSpace(cwd)
	if targetCwd == "" {
		recorded, ok, readErr := sessiontransfer.DefaultImportCwd(absArchive)
		if readErr != nil {
			fmt.Fprintf(stderr, "dsh-go: session import: %v\n", readErr)
			return 1
		}
		if !ok {
			return sessionUsageError(stderr, sessionImportHelp, "the archive records no source cwd; pass --cwd DIR")
		}
		targetCwd = recorded
	}
	absCwd, err := filepath.Abs(targetCwd)
	if err != nil {
		fmt.Fprintf(stderr, "dsh-go: session import: %v\n", err)
		return 1
	}
	_, statErr := os.Stat(absCwd)
	cwdExisted := statErr == nil

	store, resolvedHome, err := openSessionStore(opts, home, sessionsRoot)
	if err != nil {
		fmt.Fprintf(stderr, "dsh-go: session import: %v\n", err)
		return 1
	}
	defer store.Close()
	result, err := sessiontransfer.Import(context.Background(), store, resolvedHome, sessiontransfer.ImportRequest{
		Path:      absArchive,
		Cwd:       absCwd,
		CreateCwd: createCwd,
		SessionID: sessionID,
	})
	if err != nil {
		fmt.Fprintf(stderr, "dsh-go: session import: %v\n", err)
		return 1
	}
	if asJSON {
		describe := struct {
			File string `json:"file"`
			sessiontransfer.ImportResult
		}{File: archive, ImportResult: result}
		writeJSONLine(stdout, describe)
	} else {
		notes := make([]string, 0, 3)
		if !cwdExisted && createCwd {
			notes = append(notes, "cwd created")
		}
		if result.ContextInjected {
			notes = append(notes, "context note injected")
		}
		if total := result.AttachmentsWritten + result.AttachmentsReused; total > 0 {
			notes = append(notes, fmt.Sprintf("%d attachment%s", total, plural(total)))
		}
		line := fmt.Sprintf("imported  %s  →  %s  %s", archive, result.SessionID, result.Cwd)
		if len(notes) > 0 {
			line += "  (" + strings.Join(notes, " · ") + ")"
		}
		fmt.Fprintln(stdout, line)
	}
	return 0
}

func sessionDelete(args []string, opts Options, stdout, stderr io.Writer) int {
	var (
		asJSON       bool
		home         string
		sessionsRoot string
	)
	remain, err := sessionBuilder(stdout, sessionDeleteHelp).
		Bool("--json", &asJSON).
		String("--home,--data-dir", &home).
		String("--sessions-root", &sessionsRoot).
		Parse(args)
	if err != nil {
		if errors.Is(err, lessflags.ErrHelp) {
			return 0
		}
		return sessionUsageError(stderr, sessionDeleteHelp, "%v", err)
	}
	if len(remain) != 1 {
		return sessionUsageError(stderr, sessionDeleteHelp, "session delete takes one SESSION_ID, got %d arguments", len(remain))
	}
	sessionID := strings.TrimSpace(remain[0])
	if sessionID == "" {
		return sessionUsageError(stderr, sessionDeleteHelp, "session delete needs a SESSION_ID")
	}
	store, resolvedHome, err := openSessionStore(opts, home, sessionsRoot)
	if err != nil {
		fmt.Fprintf(stderr, "dsh-go: session delete: %v\n", err)
		return 1
	}
	defer store.Close()
	result, err := sessiontransfer.Delete(context.Background(), store, resolvedHome, sessiontransfer.DeleteRequest{SessionID: sessionID})
	if err != nil {
		fmt.Fprintf(stderr, "dsh-go: session delete: %v\n", err)
		return 1
	}
	if asJSON {
		writeJSONLine(stdout, result)
	} else if result.AlreadyAbsent {
		fmt.Fprintf(stdout, "deleted  %s  (already absent)\n", result.SessionID)
	} else {
		fmt.Fprintf(stdout, "deleted  %s\n", result.SessionID)
	}
	return 0
}

// exportTarget resolves the archive's target file: -o as given (made absolute
// for the operation) or ./<sessionId>.tar.gz in the current directory. The
// returned display path is what the summary line reports.
func exportTarget(outFile, sessionID string) (target string, display string, err error) {
	if strings.TrimSpace(outFile) != "" {
		abs, err := filepath.Abs(outFile)
		if err != nil {
			return "", "", err
		}
		return abs, outFile, nil
	}
	cwd, err := os.Getwd()
	if err != nil {
		return "", "", err
	}
	name := sessionID + ".tar.gz"
	return filepath.Join(cwd, name), "./" + name, nil
}

// humanSize renders bytes as the short form a summary line uses.
func humanSize(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 0
	for value := n / unit; value >= unit; value /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %ciB", float64(n)/float64(div), "KMGTPE"[exp])
}

func shortSHA(sha string) string {
	if len(sha) > 12 {
		return sha[:12] + "…"
	}
	return sha
}

func attachmentCount(n int) string {
	if n == 0 {
		return ""
	}
	return fmt.Sprintf(" · %d attachment%s", n, plural(n))
}

func plural(n int) string {
	if n == 1 {
		return ""
	}
	return "s"
}

func writeJSONLine(w io.Writer, value any) {
	raw, err := json.Marshal(value)
	if err != nil {
		return
	}
	fmt.Fprintln(w, string(raw))
}
