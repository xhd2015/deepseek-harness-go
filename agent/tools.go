package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/schedule"
	"github.com/xhd2015/deepseek-harness-go/session"
	"github.com/xhd2015/dot-pkgs/go-pkgs/pathfmt"
)

const (
	toolOutputLimit = 256 * 1024

	readLineLimit     = 2000
	readMaxLineLength = 2000
	readMaxBytes      = 50 * 1024
	globResultLimit   = 100
	grepMatchLimit    = 250
	grepMaxLineBytes  = 2000
	// searchToolTimeout bounds glob and grep, DSH's SEARCH_TIMEOUT_MS. Both shell
	// out to ripgrep over a caller-chosen root, and a root like a home directory
	// with `--no-ignore --hidden --sort=modified` can take minutes: without a
	// budget the batch waits forever and the turn with it.
	searchToolTimeout  = 30 * time.Second
	bashMaxOutputBytes = 64 * 1000
	bashDefaultTimeout = 120 * time.Second
	bashMaxTimeout     = 600 * time.Second
)

// ToolInvocation is one tool call in its session context. Cwd is the session
// workspace; SessionDir is where oversized search results are spilled.
type ToolInvocation struct {
	SessionID  string
	SessionDir string
	Cwd        string
	Name       string
	Arguments  string
	CallID     string
	RootCallID string
	// Emit appends a log-only side-effect event to the owning session.
	Emit func(eventType string, data any) error
	// Notify schedules a completion notice for the owning session.
	Notify func(text string)
	// Session is the owning session, when the invocation is model-authored.
	Session *session.Session
}

// ToolOutcome is one model-facing tool result. Content overrides the single
// text block when a tool returns structured blocks such as an image.
type ToolOutcome struct {
	Text    string
	IsError bool
	Content []any
	Meta    any
	Present any
	// Handoff reports a call a graceful shutdown took over before it produced a
	// result. It is not an outcome: nothing is recorded for it, and the turn stops
	// without closing its step, so the next process can resume the work. Reporting
	// it as an error would end the call on disk and lose what it was waiting for.
	Handoff bool
}

// ToolExecutor hosts the core tools this backend exposes. Every call resolves
// relative paths against its invocation's workspace, so one executor serves
// all sessions.
type ToolExecutor struct {
	root       string
	permission string
	sandbox    string
	// approval is the session's approval policy, needed to decide whether a denial
	// may offer an escalation the user could approve.
	approval string
	// askApproval runs one escalation through the approval gate. Nil means this
	// executor cannot ask, so a widened retry fails closed instead of proceeding.
	// The ctx is the call's own: a cancelled turn ends the wait as `cancelled`.
	askApproval func(ctx context.Context, inv ToolInvocation, requested, effective, command string) ApprovalOutcome
	// askQuestion runs one ask_user_question through the question gate. Nil means
	// this deployment cannot show questions, so the call fails closed instead of
	// waiting for a page that is not there.
	askQuestion func(inv ToolInvocation, items []QuestionItem, timed bool, timeout time.Duration) (QuestionReply, error)
	// yieldWait reports the channel a long call watches for a user message, and
	// whether one is already queued. Nil means this executor cannot yield, which is
	// the behaviour every tool had before steer could interrupt a step.
	yieldWait func(sess *session.Session) (<-chan struct{}, bool)
	// questionMode selects the model-facing schema, and questionTimeout is the
	// timed schema's default foreground window.
	questionMode    QuestionMode
	questionTimeout time.Duration
	dshHome         string
	// pwshPath is the explicit PowerShell executable, when configured.
	pwshPath string
	// tempMu guards tempDirs, this executor's per-session private temp directories.
	tempMu   sync.Mutex
	tempDirs map[string]string
	enabled  bool
	initErr  error
	// timeouts is the name→budget table built from the definitions, and the once
	// that fills it.
	timeoutsOnce sync.Once
	timeouts     map[string]time.Duration
	schedule     *schedule.Service
	jobs         *jobManager
	// skills is the catalog this executor can load by name. It is resolved once
	// per executor so a load does not walk the directories again.
	skills []SkillDefinition
}

// NewToolExecutor canonicalizes the configured workspace. An empty root uses
// the process working directory, matching the DSH default workspace.
func NewToolExecutor(root string) *ToolExecutor {
	executor := &ToolExecutor{permission: "danger-full-access", sandbox: "danger-full-access", jobs: newJobManager()}
	if strings.TrimSpace(root) == "" {
		cwd, err := os.Getwd()
		if err != nil {
			executor.initErr = err
			return executor
		}
		root = cwd
	}
	resolved, err := canonicalDir(root)
	if err != nil {
		executor.initErr = err
		return executor
	}
	executor.root = resolved
	executor.enabled = true
	return executor
}

// SetDSHHome records the harness home exported to shell commands as
// DSH_HOME. Sessions store this value at startup so every child observes the
// same harness identity.
func (e *ToolExecutor) SetDSHHome(home string) {
	if e == nil {
		return
	}
	e.dshHome = home
}

// SetSkills records the catalog the skill tool may load from.
func (e *ToolExecutor) SetSkills(skills []SkillDefinition) {
	if e == nil {
		return
	}
	e.skills = skills
}

// SetPolicy records the permission/sandbox modes used for mutation checks.
func (e *ToolExecutor) SetPolicy(permission, sandbox string) {
	if e == nil {
		return
	}
	if permission != "" {
		e.permission = permission
	}
	if sandbox != "" {
		e.sandbox = sandbox
	}
}

// Enabled reports whether the executor has a usable workspace root.
func (e *ToolExecutor) Enabled() bool { return e != nil && e.enabled }

// InitError reports why a configured root was rejected.
func (e *ToolExecutor) InitError() error {
	if e == nil {
		return nil
	}
	return e.initErr
}

// Definitions returns the model-facing tool definitions.
func (e *ToolExecutor) Definitions() []llm.ToolDef {
	if !e.Enabled() {
		return nil
	}
	definitions := []llm.ToolDef{}
	// The shell tool is this build's, or absent. Its parameter surface is shared
	// with the definition function so the two dialects cannot drift.
	if shell, ok := e.shellToolDefinition(); ok {
		definitions = append(definitions, shell)
	}
	definitions = append(definitions,
		llm.ToolDef{
			Name:        workingDirectoryToolName,
			Description: workingDirectoryDescription,
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cd": map[string]any{
						"type":        "string",
						"description": "Existing directory to enter. Omit to read the current directory.",
					},
				},
			},
		},
		llm.ToolDef{
			Name:        presentToolName,
			Description: presentDescription,
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"files": map[string]any{
						"type":        "array",
						"description": "Usually the 1-2 most important deliverables; at most 4 per call.",
						"items": map[string]any{
							"type":                 "object",
							"additionalProperties": false,
							"properties": map[string]any{
								"path": map[string]any{
									"type":        "string",
									"description": "Path of an existing regular file. Relative paths use the Session working directory.",
								},
								"description": map[string]any{
									"type":        "string",
									"description": "Brief description for the user.",
								},
							},
							"required": []string{"path"},
						},
					},
				},
				"required": []string{"files"},
			},
		},
		llm.ToolDef{
			Name:        skillToolName,
			Description: skillDescription,
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"name": map[string]any{
						"type":        "string",
						"description": "The skill's name from the available skills list. Required unless `optional_explicit_path` names the file.",
					},
					"optional_explicit_path": map[string]any{
						"type":        "string",
						"description": "A skill file to load by path, for a skill outside the session's skill directories. May start with `~/`. Must end with `.md`.",
					},
				},
				"required":             []any{},
				"additionalProperties": false,
			},
		},
		llm.ToolDef{
			Name:        getGoalToolName,
			Description: getGoalDescription,
			Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
		},
		llm.ToolDef{
			Name:        createGoalToolName,
			Description: createGoalDescription,
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"objective": map[string]any{
						"type":        "string",
						"description": "The concrete completion objective inferred from the direct human request.",
					},
					"max_goal_rounds": map[string]any{
						"type":        "number",
						"description": "Optional positive safe-integer limit on automatic continuation rounds.",
					},
				},
				"required": []string{"objective"},
			},
		},
		llm.ToolDef{
			Name:        updateGoalToolName,
			Description: updateGoalDescription,
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"goal_id": map[string]any{
						"type":        "string",
						"description": "Exact id returned by get_goal.",
					},
					"revision": map[string]any{
						"type":        "number",
						"description": "Exact positive revision returned by get_goal.",
					},
					"action": map[string]any{
						"type":        "string",
						"description": "edit, pause, and resume require a direct top-level human request. complete and blocked are also allowed during an automatic continuation of this goal; blocked is rejected before the configured minimum round count.",
						"enum":        []string{"edit", "pause", "resume", "complete", "blocked"},
					},
					"objective": map[string]any{
						"type":        "string",
						"description": "Replacement objective; valid only with action edit.",
					},
					"max_goal_rounds": map[string]any{
						"type":        "number",
						"description": "Replacement cap; valid only with action edit.",
					},
					"blocked_reason": map[string]any{
						"type":        "string",
						"description": "Required only with action blocked: the concrete condition that persisted across rounds and blocks progress.",
					},
				},
				"required": []string{"goal_id", "revision", "action"},
			},
		},
		llm.ToolDef{
			Name:        askUserQuestionToolName,
			Description: e.askUserQuestionDescription(),
			Parameters:  e.askUserQuestionParameters(),
		},
		llm.ToolDef{
			Name:        "read",
			Description: "Read a UTF-8 text file and return line-numbered content, with the file_digest an edit or apply_patch can take. A directory is listed instead of read.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"file_path": map[string]any{"type": "string", "description": "Path to read, resolved by the filesystem backend."},
					"offset":    map[string]any{"type": "number", "description": "1-based first line to return (first entry, when the path is a directory). Defaults to 1."},
					"limit":     map[string]any{"type": "number", "description": "Maximum number of lines (entries) to return. Defaults to 2000, or 200 for a directory."},
				},
				"required": []string{"file_path"},
			},
		},
		llm.ToolDef{
			Name:        "write",
			Description: "Create or fully replace a UTF-8 text file.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"file_path": map[string]any{"type": "string", "description": "Path to write, resolved by the filesystem backend. Provide `file_path` before `content` in the arguments."},
					"content":   map[string]any{"type": "string", "description": "Full UTF-8 text content to write."},
					"sandbox_permissions": map[string]any{
						"type":        "string",
						"description": "The narrowest wider sandbox mode for a one-shot retry of the exact operation the sandbox just denied; the retry asks the user for approval.",
						"enum":        []string{"workspace-write", "danger-full-access"},
					},
					"justification": map[string]any{
						"type":        "string",
						"description": "Required with sandbox_permissions: one sentence for the user explaining why this exact file operation needs the wider access. Use the language of the user’s current request.",
					},
				},
				"required": []string{"file_path", "content"},
			},
		},
		llm.ToolDef{
			Name:        "edit",
			Description: "Edit an existing UTF-8 text file by replacing literal text. The edit always applies; pass the file_digest a read or a previous edit returned and the result says whether the file changed since then.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"file_path":   map[string]any{"type": "string", "description": "Path to edit, resolved by the filesystem backend. Provide `file_path` before `old_string` and `new_string` in the arguments."},
					"old_string":  map[string]any{"type": "string", "description": "Literal text to replace."},
					"new_string":  map[string]any{"type": "string", "description": "Literal replacement text. Use an empty string to delete the match."},
					"replace_all": map[string]any{"type": "boolean", "description": "Replace all matches. Defaults to false; when false, old_string must appear exactly once."},
					"file_digest": map[string]any{"type": "string", "description": "Opaque digest of this file's content, taken from an earlier read or edit of it. Optional; when given, the result reports whether the file changed since that reading."},
					"sandbox_permissions": map[string]any{
						"type":        "string",
						"description": "The narrowest wider sandbox mode for a one-shot retry of the exact operation the sandbox just denied; the retry asks the user for approval.",
						"enum":        []string{"workspace-write", "danger-full-access"},
					},
					"justification": map[string]any{
						"type":        "string",
						"description": "Required with sandbox_permissions: one sentence for the user explaining why this exact file operation needs the wider access. Use the language of the user’s current request.",
					},
				},
				"required":             []string{"file_path", "old_string", "new_string"},
				"additionalProperties": false,
			},
		},
		applyPatchDefinition(),
		llm.ToolDef{
			Name:        "glob",
			Description: "Find files, not directories, whose paths match a glob pattern, including hidden and ignored files. Returns up to 100 paths in modification-time order; a larger result is sampled across top-level entries and reports where the complete list was saved.",
			Timeout:     searchToolTimeout,
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"pattern": map[string]any{"type": "string", "description": "Glob pattern to match file paths against (e.g. \"**/*.ts\", \"src/**/*.test.js\"). A pattern with no \"/\" matches the basename at any depth, so \"*\" and \"*.ts\" both search the whole tree; include a separator to anchor the depth."},
					"path":    map[string]any{"type": "string", "description": "Directory to search in. Defaults to the session workspace; a relative path resolves against it."},
				},
				"required": []string{"pattern"},
			},
		},
		llm.ToolDef{
			Name:        "todo_write",
			Description: "Record and update a task list to plan multi-step work and show progress; skip it for trivial single-step tasks. Add one todo per concrete step before you start. While work remains, keep the todos being worked on `in_progress`, several only when work runs in parallel. Mark each todo `completed` as soon as it is done.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"todos": map[string]any{
						"type":        "array",
						"description": "The COMPLETE task list, replacing any previous list.",
						"items": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"content": map[string]any{"type": "string", "description": "What the task is — a short imperative line."},
								"status":  map[string]any{"type": "string", "enum": []string{"pending", "in_progress", "completed"}, "description": "pending (not started) | in_progress (now) | completed (done)."},
							},
							"required":             []string{"content", "status"},
							"additionalProperties": false,
						},
					},
				},
				"required": []string{"todos"},
			},
		},
		llm.ToolDef{
			Name:        "job_output",
			Description: "Read a background job: output since the previous read for stream jobs, or the result of a finished final-output job.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"job_id":     map[string]any{"type": "string", "description": "Job id returned by the tool that started the background work."},
					"wait":       map[string]any{"type": "boolean", "description": "Block until the job finishes or the timeout expires; a timed-out wait leaves the job running. Defaults to false."},
					"timeout_ms": map[string]any{"type": "number", "description": "Max wait in milliseconds with wait: true. Defaults to and is capped by configuration."},
				},
				"required": []string{"job_id"},
			},
		},
		llm.ToolDef{
			Name:        "job_list",
			Description: "List your background jobs (running and finished) with their ids, kinds, and statuses.",
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			},
		},
		llm.ToolDef{
			Name:        "job_kill",
			Description: "Request cancellation of a running background job.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"job_id": map[string]any{"type": "string", "description": "Job id returned by the tool that started the background work."},
					"reason": map[string]any{"type": "string", "description": "Optional short reason, recorded in the log and forwarded to the job."},
				},
				"required": []string{"job_id"},
			},
		},
		llm.ToolDef{
			Name:        "read_image",
			Description: "Read a PNG/JPEG/WebP/GIF file and return the image itself. Large images are downscaled automatically; do not install image libraries or create thumbnails to inspect an image.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"file_path": map[string]any{"type": "string", "description": "Path to the image file, resolved by the filesystem backend."},
				},
				"required": []string{"file_path"},
			},
		},
		llm.ToolDef{
			Name:        "web_search",
			Description: "Search the web for current information. Returns an optional summary answer and a list of source URLs.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"queries": map[string]any{
						"type":        "array",
						"description": "1–10 search queries; their results are merged.",
						"items":       map[string]any{"type": "string"},
					},
				},
				"required": []string{"queries"},
			},
		},
		llm.ToolDef{
			Name:        "web_fetch",
			Description: "Fetch the content of a specific HTTP(S) URL and return it decoded to text.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"url": map[string]any{"type": "string", "description": "The HTTP(S) URL to fetch."},
				},
				"required": []string{"url"},
			},
		},
		llm.ToolDef{
			Name:        "grep",
			Description: "Search file contents with a ripgrep regular expression. Returns matching lines with line numbers, grouped by file. Returns up to 250 matches; a larger result reports where the complete match list was saved.",
			Timeout:     searchToolTimeout,
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"pattern": map[string]any{"type": "string", "description": "Regular expression to search for (ripgrep syntax)."},
					"path":    map[string]any{"type": "string", "description": "File or directory to search. Defaults to the session workspace; a relative path resolves against it."},
					"include": map[string]any{"type": "string", "description": "One glob filter for which files to search (e.g. \"*.ts\", \"*.{js,jsx}\"). Not a list; negation is not supported."},
				},
				"required": []string{"pattern"},
			},
		},
	)
	// The shell tool is either this build's or absent, decided above: a platform
	// without one must not advertise it, because the model would only learn to call
	// something this build refuses. A caller that names it anyway (a stale
	// definition, a resumed transcript) still gets the reason from the executor.
	return append(definitions, e.scheduleTools()...)
}

// dropToolDefinition removes one tool from a definition list, keeping the order of
// the rest. The slice is reused, so a call allocates nothing when nothing is
// dropped.
func dropToolDefinition(definitions []llm.ToolDef, name string) []llm.ToolDef {
	out := definitions[:0]
	for _, def := range definitions {
		if def.Name == name {
			continue
		}
		out = append(out, def)
	}
	return out
}

// scheduleDefinitions are appended only when the host installed a schedule
// service, the way DSH mounts the four tools with the composition that enables
// them.
func (e *ToolExecutor) scheduleTools() []llm.ToolDef {
	if e == nil || e.schedule == nil {
		return nil
	}
	return scheduleDefinitions()
}

// Execute runs one tool call and returns model-facing text plus whether the
// invocation failed.
func (e *ToolExecutor) Execute(ctx context.Context, inv ToolInvocation) (string, bool) {
	outcome := e.ExecuteOutcome(ctx, inv)
	return outcome.Text, outcome.IsError
}

// ExecuteOutcome runs one tool call and returns its structured result.
//
// A tool that declares a budget gets a deadline around its dispatch, the way DSH
// wraps `tools/execute` with its timeout policy: the derived context travels to
// the tool's children (ripgrep, bash), so the process dies at the deadline and the
// caller is told why instead of waiting forever. Tools that declare no budget --
// everything except the two searches today -- dispatch untouched.
func (e *ToolExecutor) ExecuteOutcome(ctx context.Context, inv ToolInvocation) ToolOutcome {
	if !e.Enabled() {
		return ToolOutcome{Text: "tools are not enabled", IsError: true}
	}
	budget := e.toolTimeout(inv.Name)
	if budget <= 0 {
		return e.dispatch(ctx, inv)
	}
	deadlineCtx, cancel := context.WithTimeout(ctx, budget)
	defer cancel()
	outcome := e.dispatch(deadlineCtx, inv)
	if outcome.Handoff {
		// A handoff outranks the timeout rewrite below: the call did not time out,
		// the process is passing it on, and an error result would end it on disk.
		return outcome
	}
	if errors.Is(deadlineCtx.Err(), context.DeadlineExceeded) {
		// The replacement is the result, whatever the tool managed to return: a
		// partial listing reported as a success would read as a complete one.
		return ToolOutcome{
			Text:    fmt.Sprintf("Error: tool call timed out after %dms", budget.Milliseconds()),
			IsError: true,
			Meta:    map[string]any{"code": "TOOL_TIMEOUT", "timeoutMs": budget.Milliseconds()},
		}
	}
	return outcome
}

// toolParallelLimit is DSH's DEFAULT_MAX_PARALLEL_TOOL_CALLS: how many
// concurrency-safe calls of one step may overlap.
const toolParallelLimit = 10

// toolRunsConcurrently reports whether a call may overlap its neighbours.
//
// DSH declares exactly four tools concurrency-safe -- read, read-image, glob and
// grep -- because each only reads. Everything else, every writer and bash
// included, is a barrier: two overlapping writers would make the log's order a
// lie about what happened.
func toolRunsConcurrently(name string) bool {
	switch name {
	case "read", "read_image", "glob", "grep":
		return true
	}
	return false
}

// toolTimeout reads one tool's declared budget, from the definitions once, so a
// dispatch does not rebuild every schema to find one number.
func (e *ToolExecutor) toolTimeout(name string) time.Duration {
	e.timeoutsOnce.Do(func() {
		e.timeouts = map[string]time.Duration{}
		for _, definition := range e.Definitions() {
			if definition.Timeout > 0 {
				e.timeouts[definition.Name] = definition.Timeout
			}
		}
	})
	return e.timeouts[name]
}

// setToolTimeout overrides one budget. A test shortens the wait rather than
// sleeping through the real one.
func (e *ToolExecutor) setToolTimeout(name string, budget time.Duration) {
	e.timeoutsOnce.Do(func() {
		if e.timeouts == nil {
			e.timeouts = map[string]time.Duration{}
		}
	})
	e.timeouts[name] = budget
}

// dispatch routes one call to its implementation.
func (e *ToolExecutor) dispatch(ctx context.Context, inv ToolInvocation) ToolOutcome {
	var args map[string]any
	if strings.TrimSpace(inv.Arguments) != "" {
		if err := json.Unmarshal([]byte(inv.Arguments), &args); err != nil {
			return ToolOutcome{Text: "invalid tool arguments: " + err.Error(), IsError: true}
		}
	}
	if args == nil {
		args = map[string]any{}
	}
	// A steer reaches the calls that can lose their foreground without losing their
	// work. bash and pwsh are intercepted inside their own wait because they will
	// promote a running process; the rest are wrapped here, where the shape is the
	// same for all of them: the computation keeps running and a job takes its result.
	if yieldPolicyFor(inv.Name) == yieldToBackground && inv.Name != "bash" && inv.Name != "pwsh" {
		if outcome, yielded := e.yieldToJob(ctx, inv, args); yielded {
			return outcome
		}
	}
	return e.runTool(ctx, inv, args)
}

// runTool runs one decoded call. The steer wrapper and the background job both come
// here, so a tool body exists once.
func (e *ToolExecutor) runTool(ctx context.Context, inv ToolInvocation, args map[string]any) ToolOutcome {
	switch inv.Name {
	case "bash":
		text, failed := e.bash(ctx, inv, args)
		return ToolOutcome{Text: text, IsError: failed}
	case "pwsh":
		return e.pwsh(ctx, inv, args)
	case "read":
		text, failed := e.read(ctx, inv, args)
		return ToolOutcome{Text: text, IsError: failed}
	case "write":
		text, failed := e.write(ctx, inv, args)
		return ToolOutcome{Text: text, IsError: failed}
	case "edit":
		return e.edit(ctx, inv, args)
	case applyPatchToolName:
		text, outcome := e.applyPatch(ctx, inv, args)
		outcome.Text = text
		return outcome
	case "glob":
		text, failed := e.glob(ctx, inv, args)
		return ToolOutcome{Text: text, IsError: failed}
	case scheduleCreateToolName:
		text, outcome := e.scheduleCreate(ctx, inv, args)
		outcome.Text = text
		return outcome
	case scheduleListToolName:
		text, outcome := e.scheduleList(args)
		outcome.Text = text
		return outcome
	case scheduleViewToolName:
		text, outcome := e.scheduleView(args)
		outcome.Text = text
		return outcome
	case scheduleEditToolName:
		text, outcome := e.scheduleEdit(args)
		outcome.Text = text
		return outcome
	case "grep":
		text, failed := e.grep(ctx, inv, args)
		return ToolOutcome{Text: text, IsError: failed}
	case askUserQuestionToolName:
		return e.askUserQuestion(ctx, inv, args)
	case workingDirectoryToolName:
		return e.workingDirectory(ctx, inv, args)
	case presentToolName:
		return e.present(ctx, inv, args)
	case skillToolName:
		return e.skill(ctx, inv, args)
	case getGoalToolName:
		return e.getGoal(ctx, inv)
	case createGoalToolName:
		return e.createGoal(ctx, inv, args)
	case updateGoalToolName:
		return e.updateGoal(ctx, inv, args)
	case "todo_write":
		return e.todoWrite(inv, args)
	case "job_output":
		return e.jobOutput(ctx, inv, args)
	case "job_list":
		return e.jobList(inv)
	case "job_kill":
		return e.jobKill(inv, args)
	case "read_image":
		return e.readImage(ctx, inv, args)
	case "web_search":
		return e.webSearch(ctx, args)
	case "web_fetch":
		return e.webFetch(ctx, args)
	default:
		return ToolOutcome{Text: "unknown tool: " + inv.Name, IsError: true}
	}
}

// baseDir resolves the workspace all relative paths in this call use.
func (e *ToolExecutor) baseDir(inv ToolInvocation) (string, error) {
	raw := strings.TrimSpace(inv.Cwd)
	if raw == "" {
		raw = e.root
	}
	if raw == "" {
		return "", fmt.Errorf("session workspace is not available")
	}
	resolved, err := canonicalDir(raw)
	if err != nil {
		return "", fmt.Errorf("session workspace is not available: %v", err)
	}
	return resolved, nil
}

func canonicalDir(raw string) (string, error) {
	absolute, err := filepath.Abs(raw)
	if err != nil {
		return "", err
	}
	resolved, err := filepath.EvalSymlinks(absolute)
	if err != nil {
		return "", err
	}
	info, err := os.Stat(resolved)
	if err != nil {
		return "", err
	}
	if !info.IsDir() {
		return "", fmt.Errorf("%s is not a directory", resolved)
	}
	return resolved, nil
}

// resolvePath turns a model-supplied path into a canonical absolute path and
// the lexical display path used in model-facing error messages. DSH reports
// the path as the caller spelled it (made absolute), not as the symlink target.
func (e *ToolExecutor) resolvePath(inv ToolInvocation, raw string, allowMissing bool) (string, string, error) {
	if _, err := e.baseDir(inv); err != nil {
		return "", filepath.ToSlash(raw), err
	}
	// A home-prefixed spelling names the person's own directory, which no
	// workspace contains. The target expands the `~`; the display keeps it as
	// written, so a miss reads `~/missing` rather than the absolute directory
	// HOME happens to resolve to today -- the spelling the caller must fix.
	display, candidate := filepath.ToSlash(raw), raw
	if homePrefixed(raw) {
		candidate = pathfmt.Expand(raw)
	} else {
		// Otherwise the display path is the caller's spelling rooted at the
		// workspace, never a realpath: DSH's localDisplayPath keeps symlinked
		// ancestors as written, so a workspace under /tmp stays /tmp rather than
		// /private/tmp.
		display = lexicalDisplayPath(e.displayBase(inv), raw)
		candidate = display
	}
	resolved, err := filepath.EvalSymlinks(candidate)
	if err != nil {
		if !allowMissing || !os.IsNotExist(err) {
			return "", display, err
		}
		resolved, err = resolveMissingPath(candidate)
		if err != nil {
			return "", display, err
		}
	}
	return resolved, display, nil
}

// homePrefixed reports the spellings pathfmt.Expand rewrites: `~` alone and a
// `~/` prefix. `~user` stays literal, which is why it is not treated as home.
func homePrefixed(raw string) bool {
	return raw == "~" || strings.HasPrefix(raw, "~"+string(filepath.Separator))
}

// lexicalDisplayPath anchors a caller path without resolving symlinks, matching
// DSH's target.displayPath spelling.
func lexicalDisplayPath(base, raw string) string {
	candidate := raw
	if !filepath.IsAbs(candidate) {
		candidate = base + string(filepath.Separator) + raw
	}
	if strings.Contains(candidate, "..") {
		candidate = filepath.Clean(candidate)
	}
	return filepath.ToSlash(candidate)
}

// displayBase is the workspace spelling a caller sees: the configured cwd as
// written, not its realpath.
func (e *ToolExecutor) displayBase(inv ToolInvocation) string {
	raw := strings.TrimSpace(inv.Cwd)
	if raw == "" {
		raw = e.root
	}
	if absolute, err := filepath.Abs(raw); err == nil {
		return absolute
	}
	return raw
}

// pathErrorText reduces an OS path error to the stable wording DSH exposes.
func pathErrorText(err error) string {
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return "not found"
	case errors.Is(err, fs.ErrPermission):
		return "permission denied"
	default:
		return err.Error()
	}
}

// resolveMissingPath canonicalizes the existing ancestor of a path whose tail
// may not exist yet, so write can create missing parent directories without
// resolving symlinks in reverse.
func resolveMissingPath(candidate string) (string, error) {
	var tail []string
	current := candidate
	for {
		parent := filepath.Dir(current)
		if parent == current {
			return "", fmt.Errorf("cannot resolve parent of %s", candidate)
		}
		tail = append(tail, filepath.Base(current))
		resolved, err := filepath.EvalSymlinks(parent)
		if err == nil {
			for index := len(tail) - 1; index >= 0; index-- {
				resolved = filepath.Join(resolved, tail[index])
			}
			return resolved, nil
		}
		if !os.IsNotExist(err) {
			return "", err
		}
		current = parent
	}
}

func displayPath(absolute, base string) string {
	rel, err := filepath.Rel(base, absolute)
	if err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return filepath.ToSlash(rel)
	}
	return filepath.ToSlash(absolute)
}

func withinBase(base, candidate string) bool {
	rel, err := filepath.Rel(base, candidate)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)))
}

// allowMutation applies the session's sandbox mode to one filesystem mutation.
//
// A refusal is reported in DSH's vocabulary rather than as a generic error: the
// model has been taught to recognize `[sandbox: file access denied under <mode>
// mode]`, and a different phrasing reads as a bug to retry rather than a policy
// to respect.
func (e *ToolExecutor) allowMutation(inv ToolInvocation, target, display string) error {
	base, err := e.baseDir(inv)
	if err != nil {
		return err
	}
	if denial := writeDenial(e.policyFor(inv), base, target, display); denial != "" {
		return fmt.Errorf("%s", strings.TrimPrefix(denial, "\n"))
	}
	return nil
}

// policy reads the executor's effective permission state for one call.
func (e *ToolExecutor) policy() sandboxPolicy {
	return sandboxPolicy{Mode: e.sandbox, Approval: e.approval}
}

// policyFor reads the permission state that applies to one invocation.
//
// The executor is shared by every session, so the boot configuration is only a
// fallback: a session that switched presets must be checked against its own log,
// or the switch would appear to work while the gate kept using the old mode.
func (e *ToolExecutor) policyFor(inv ToolInvocation) sandboxPolicy {
	if inv.Session != nil {
		if state := session.FoldPermission(inv.Session.Events(session.EventPermissionPreset, session.EventSandboxMode, session.EventApprovalPolicy)); state.Recorded {
			return sandboxPolicy{Mode: state.Sandbox, Approval: state.Approval}
		}
	}
	return e.policy()
}

// SetApproval records the session's approval policy.
func (e *ToolExecutor) SetApproval(policy string) {
	if e == nil || policy == "" {
		return
	}
	e.approval = policy
}

func (e *ToolExecutor) spill(inv ToolInvocation, name, content string) (string, bool) {
	dir := strings.TrimSpace(inv.SessionDir)
	if dir == "" {
		return "", false
	}
	spillDir := filepath.Join(dir, "spill")
	if err := os.MkdirAll(spillDir, 0o755); err != nil {
		return "", false
	}
	target := filepath.Join(spillDir, fmt.Sprintf("%d-%s", time.Now().UnixNano(), name))
	if err := os.WriteFile(target, []byte(content), 0o644); err != nil {
		return "", false
	}
	return target, true
}

func stringArg(args map[string]any, name string) (string, bool) {
	value, ok := args[name]
	if !ok {
		return "", false
	}
	text, ok := value.(string)
	return text, ok
}

func boolArg(args map[string]any, name string) bool {
	value, ok := args[name]
	if !ok {
		return false
	}
	flag, _ := value.(bool)
	return flag
}

func numberArg(args map[string]any, name string) (float64, bool) {
	value, ok := args[name]
	if !ok {
		return 0, false
	}
	switch typed := value.(type) {
	case float64:
		return typed, true
	case json.Number:
		parsed, err := typed.Float64()
		return parsed, err == nil
	default:
		return 0, false
	}
}

func positiveIntArg(args map[string]any, name string, fallback int) (int, error) {
	value, ok := numberArg(args, name)
	if !ok {
		if _, present := args[name]; present {
			return 0, fmt.Errorf("%s must be a positive integer", name)
		}
		return fallback, nil
	}
	if value < 1 || value != float64(int(value)) {
		return 0, fmt.Errorf("%s must be a positive integer", name)
	}
	return int(value), nil
}

func truncateUTF8(text string, limit int) string {
	if len(text) <= limit {
		return text
	}
	cut := limit
	for cut > 0 && !utf8.RuneStart(text[cut]) {
		cut--
	}
	return text[:cut]
}
