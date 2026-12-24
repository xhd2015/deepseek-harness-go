# macOS TCC permission prompts block directory reads

**Known macOS behaviour. dsh-go keeps its current behaviour on purpose (2026-12-24):
no timeout, no abort wrapper and no prompt-free preflight is installed for it.**
This note records what happens so an incident is recognised as this, not as an
approval wait, a sandbox denial or a hung event loop.

## What happens

macOS TCC (Transparency, Consent, Control) protects a few folders by default —
Downloads, Desktop and Documents — as well as removable volumes, network
volumes, and privacy services. A process whose responsible app has not been
granted the permission triggers a system consent dialog; `tccd` shows it on the
**host's GUI** attributed to the **responsible process** (the application that
launched the process — for `dsh-go serve` started by the desktop app, that is
`ai-critic-macos`, not `dsh-go`'s own binary). The requesting system call waits
for the decision.

On a headless or remote machine nobody can click that dialog (the eluc page on a
phone cannot answer a macOS consent prompt). The call then blocks in the kernel
indefinitely, until the prompt is answered or the process exits.

Which calls block, and which do not:

| call | TCC-protected folder | behaviour |
|---|---|---|
| directory enumeration — `readdir`/`getdirentries` (`ls`, `du`, Python `os.listdir`, Go `os.ReadDir`) | blocked | waits for the consent dialog |
| opening/reading a file (`open`, `read`) | blocked | waits for the consent dialog |
| `stat(2)` / `lstat`, `access(2)` | not gated | returns immediately with success |

A signal can interrupt a blocked syscall (it then fails with `EINTR`), which is
why killing a hanging `ls`/`python` ends it. Go's context cancellation does
**not** do this: a goroutine blocked in the syscall ignores `ctx.Done()` until
the kernel returns, so the tool call keeps waiting. Restarting dsh-go ends it by
ending the process.

## Evidence: the 2026-12-24 incident

- `~/.dsh-go/sessions/…/session-bc0bbc38….v4.jsonl.zstd` (the "2.5D map mode"
  session): `tool/call` at **05:59:33** was
  `read {"file_path":"/Users/xhd2015/Downloads","limit":10}`; no `tool/result`
  followed until **08:38:54**, when the user resumed the session on a new
  `dsh-go` process. No events in between besides two `job/settled` rows from
  earlier background listings. That is 2 h 39 m for one `read`.
- `log show --style compact --predicate 'subsystem == "com.apple.TCC"'` at
  **05:57:45** (raised by an earlier `ls ~/Downloads`) and on several later
  attempts: `AUTHREQ_PROMPTING service=kTCCServiceSystemPolicyDownloadsFolder
  … identifier=com.xhd2015.ai-critic-macos, pid=18834`, with no allow/deny
  answer recorded.
- After the restart, `session/repair.go` closed the recorded call with no
  result as `TOOL_OUTCOME_UNKNOWN` ("The tool call was interrupted after it was
  recorded, but no result was durably recorded…"). That synthetic result is
  what the page shows with "took 2.7h"; it is not the `read`'s answer.
- Reproduced on the machine: `stat ~/Downloads` and `os.access(…, R_OK)` succeed
  immediately, while `os.listdir(~/Downloads)` hangs (and reports `Errno 4
  Interrupted system call` when a signal arrives). The other `ls ~/Downloads`
  commands in the same session hung the same way; being `bash` calls with a
  timeout they were promoted to background jobs, so the turn was not blocked,
  but the jobs stayed pending.

## What dsh-go does, and why the wait does not end

- **`read` lists directories.** `agent/tool_read.go:119-120` (`os.ReadDir`),
  reached from `read` when the target is a directory. This listing is a fork
  addition; DSH's read rejects a non-regular target after a `stat` (returning
  `not a regular file`) and never enumerates, so the same call fails fast there.
- **No `Timeout` on `read`.** Its tool definition (`agent/tools.go:320`) declares
  none, unlike `glob` and `grep`, which carry `searchToolTimeout = 30s`
  (`agent/tools.go:31-35,382,488`). `agent/tools.go:545 ExecuteOutcome` wraps a
  call in a deadline only when `Timeout > 0`, and otherwise dispatches with the
  turn's context. A blocked kernel syscall does not observe context cancellation,
  so nothing ends the wait: the tool call can wait for as long as the dialog is
  unanswered.
- **`bash` / `pwsh` behave differently** because they carry `timeoutMs` and long
  foreground commands are promoted to background jobs. That is why `ls
  ~/Downloads` did not block the turn in the incident, only stayed pending.
- **This is not an approval wait.** `read` never enters the approval gate — only
  `bash`/`pwsh` escalation and file-write widening do. There is no
  `approval/asked` event for such a read, and the approval window does not apply.
  (An approval that nobody answers has no window by default either, but that is a
  separate mechanism.)
- **This is not the workspace sandbox.** dsh-go does not use an OS sandbox; the
  workspace boundary is enforced in its own tool code. TCC is a separate macOS
  privacy layer and can block any path, including inside the workspace.
- The dialog is **per responsible app**, not per dsh-go process or session: once
  the app has the permission (or the user clicks Allow), every dsh-go child
  succeeds; until then, every such access blocks.

## Current status: keep as is

We know this can happen. Nothing in the code changes for it now:

- no `Timeout` on `read`, no goroutine/timeout wrapper around the blocking
  filesystem calls, no caching of permission state;
- behaviour stays as documented above: such a call waits until the dialog is
  answered or the process restarts, and the restart's history repair records
  `TOOL_OUTCOME_UNKNOWN`.

Candidate directions, recorded for when this is revisited (not implemented):

1. **Timeout + cancellation wrapper.** Run blocking FS syscalls
   (`os.ReadDir`, `os.Open`, `os.Stat`-free streaming reads, …) in a goroutine
   and let `select` race the result against the context and a deadline; return
   `TOOL_TIMEOUT` with a hint that the OS may be waiting for a privacy prompt.
   The stuck goroutine is abandoned and exits when the kernel returns.
2. **Prompt-free preflight.** `TCCAccessPreflight` in
   `/System/Library/PrivateFrameworks/TCC.framework` (private API, `dlopen` +
   `dlsym`; `dlopen`/`dlsym` failures are ordinary errors). Probe on
   2026-12-24: `kTCCServiceSystemPolicyDownloadsFolder` returned `2` while the
   prompt was pending, ungranted services returned `1`, and the call did not
   create a TCC prompt or log entry; `kTCCServiceSystemPolicyAllFiles` covers
   Full Disk Access. It should run in a short-lived helper child (so a private
   ABI change cannot crash the daemon), treat only a verified "allowed" result
   as allowed, and degrade to no-preflight on any failure or unknown value.
   Note the same preflight cannot be replaced by `TCC.db` reads (that file is
   itself TCC-protected) or by `stat`/`access` (both succeed while blocked).
3. **Operator workaround.** Answer the Allow dialog on the Mac, or grant the
   responsible application access (System Settings → Privacy & Security →
   Files & Folders → Downloads, or Full Disk Access). A remote eluc page cannot
   answer the macOS dialog.

## Quick checks

```sh
# Is tccd prompting for a client (e.g. the ai-critic macOS app)?
log show --last 10m --style compact \
  --predicate 'subsystem == "com.apple.TCC"' | grep -i DownloadsFolder

# Does stat succeed while enumeration blocks? (Ctrl-C ends the listdir)
stat -f '%N' ~/Downloads
python3 -c "import os; print(os.listdir('/Users/xhd2015/Downloads'))"
```

`agent/tool_read.go`, `agent/tools.go` and `session/repair.go` are the code
sites involved.
