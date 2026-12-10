# Windows shell parity: status and evidence

Oracle: `deepseek-harness` at `08ba4181da9f44ad40a9778ca3f9ebb7dbc0b1cd` (read-only).
Go start: `f445a6c1be3dbca3f31e30304f6d60704f3c168e`.
Nothing here is published, pushed or dispatched. **x64 and arm64 are both unverified
natively.**

## The lifecycle rules, and where they are tested

The confined run's state machine is `agent/pwsh_controller.go`, which is **portable**:
the rules are Go logic, not Win32 logic, so they run in `go test ./agent/` on any host
through an injected process layer.

| State | A deadline means | A caller abort means |
|---|---|---|
| `preparing` | no process is created | no process is created |
| `started` (suspended, nothing executed) | kill and wait | kill and wait |
| `published` (resumed) | **promote** if a job was registered, else kill and wait | kill and wait |

The `BeforeResume` gate on `winsandbox.SpawnOptions` is where a cancellation that arrives
during preparation is honoured: it runs after the process exists and is assigned but before a
single instruction executes, which is the only point where abandoning costs nothing.

`TestLifecycle*` in `agent/pwsh_controller_test.go` drives `runForeground`/`runBackground`
— the functions the tool calls — and asserts on what the controller DID. Three mutations
were used to prove each test can fail: removing the job requirement from promotion, removing
the pre-spawn context gate, and making the gate unconditional.

## Run it

```sh
# Everything provable without Windows.
go test ./agent/ ./agent/winsandbox/ ./parity/

# The shared escalation corpus against the pinned reference's recorded answers.
go run ./parity/cmd/corpus -ref 08ba4181da9f44ad40a9778ca3f9ebb7dbc0b1cd

# The Windows compile gate, both arches.
GOOS=windows GOARCH=amd64 go vet ./agent/ ./agent/winsandbox/ ./parity/
GOOS=windows GOARCH=amd64 go build ./cmd/dsh-go
GOOS=windows GOARCH=arm64 go build ./cmd/dsh-go

# The Windows test binaries. Compiling them is not evidence; run them ON Windows.
GOOS=windows GOARCH=amd64 go test -c -o agent.test.exe ./agent/
GOOS=windows GOARCH=amd64 go test -c -o winsandbox.test.exe ./agent/winsandbox/
```

The parity stage (separate, opt-in, needs an identified candidate):

```powershell
pwsh -File tests/windows/run-parity-decision.ps1 -GoRoot <tree> -DshRoot <pinned checkout> -Stage all -PackedSmoke -RenderedCard
```

## Mock vs native

| File | Kind | May claim |
|---|---|---|
| `agent/{pwsh,shell}_*_test.go` | pure decisions | wording, ordering rules, tables |
| `agent/winsandbox/{sid,launch,classify}_test.go` | pure decisions | SID derivation, cleanup plan, dialect |
| `agent/winsandbox/spawn_orchestration_windows_test.go` | **mock** Win32 | production `spawn` call order and per-step cleanup |
| `agent/winsandbox/acl_native_windows_test.go` | **native** | real ACE preservation, idempotency, concurrency, revoke |
| `agent/winsandbox/spawn_native_windows_test.go` | **native** | real suspended process, job, tree kill, ACL boundary |
| `agent/pwsh_e2e_windows_test.go` | **native** | the model-facing `pwsh` call end to end |
| `agent/pwsh_lifecycle_e2e_windows_test.go` | **mock spawn** | background/timeout/promotion wiring through `ExecuteOutcome` |

A native file that cannot confine **skips**; it never fakes. A green mock run is not a
Win32 claim.

## The five defects this round fixed

### 1. The DACL was never read, so "merge" was still a replace

`readCurrentSecurity` assigned only the descriptor; `getNamedSecurityInfo` passed `0`
for the DACL and label output pointers. `GetNamedSecurityInfoW`'s outputs are, in
order: owner, group, **DACL**, **label**, descriptor. Reading only the last one left the
merge base nil, the exact-ACE idempotency check unreachable, and the apply a
two-ACE replacement of whatever the directory had.

Now `readSecurityState` extracts both pointers and keeps three states distinct —
**present** (a DACL to merge into), **NULL** (a DACL pointer that is nil, which grants
everyone), and **absent** (no DACL at all, so the object inherits). The skip needs a
present DACL and label; otherwise the merge is applied.

Native tests: `TestNativeGrantPreservesAnExistingAce` (an unrelated ACE survives),
`TestNativeGrantIsIdempotent` (the second call skips), `TestNativeRevokeRemovesOnlyOurAce`,
`TestNativeConcurrentGrantsConverge`, `TestNativeTempGrantRevokesItsLabel`.

### 2. The label ACL was freed with `LocalFree`

`labelAcl` builds into a Go buffer; `grantWrite` passed it to `LocalFree`, which is heap
corruption. Ownership is now carried in the type: `winAllocated` (Windows memory,
released with `LocalFree`) and `goAllocated` (a Go slice, never freed). `SetEntriesInAclW`
returns the former, `InitializeAcl` the latter, and the two cannot be confused at a call
site.

### 3. `revokeWrite` ignored `keepLabel` and had no production caller

It now merges a `REVOKE_ACCESS` entry, and clears the label only when no capability ACE
remains — a survivor needs the label to keep writing. It is reached from the private-temp
lifecycle, and the workspace grant stays standing by design.

### 4. Every non-read-only mode was pinned to workspace-write

`runConfinedPwsh` collapsed any mode but read-only. It now takes the **effective** mode,
which the tool resolves once — including an approval granted for this call only — and
threads into `spawn`. `danger-full-access` is a real third path: no token, no job, no
ACL. The earlier code computed `confine` and never used it, so a granted full-access
retry silently ran confined.

`childEnvironment` also does what the reference does: for workspace-write it **rewrites**
`TMP`/`TEMP` to the private temp directory, because granting a directory without pointing
the child at it makes every temp write fail. `read-only` leaves them alone. Pinned by
`TestNativeChildEnvironmentPointsTempAtTheGrantedDirectory`.

### 5. Background, timeout and cancellation were not wired

`pwshRun` dropped its context and `timeoutMs`, ignored `run_in_background`, and blocked in
`Wait`. A bare `child.Wait()` cannot observe a deadline at all. The wait is now
cancellable, and the two timeout outcomes are distinct: deadline with a published process
**promotes** (the command keeps running, the model reads it with `job_output`); deadline
without one **cancels** and reports an empty timed-out result. Promotion is decided by
what the wait observed, not by the context's state afterwards, so a command that finishes
just inside its budget settles.

Output is bounded while it is produced: each stream is a pipe drained into a sink that
keeps a tail and spills the whole text, so a chatty command costs a tail and a path
instead of its entire output. A suffix of the stream survives, which is what "truncated to
its tail" promises.

`agent/pwsh_lifecycle_e2e_windows_test.go` drives all of this through `ExecuteOutcome` —
the same entry the model reaches — because a test of the helper alone passed while the
wiring was missing.

### 6. The prompt promised bash on Windows

`prompt_sections.go` hardcoded the bash tool list and "not confined by the filesystem
policy". It now derives both from `shellAvailabilityFor()`, and the Creator persona builds
its exit-marker sentence from the same answer instead of hardcoding "every bash result".

The POSIX bash **description** change from the previous round was withdrawn: it is outside
the approved scope and is a separate, separately-accepted change. The reverted text is
back, and the test now asserts that the bash description carries no pwsh-only contract.

## The escalation corpus, and a divergence it caught

`tests/windows/parity-corpus.json` holds 10 cases with the answers the **pinned reference
computed**. Each records `oracleRef`, and `LoadCorpus` refuses a corpus with no ref or a
different one — a corpus recording its own guesses would prove nothing.

Building it exposed a real ordering bug: the reference returns early when the ask names
the call's own mode (`tool-pwsh/src/index.ts:150-155`) and only then runs the shared
validator, which checks "cannot widen → ignored" **before** the pairing
(`sandbox/src/escalation.ts:136-163`). This build had the ignored check after the pairing,
so a narrower ask was reported as a malformed pairing. Fixed; all 10 cases now match.

Two vocabularies are reconciled in one place: the reference says `"ok"` where Go returns
no verdict.

## Status: per item

### Complete, proven on this host

- Source identity without a version string: content-hashed snapshot, `sourceId`,
  tamper detection, module-cache fallback rejected, `-modfile` isolation leaving the
  source untouched (12 tests).
- pwsh resolution order, argv, UTF-8 preamble, environment scrubbing.
- Result rendering: marker order, timeout-before-exit, denial+hint, runner-failure
  precedence, ignored escalation, promotion.
- Lifecycle decisions: preparation-timeout cancels, promotion needs a published process,
  abort before registration, refused registration falls back, four promotion
  combinations, same-mode ask, closed wider-mode table.
- Sandbox decisions: workspace SID determinism, temp/workspace domain separation,
  subauthority range, temp-inside-workspace refusal, denial dialect.
- Tool registration and the enable gate: roster follows availability; escalation
  advertised only when the build confines; description and schema agree; dialects share
  one parameter surface.
- Prompt/roster agreement for both the tool section and the Creator persona.
- Shared corpus, 10/10 against the pinned reference, with negative provenance cases.
- Launch orchestration: create→assign→resume order and per-step cleanup.
- ACL ownership split (`winAllocated`/`goAllocated`), DACL extraction with present/NULL/
  absent, three-mode token preparation, `TMP`/`TEMP` rewrite.
- Both arches build; every package except the pre-broken external `air` package passes
  Windows `go build`; both test binaries compile.

### Implemented, NOT verified (no Win32 call has executed)

Restricted token construction, the ACL merge/revoke/native tests, the suspended launch
and job lifecycle, tree kill, and the model-facing `pwsh` call against a real ACL.

### Not done

- PTY / persistent pwsh: out of scope. `sdk-minimal` and the Web `minimal` preset stay
  uncovered.
- **The native both-sides driver: both entries exist, neither has produced a native case yet.**
  `tests/windows/native-cases.yaml` is one case list; `tests/windows/nativeparity` is one command
  with a real argv (`-ts-launcher`/`-ts-entry`/`-ts-root`/`-go-packed`/`-go-args`) that drives both
  products and compares per-case facts: ACL allowed/denied, the outside file's unchanged bytes,
  the approval response and the NEXT call's mode, and the job cursor/promotion/kill.

  The driver, its 22 self-tests (1 positive, 10 comparison negatives, 5 identity, 6 parser) run
  here. `native-ts-entry.mjs` builds the reference's own composition
  (`LocalSandboxProvider` + `SandboxPolicyService` + `LocalSubprocessRuntime` +
  `SandboxPwshExecutor`, resolved from that tree's sources so a clean checkout works) and exits 3 on
  this host because `process.platform` is not `win32`.

  Both entries now ANSWER, and both refuse to invent facts:

  - The Go side is the packed binary's `parity-side` subcommand (`run/parity_side.go` +
    `agent/native_parity_side.go`). On a host where the `pwsh` tool is not registered it reports an
    ERROR per case, not `toolCalled: true` with empty output.
  - The TypeScript entry builds the reference's own composition from that tree's sources and exits 3
    off Windows.

  **Not delivered:** no native case has produced a fact on both sides. The five ACL/approval cases
  and the two job cases still report errors on this host, and the job cases declare an error in both
  entries because neither composition mounts a jobs registry. The driver turns every one of those
  into a failure, which is the correct outcome — but it is not a passing comparison.
- **The native TypeScript suite has an entry point but has not run here.**
  `tests/windows/acl-e2e.config.ts` can target the reference's own `acl.e2e.ts`, which the
  pinned `vitest.config.ts` never collects (`include` matches only `*.spec.ts`). On this macOS
  host both of its cases report `skipped`, so the native Go-vs-TS comparison has NOT happened.
  It requires a Windows host.
- **Eluc decision-parity stage: written but never run.** `run-parity-decision.ps1` is unverified on Windows:
  this host has no `pwsh`. Its RPC shapes were read from the implementation
  (`/api/dsh/<method>`, `client-request` envelope, `args.request.{sessionId,content,mode}`)
  and its PowerShell is 5.1-compatible, but reading is not running. The parity claim it
  prints is therefore **not** an acceptance result.

What IS verified here, on this host: both corpus sides run and are compared case by case
(`corpus compare`), the TS side executes the pinned oracle's own exported functions from a
clean checkout with no build artifacts, and the console script refuses to recurse-delete,
refuses a pre-existing run directory, and refuses to write through a reparse point.
- Native x64 and arm64: **not run**.

## What a Windows host must produce

```powershell
# 1. Identity of the tree under test.
go run ./parity/cmd/snapshot -tree <go-tree> -out <fresh-dir>
go run ./parity/cmd/snapshot -verify <fresh-dir> -id <sourceId>

# 2. The ABI gate first: it names the API and code a host cannot provide.
go test ./agent/winsandbox/ -run TestNativeAbiProbeRuns -v

# 3. Then the suites.
go test ./agent/ ./agent/winsandbox/ -v
```

A host where the probe fails skips the native cases and prints the failed API and code.
That output is the first thing to read.

## Sandbox design, in one paragraph

The grant is a read-merge-write, never a replacement: `SetEntriesInAclW` takes the current
DACL as its merge base, so every unrelated ACE survives. The three edits (capability
allow, `FILE_DELETE_CHILD` deny to Everyone, Low no-write-up label) land in ONE
`SetNamedSecurityInfoW`, and the apply is skipped when the exact ACE, deny and label
already stand, because re-applying an identical inheritable descriptor re-propagates the
whole tree. Grants are serialized per path. The guarantee is **partial** and reported as
such: hard links alias a granted file to a path outside it, reads stay unconfined, and
another AppContainer tool's ACL can hide a tree.
