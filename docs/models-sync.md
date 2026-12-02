# Model routes: generate, don't hand-write

`dsh-go models sync` regenerates the cordis patch that defines every model route
from the listing llm-proxy publishes. This file records the two decisions that
are not obvious from the code.

## Why a generator

`GET /v1/models` on the proxy already advertises every route it serves, with
`owned_by`, `protocol`, `context_window`, `max_tokens` and reasoning efforts. The
patch was written by hand instead, and this machine ended up declaring two of
seven providers — the other five were unreachable, and a selection naming one of
them failed with `unknown provider`.

```
dsh-go models sync                      # write the patch
dsh-go models sync --check              # exit 1 when it is stale (CI gate)
dsh-go models sync --dry-run            # print it
```

Output is sorted and carries no timestamp, so two runs over the same listing are
byte-identical and `--check` is a gate rather than a diff nobody reads.

## Two fields are not copied

**`contextWindow`.** The listing's value is used verbatim, the way DSH reads it:
`capacity()` in `packages/llm/llm-pi-ai/src/live-catalog.ts` returns the first
positive number and does not bound it, so a route that advertises a megatoken is
recorded as a megatoken. A model that advertises nothing gets no `contextWindow`
line instead of an invented one; compaction then falls back to the catalog default
window. An override is the only thing that may contradict the listing, and it is
for a measurement (see the opencode entry: 30000, after a 203k request was
rejected there).

**`protocol`.** The listing says `openai-responses` for the opencode routes while
the patch in use says `openai-chat`, and sessions on it work. Changing the wire is
a separate decision from regenerating a list, so overrides own it.

## Overrides

Hand-written, beside the generated patch, never overwritten:

```yaml
# cordis.overrides.yml
cap: 128000
providers:
  commandcode:
    api: anthropic-messages
    displayName: Command Code (llm-proxy)
models:
  opencode/deepseek-v4.1-flash:
    contextWindow: 30000
    reason: "203k rejected; keep the value compaction was tuned to"
agentDefault:
  provider: opencode
  model: deepseek-v4.1-flash
```

## Naming

A generated route is `{shell}-{owned_by}`, with the shell defaulting to
`llm-proxy` and `--shell` overriding it. This is DSH's rule for a grouped
gateway, in `packages/llm/llm-pi-ai/src/live-catalog.ts` of deepseek-harness:

```ts
providers[`${shell.id}-${ownedBy}`] = { displayName: ownedBy, ... }
```

The shell is named by whoever launches the gateway, which is why it is a flag here
and not a constant buried in the writer. `displayName` keeps the listing's own
name: the id already carries the gateway, so `opencode (llm-proxy)` would only
restate it.

Bare names still resolve. `currentSelection` skips a selection the catalog cannot
serve and falls back to the default (`agent/agent.go`) without saying so, so a
name change is not cosmetic. Sessions recorded before the prefix existed — 109 on
this machine — are matched onto the prefixed route by `Catalog.aliasProvider`,
one direction only and never listed, so the picker shows each route once.

Measured against this machine's 500 recorded selections: 192 resolved under the
bare-name patch, 490 under the prefixed one. The ten that still do not are real
gaps, not naming: `stub`/`opencode-go` providers that never existed here, and two
model ids the gateway no longer lists.

### baseURL is not part of the naming rule

DSH gives an `anthropic-messages` route the bare origin, because its client
appends `/v1/messages` itself. dsh-go appends only the path (`llm/stream.go`:
`BaseURL + "/messages"`), so the generated `baseURL` keeps the `/v1` for every
protocol. Copying the DSH shape here would request `origin/messages`.

## Proving a new protocol

A route appearing in the catalog is not proof it can talk. The first
`anthropic-messages` route was verified with one real prompt: the transcript
recorded `provider: commandcode`, the reply arrived, and `usage` reported tokens.
Do that before trusting a new protocol in the patch.
