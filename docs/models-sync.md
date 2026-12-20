# Model routes: listed at runtime, snapshotted offline

A dsh-go deployment has two model sources, and they have different jobs:

- **Runtime listing (authoritative).** The server probes `GET {origin}/v1/models`
  at startup and every hour after a success — DSH's
  `DEFAULT_MODELS_MAX_AGE_MS`, which this build used to halve to thirty minutes
  for no benefit. It is the way DSH's `--model-listing-dynamic` behaves. A host
  that names no flag gets
  `llm-proxy=http://127.0.0.1:8890,groupByProviders=true,agent-runner=dsh`
  (`host.Options.ApplyDefaults`), which is the deployment this file is about.
  `--model-listing-dynamic off` serves the static patch only.
- **Static snapshot (the floor).** `dsh-go models sync` writes the patch from the
  same listing. It is what the server serves before the first probe answers, what
  it keeps serving when the gateway is unreachable, and what a host with no
  gateway runs on.

They are merged the way DSH merges its own hand-declared providers: every patch
provider stays served, a successful listing replaces the providers whose ids it
names, a failed probe keeps the previous overlay, and an empty listing clears its
own overlay. There is no third "fall back to the file" step, because the file was
never withdrawn.

A probe that serves fewer rows than the listing advertised says so: the rows it
could not put on a route are named in `models/catalog`'s `failures` array and in
the log (`models: <shell> dropped "<id>": <why>`). A gateway answering 200 while
half its rows disappear is otherwise indistinguishable from a gateway that serves
less — which is exactly how a 48-model provider once showed 8.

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
line; it is then sized by its route's default and finally by
`modelconfig.DefaultLiveContextWindow` (1,000,000), which is DSH's
`DEFAULT_CONTEXT_WINDOW`. It is never sized by another model's window — borrowing
the catalog default's number is what made 65 routes compact against the 30,000 one
unrelated route had asked for.

An override is the only thing that may contradict the listing, and it is for a
measurement. No window is overridden on this machine: the one that was is gone,
and why it went is the cautionary half of this document. It pinned
`llm-proxy-opencode/deepseek-v4.1-flash` to 30,000 after a 203k request was
rejected on 2026-11-24 — on the bare `opencode` provider, not on this route. The
route now answers 400,033 prompt tokens, so the pin was costing a 33x compaction
frequency (trigger 24,000 instead of 800,000) against a megatoken of real
capacity.

The runtime applies that file on every probe (`host/live.go`), so the number
survives a successful listing. Without that re-read, a successful probe would
replace the whole provider and take the measured window with it.

**`protocol`.** The listing says `openai-responses` for the opencode and grok
routes, and both wires answer on them — a two-step tool loop completed on each.
The patch in use says `openai-chat`, which is the wire with the usage history, so
those two carry an override and the other five do not. Deleting those two lines is
a supported choice and is what makes this file behave exactly as DSH does.

## Overrides

Hand-written, beside the patch, never written by any command:

```yaml
# cordis.overrides.yml
baseURL: http://127.0.0.1:8890
apiKey: local-proxy
providers:
  commandcode:
    api: anthropic-messages
    displayName: Command Code (llm-proxy)
models:
  llm-proxy-compass-api/claude-opus-5-5:
    contextWindow: 200000
    reason: "the gateway answers 400 past 200k; the listing claims 1000000"
agentDefault:
  provider: opencode
  model: deepseek-v4.1-flash
  reasoningEffort: high
```

`agentDefault` accepts `provider`, `model` and `reasoningEffort`. All three are
generator-only: they decide what `agent-default-model` says in the patch, and the
runtime reads that entry, not this file. Until 2026-12-07 `reasoningEffort` was
missing here, so a deployment that named `high` generated a patch that named
none and every session started on the model's own default instead.

`models` keys are looked up in three spellings, most specific first, so both the
generator's key and DSH's exist without a migration:

1. `{shell}-{owned_by}/{model id}` — what `models sync` writes, and what the files
   on this machine contain;
2. `{owned_by}/{model id}`;
3. `{model id}` — DSH's `modelOverrides[row.id]`.

`providers` keys are `owned_by`. Each model writes its own `api:`, so a route and
its models answer different questions:

- the **route's** `api:` is the default its models inherit when they name none,
  decided in this order (DSH's):
  1. an explicit `api:` under `providers:` here;
  2. the wire most of the listing's rows name;
  3. `openai-responses` — DSH's fallback (`?? 'openai-responses'` in
     `live-catalog.ts`), for a gateway that labels nothing.
- a **model's** `api:` is decided by: an explicit override for that model, then
  the listing's `protocol` for that row, then the route default.

Every model line carries its own `api:`, including the ones that agree with their
route. Writing only the disagreeing ones would make a model's wire depend on a
recount of its siblings, so a probe that dropped one row could move a model to
another wire with no line of the patch changing.

The provider order used to be "override, else `openai-chat`", and the difference
matters: with that order a route the listing already described correctly still
needed a hand-written entry to avoid being generated on the wrong wire. Five of
this deployment's seven `api:` lines existed for no other reason, and an empty
`providers:` block generated seven chat routes where five answered 404
(`unknown model`, and on `ais-openai` an upstream 404 with an empty body).

Two spellings of Chat Completions are accepted, because the two harnesses use
different names for the same wire: `openai-chat` here, `openai-completions` in
DSH's `PROTOCOLS` table. Reading only one of them would treat a listing written in
the other's vocabulary as "no opinion" and fall through to `openai-responses`.
`google-generative-ai` is named rather than silently rerouted: this build has no
encoder for it, so a route advertising it is reported instead of served on a wire
it does not answer.

### One provider, several wires

A group whose rows advertise more than one protocol is generated like any other:
one route under `{shell}-{owned_by}`, the route's `api:` set to the majority wire,
and each model's `api:` written beside its id. A gateway that serves an
Anthropic-shaped route beside an OpenAI Responses route is describing one upstream,
and the protocol is a property of the model — pi-ai, the engine DSH drives,
already dispatches per model (`api: single | byApi[model.api]`, see
`@earendil-works/pi-ai` `dist/models.js`) and ships six of its own forty providers
that way, `opencode` among them with four wires.

This used to be refused. The old rule read DSH's live-catalog behaviour — "a group
whose rows disagree has no single wire, so drop it" — and reproduced it, which on
2026-12-19 meant a gateway advertising 48 models under `compass-api` produced no
route at all, and the picker fell back to a stale 8-model snapshot from an earlier
sync. Nothing said why: the listing answered 200 and `failures` was empty.

The other way to keep a route single-wire would be to split the group into
`{shell}-{owned_by}-{protocol}`. That is what `llm-proxy dsh-models` still emits,
and this backend reads it fine, but it invents a second provider for one upstream
and costs every recorded selection its route. Do not reintroduce it here.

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

### baseURL follows the protocol at runtime

dsh-go appends only the path (`llm/stream.go`: `BaseURL + "/messages"`), so it
needs the `/v1` in `baseURL` for every protocol. A runtime route therefore uses
`{origin}/v1` for chat and responses and the bare `{origin}` for
`anthropic-messages`, matching what DSH synthesizes. The generated patch keeps
`{origin}/v1` for every protocol because that is what the routes on this machine
were proven against.

## Proving a new protocol

A route appearing in the catalog is not proof it can talk. The first
`anthropic-messages` route was verified with one real prompt: the transcript
recorded `provider: commandcode`, the reply arrived, and `usage` reported tokens.
Do that before trusting a new protocol in the patch.
