# Compaction alignment with DSH

The checklist this file keeps is the one the compaction work was audited against:
each row names the DSH source, the dsh-go implementation, the version that landed
it, and the test that proves it. A row without a ✓ is a known difference, not an
oversight.

DSH references are to `packages/compaction/compaction-basic/src/`,
`packages/llm/token-meter/src/` and `packages/compaction/compaction/src/types.ts`.

## Pressure and trigger

| # | Mechanism | DSH | dsh-go | State |
|---|---|---|---|---|
| 1 | Pressure reading | `token-meter measure`: last billed request as baseline + heuristic delta of the surface since | `agent/compaction.go` `billedUsage` + `frameEstimateBefore` + `pressureTokens` (anchor, delta, source, anchor seq) | ✓ v0.1.54, v0.1.58 |
| 2 | Threshold budget | `config.ts resolveCompactSpec`: `min(window×ratio, (window−reservedCompletion)−headroom)`, headroom default 65,536 clipped to the ratio slack | `agent/compaction.go` `compactionBudget` + `maxTokensFor` | ✓ v0.1.55 |
| 3 | Trigger points | `agent/pre-step` pressure, model-switch pressure, request-overflow recovery | `compactUnderPressure` before each step (`agent/turn.go`); a model switch is picked up because the budget resolves the session's current selection | ✓ v0.1.56 |
| 4 | Overflow recovery | `CONTEXT_WINDOW_EXCEEDED` → prune → compact (threshold ignored) → retry, `maxOverflowRetries` default 1 | `llm.CodeContextWindowExceeded` (4xx body and in-stream) + `agent/retry.go` overflow branch | ✓ v0.1.56 |
| 5 | Compaction retries | `compactionRetries` default 1; refuses a range that only re-summarizes a checkpoint | `compactionUnderPressure` retry loop + `checkpointOnlyRefusal` | ✓ v0.1.64 |
| 6 | Prune then re-measure | prune, remeasure, re-check threshold | `compactUnderPressure` (same order) | ✓ pre-existing |

## Range, prices and guards

| # | Mechanism | DSH | dsh-go | State |
|---|---|---|---|---|
| 7 | Range selection | `selectCompactableRange` priced by the meter, token retention | `compactableRange` + `retainedFrom` (token retention) | ✓ pre-existing, priced by #8 |
| 8 | Retained-tail price | derived messages | `eventTokens` / `derivedMessage` | ✓ v0.1.58 |
| 9 | Shadow price (`shadowedTokenCount`) | derived messages | `compactSurface` uses `eventTokens` | ✓ v0.1.58 |
| 10 | Surface guard | `assertNoActiveCompaction`, `replaceGeneration`, region validation | `Session.Compact` refuses a range another compaction shadowed | ✓ v0.1.58 (no generation counter) |

## Summarizer and checkpoint

| # | Mechanism | DSH | dsh-go | State |
|---|---|---|---|---|
| 11 | Summary call | replay the conversation prefix (system head, tools, span messages) + instruction as the final user message, for cache reuse | `agent/compaction_summarize.go` `summarizeSpan` + `spanReplay` | ✓ v0.1.57, replay budget fixed v0.1.128 |
| 12 | Checkpoint framing | `<compacted-summary>…</compacted-summary>` inside `CHECKPOINT_PREAMBLE` | same text, one block instead of three | ✓ v0.1.57 |
| 13 | Summarizer route | answered route → latest header → agent options; per-target overrides | `answeredRoute` (same order, no per-target override) | ✓ v0.1.57 |
| 14 | Event fields | `compactionId, sourceCommandId?, turn, budget?`; summary `+ summary, shadowedRange, shadowedSeqs, shadowedTokenCount, provider, model, maxTokens?, usage?, rawOutput?, llmStreamCall?` | all of them, plus `pressure`; `SetSummarizeCall` is what records the call facts | ✓ v0.1.64 |
| 15 | Budget recording | `{contextWindow, reservedCompletionTokens, headroomTokens, thresholdRatio, thresholdTokens, retainTokens}` | `{contextWindowTokens, reservedCompletionTokens, headroomTokens, thresholdRatio, thresholdTokens, retainTokens, windowSource}` (one field named differently on the wire) | ✓ v0.1.55 |

## Request shaping (outside the compaction matrix, measured together)

| # | Mechanism | DSH | dsh-go | State |
|---|---|---|---|---|
| 16 | Output cap | `clampMaxTokensToContext`: `min(maxTokens, window − prompt − 4096)` | `clampOutputToContext` in `agent/turn.go` | ✓ v0.1.59 |
| 17 | Failure codes | `MALFORMED_RESPONSE`, `PI_AI_ERROR` | renamed (were `BAD_RESPONSE`, `PROVIDER`) | ✓ v0.1.60 |
| 18 | Missing `finish_reason` | `compat.supportsFinishReason` → `TRANSPORT` | `llm.Config.SupportsFinishReason` from the catalog, per-route clients | ✓ v0.1.61 |
| 19 | Retry policy | per-model `retryPolicy` | `modelconfig.Model.RetryPolicy` → `Route.RetryPolicy` → `streamWithRetry` | ✓ v0.1.62 |

## Where row 11 used to be wrong

Until v0.1.128 the dsh-go cell of row 11 was a ✓ that did not hold: the replay was
capped at its newest 120,000 characters, whatever the route's window was. A
575,539-token fold on a 1M-window model therefore reached the summarizer as ~7% of
itself, and every human turn in that span — including the request that started the
work — was never sent. The checkpoint that came back said so in its own words
("no explicit user question survives in the visible transcript"), and the next turn
correctly reported that it had no question to answer.

The replay is now budgeted from the routed window (`summaryReplayChars`), so the
whole span goes in whenever the model can hold it — DSH's behavior. A span that
still does not fit is cut in the MIDDLE: the head (the ask and its constraints) and
the newest messages survive, and the gap is stated in the replay. The call records
`inputChars` and `inputTruncated` on `compaction/summary`, so "the summary omits the
request" is answered by the log instead of by reading the summarizer.
