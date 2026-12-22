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
| 4 | Overflow recovery | `CONTEXT_WINDOW_EXCEEDED` triggers prune and summary independently of the pressure threshold | `agent/retry.go` rebuilds one request after a usable history reduction and reports compaction failures in the turn | Single recovery |
| 5 | Automatic compaction | `compactionRetries` defaults to 1 extra pass | `compactUnderPressure` makes one summary attempt per trigger and reports a failed or insufficient checkpoint | Single pass |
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
| 11 | Summary call | replay the conversation prefix with system head, tools, span messages, and the summary instruction as the final user message | `fitSummaryNodes` selects a complete prefix and `spanReplay` sends it in surface order | Whole prefix |
| 12 | Checkpoint framing | `<compacted-summary>…</compacted-summary>` inside `CHECKPOINT_PREAMBLE` | same text, one block instead of three | ✓ v0.1.57 |
| 13 | Summarizer route | answered route → latest header → agent options; per-target overrides | **deliberate divergence**: manual `modelSelection` suggestion → session's last `model/selection` → answered route → catalog default → legacy configured route. One `SummaryRoute` drives the summary call, the window/retain budget and the recorded `provider`/`model` | ✓ changed for model-switch recovery |
| 14 | Event fields | `compactionId, sourceCommandId?, turn, budget?`; summary `+ summary, shadowedRange, shadowedSeqs, shadowedTokenCount, provider, model, maxTokens?, usage?, rawOutput?, llmStreamCall?` | all of them, plus `pressure`; `SetSummarizeRouteCall` is what records the call facts on the resolved route | ✓ v0.1.64 |
| 15 | Budget recording | `{contextWindow, reservedCompletionTokens, headroomTokens, thresholdRatio, thresholdTokens, retainTokens}` | `{contextWindowTokens, reservedCompletionTokens, headroomTokens, thresholdRatio, thresholdTokens, retainTokens, windowSource}` (one field named differently on the wire) | ✓ v0.1.55 |

A tool result pruned later in the log keeps its original position in the message list. Compaction selects nodes in that order for pairing, summary replay, and the recorded replacement. The commit checks that the selected nodes still match before it writes the summary.

dsh-go also serves an eluc-configurable absolute threshold through
`compaction/rules` and `compaction/rules/set` (`AbsoluteThresholdTokens`).
When it is smaller than the ratio budget it becomes the trigger, the retained
tail scales from it so it stays below the trigger, and the recorded budget
carries `absoluteThresholdTokens` and `thresholdSource` (`ratio` or
`absolute`). Node DSH has no equivalent setting, so this is an extension of the
budget, not a parity gap.

### Why the summarizer route departs from DSH

DSH's `conversationTarget` prefers the answered route. That is wrong after a
model switch away from a failing model: the last answer still names the old
model, the new selection has not answered yet, and every automatic or manual
compaction calls the old model again — so the turn fails before the new model
can ever answer and the session cannot recover. dsh-go therefore resolves the
compaction route once, in this order:

1. the manual caller's optional `modelSelection` suggestion (`commands/execute`
   `/compact` and `session/compact`); an unresolvable suggestion is logged and
   skipped, never a hard failure;
2. the session's last selected model (`model/selection`), which is the route its
   next turn will run on;
3. the answered route, for logs that predate `model/selection`;
4. the catalog default, then the legacy single-route configuration.

The chosen route drives the summarization call, the context window and retained
tail the span is chosen against, and the `provider`/`model` written on
`compaction/summary`. A suggestion applies to that one compaction only and never
writes `model/selection`. A failed summarization call still makes one attempt —
there is no automatic second attempt on another model.

Tool-result pruning counts Unicode code points in text blocks. Each replacement keeps the configured head and tail, including room for the omission marker within the threshold. A second pass skips the replacement because it already fits.

## Request shaping (outside the compaction matrix, measured together)

| # | Mechanism | DSH | dsh-go | State |
|---|---|---|---|---|
| 16 | Output cap | `clampMaxTokensToContext`: `min(maxTokens, window − prompt − 4096)` | `clampOutputToContext` in `agent/turn.go` | ✓ v0.1.59 |
| 17 | Failure codes | `MALFORMED_RESPONSE`, `PI_AI_ERROR` | renamed (were `BAD_RESPONSE`, `PROVIDER`) | ✓ v0.1.60 |
| 18 | Missing `finish_reason` | `compat.supportsFinishReason` → `TRANSPORT` | `llm.Config.SupportsFinishReason` from the catalog, per-route clients | ✓ v0.1.61 |
| 19 | Retry policy | per-model `retryPolicy` | `modelconfig.Model.RetryPolicy` → `Route.RetryPolicy` → `streamWithRetry` | ✓ v0.1.62 |
| 20 | Summarizer request identity | `purpose:'compaction'` on the call; the deepseek adapter adds `x-deepseek-harness-compact: 1` | `llm.Request.Purpose` → `x-deepseek-harness-compact: 1` on every protocol | ✓ v0.1.130 |

## Summary request sizing

The summary request replays the recorded system prompt when available, the last request's tool schemas, and every projected message in the selected prefix. If the prefix exceeds the summarizer's estimated input budget, selection moves the cut earlier to a complete tool-call/result boundary. Newer messages beyond the cut stay on the surface. The summarizer uses an 8% window margin and caps the output by the available context and the model's output limit.

An empty, truncated, or non-shrinking summary records a failed compaction and leaves the selected span in place. If a valid checkpoint still leaves automatic pressure above threshold, the turn reports the remaining pressure and keeps the committed checkpoint. On overflow, a failed compaction ends the turn with its cause. The inbox preserves input that was claimed before the failure and waits for the user to resume.

## Known differences that are deliberate

Rows 21–23 are not gaps to close; each one is a place where dsh-go serves the same
result a different way, or where the difference cannot be observed on a deployment
that does not declare the feature.

| # | Item | Why it is not implemented |
|---|---|---|
| 21 | `toolHistory` / `toolUpdate` / `projectToolUpdates` | A route that declares nothing (`tool_update` absent from the listing, which is every model the local proxy publishes) makes DSH's projection a no-op: developer messages are dropped and the full tool list is sent — exactly what dsh-go does by not having the feature. It becomes real work only when a catalog starts declaring `tool_update`. |
| 22 | `deferLoading`, file-id uploads, `systemPromptUpdate`, `stop` / `temperature` | These have no counterpart in dsh-go's request shape at all; implementing them would be aligning fields, not behavior. |
| 23 | Token estimate accuracy | `estimateTokens` uses DSH's own constant (4 chars/token plus the same per-block and per-role overhead), so a frame estimate that reads low against the provider's bill reads low on DSH too. Not a difference. |

The cacheable prefix uses the recorded tool schemas and the same conversation projection as the regular request. Signed thinking is replayed when it matches that prefix.
