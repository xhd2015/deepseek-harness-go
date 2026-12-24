package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"runtime/debug"
	"strings"
	"sync"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

type pendingCall struct {
	block llm.ContentBlock
	seq   int64
}

// run executes queued prompts and reports whether automatic follow-ups must wait.
func (r *Runner) run(ctx context.Context, req PromptRequest) (stopQueue bool) {
	sess := req.Session
	if err := r.ensurePreamble(sess); err != nil {
		r.logf("session %s: preamble: %v", sess.ID(), err)
	}
	for {
		turn := nextTurn(sess.Events(session.EventTurnStart))
		// A bug in one model turn must cost that turn, not the process: without
		// this, a decoder fault leaves the turn open and takes every other session
		// down with it.
		func() {
			defer r.recoverTurn(sess, turn)
			stopQueue = r.driveTurn(ctx, req, sess, turn)
		}()
		if stopQueue || ctx.Err() != nil {
			return
		}
		// DSH's driver contains a failed turn at kick(): turn() throws instead of
		// returning true to open the next queued turn, so the prompt endTurn just
		// returned to the inbox stays there for the user. Without this check run()
		// re-claims that prompt at once, failing in a tight loop.
		if turnEndedInError(ctx, sess, turn) {
			return true
		}
		// A prompt queued for the next turn runs without waiting for the page to ask
		// again: the inbox drains at the turn boundary, not on a new request.
		next, ok, err := r.claimNextTurnPrompt(sess)
		if err != nil {
			r.logf("session %s: claim queued prompt: %v", sess.ID(), err)
			return
		}
		if ok {
			req = promptFromInboxMessage(sess, next)
			continue
		}
		// A steer that arrived after the last step boundary still has a turn to
		// join: open one for it rather than leaving it queued until someone types.
		state, stateErr := r.inboxState(sess)
		if stateErr != nil || len(state.NextStep) == 0 {
			return
		}
		req = PromptRequest{Session: sess, Continuation: true}
	}
}

// driveTurn runs one turn and reports whether the queue needs to wait for
// the user before opening another turn.
func (r *Runner) driveTurn(ctx context.Context, req PromptRequest, sess *session.Session, turn int) (stopQueue bool) {
	started := r.startTurn
	if req.Continuation {
		// A continuation acts on history that was already committed (an injected
		// batch or an edit), so it opens a turn without appending a user message.
		started = r.startContinuationTurn
	}
	// Pressure is checked at the top of the step loop, not here.
	//
	// DSH opens the turn first and compacts at pre-step (agent-loop/src/agent.ts
	// appends turn/start before the loop; compaction-basic subscribes to
	// agent/pre-step), and the order is load-bearing beyond the log: a
	// compaction row written before turn/start belongs to no turn, and a reader
	// that groups the transcript by turn drops it — the "Compacted …" card
	// disappeared on every reload while the events were in the log.
	//
	// The model-free prune still runs first and the result is re-measured, in
	// compactUnderPressure itself: cutting a few oversized tool results usually
	// closes the excess on its own, and summarizing history to reclaim text that
	// could simply be trimmed would spend a model call to lose more than it saved.
	// Steers that outlived their turn are claimed by this turn's first step. The
	// claim is written before the turn opens so a reader sees the batch as claimed
	// before the message that carries it. Its messages are committed below, after
	// turn/start, the way every user message is.
	claimed, claimErr := r.claimStepMessages(sess)
	if claimErr != nil {
		r.logf("session %s: claim step messages: %v", sess.ID(), claimErr)
	}
	req, err := started(sess, req, turn)
	if err != nil {
		r.logf("session %s: start turn: %v", sess.ID(), err)
		r.endTurn(sess, turn, map[string]any{"kind": "error", "error": failureOf(err)})
		return
	}
	// The turn is the path DSH's prepareCall guards: awaiting here is what keeps a
	// request from routing against a snapshot the listing has already superseded.
	// A wait that expires is reported and the turn continues — a gateway that never
	// answers must leave a working server behind, not a hung one.
	if err := r.awaitCatalog(ctx); err != nil {
		r.logf("session %s: catalog not ready, routing against the installed surface: %v", sess.ID(), err)
	}
	selection := r.currentSelection(sess)
	if selection.Provider == "" || selection.Model == "" {
		// DSH's preStep refuses a step with no route to call
		// (packages/core/agent-loop/src/agent.ts:562-564); a plain error keeps its
		// failure code UNKNOWN there and here.
		r.endTurn(sess, turn, map[string]any{"kind": "error", "error": failureOf(fmt.Errorf(
			"agent %q has no provider/model: set AgentOptions.provider and AgentOptions.model or record a model selection", sess.ID()))})
		return
	}
	route, client, err := r.resolve(selection)
	if err != nil {
		r.endTurn(sess, turn, map[string]any{"kind": "error", "error": failureOf(err)})
		return
	}
	// The claimed input is committed by drive(), after the pre-step compaction.
	return r.drive(ctx, sess, turn, route, client, req, claimed)
}

// turnEndedInError reports whether the turn that just settled ended in an error
// or an abort. DSH throws such a turn out of turn() to kick(), where it is
// contained, so the queue is never drained from a failed turn.
func turnEndedInError(ctx context.Context, sess *session.Session, turn int) bool {
	kind := ""
	_, ok, err := sess.FindEvent(ctx, session.EventTurnEnd, -1, func(event session.Event) bool {
		var end struct {
			Turn   int `json:"turn"`
			Reason struct {
				Kind string `json:"kind"`
			} `json:"reason"`
		}
		if json.Unmarshal(event.Data, &end) != nil || end.Turn != turn {
			return false
		}
		kind = end.Reason.Kind
		return true
	})
	if err != nil || !ok {
		return false
	}
	return kind == session.TurnError || kind == session.TurnAborted
}

// recoverTurn closes a turn that panicked and reports the fault, so the log
// keeps a terminal event and the server keeps running.
func (r *Runner) recoverTurn(sess *session.Session, turn int) {
	failure := recover()
	if failure == nil {
		return
	}
	r.logf("session %s: turn %d panicked: %v\n%s", sess.ID(), turn, failure, debug.Stack())
	r.endTurn(sess, turn, map[string]any{
		"kind": "error",
		"error": map[string]any{
			"code":    "PANIC",
			"message": fmt.Sprintf("internal error: %v", failure),
		},
	})
}

// startContinuationTurn opens a turn on already-committed history.
func (r *Runner) startContinuationTurn(sess *session.Session, req PromptRequest, turn int) (PromptRequest, error) {
	if _, err := sess.Append(session.EventTurnStart, map[string]any{"turn": turn}); err != nil {
		return req, err
	}
	return req, nil
}

func (r *Runner) drive(ctx context.Context, sess *session.Session, turn int, route modelconfig.Route, client *llm.Client, req PromptRequest, claimed []session.InboxMessage) (stopQueue bool) {
	// A turn is bounded by what the model asks for, not by a step count: it runs
	// while each step returns tool calls and ends at the first step that returns
	// none. That is the rule DSH uses -- its loop is `while (true)` and exits on a
	// step with no tool calls, on max-tokens, on abort, or when the turn has no
	// further input (packages/core/agent-loop/src/agent.ts).
	//
	// A fixed cap is not a safety net here: it truncates exactly the long tasks
	// that legitimately need many steps and reports them as an error, while the
	// loop already stops on its own the moment the model stops calling tools.
	for step := 1; ; step++ {
		if ctx.Err() != nil {
			r.endTurn(sess, turn, haltedReason(ctx))
			return
		}
		// Pressure is a per-step fact, not a per-turn one: a long turn adds a tool
		// result every step, and DSH checks before each proposed step
		// (compaction-basic/src/index.ts, agent/pre-step). Checking only when the
		// turn opens let a session cross the window in the middle of a turn and be
		// refused there.
		turnNumber := int64(turn)
		if err := r.compactUnderPressure(ctx, sess, &turnNumber); err != nil {
			// The session cannot get under its window, so this turn ends as an error
			// rather than continuing to a request the provider would refuse. The
			// compaction/end event already records why; this is what makes the surface
			// show it instead of a session that merely looks stuck.
			if ctx.Err() != nil {
				r.endTurn(sess, turn, haltedReason(ctx))
			} else {
				r.endTurn(sess, turn, map[string]any{"kind": "error", "error": failureOf(err)})
			}
			// The opening prompt may have been returned to the queue because
			// compaction failed before its step. Leave it for the user to resume.
			return true
		}
		if step > 1 {
			// A model selected mid-turn takes effect here, at the boundary: swapping
			// inside a request would cut the reasoning and tool-call semantics the
			// step already committed to.
			if next, nextClient, err := r.resolve(r.currentSelection(sess)); err == nil {
				route, client = next, nextClient
			}
			r.appendPendingNotices(sess)
		}
		// step/start follows the pre-step compaction, for the opening step too.
		//
		// DSH compacts inside the pre-step hook and appends step/start after it
		// (agent-loop/src/agent.ts: preStep at 586, step/start at 602), so a
		// compaction checkpoint is a turn-level node. A checkpoint written after
		// step/start is a step-level node instead, and the transcript folds it into
		// the turn's process — which is collapsed — so the "Compacted …" card is
		// hidden even though both events are in the log and served by the page API.
		stepStart, err := sess.Append(session.EventStepStart, map[string]any{"turn": turn, "step": step})
		if err != nil {
			r.finishStepError(sess, turn, step, err)
			return
		}
		if step == 1 {
			// The system node goes first: DSH's log keeps it as the surface head,
			// and a system/message written after any message makes the session
			// unreadable to DSH (session-format-v3-to-v4).
			if err := r.commitSystemPrompt(sess, turn, step); err != nil {
				r.finishStepError(sess, turn, step, err)
				return
			}
			// The claimed input is committed inside the step, after step/start: DSH
			// opens the step and then appends decision.messages (agent.ts:708).
			if !req.Continuation {
				if err := r.commitTurnInput(sess, req, turn, TextContent(req.Content)); err != nil {
					r.logf("session %s: commit turn input: %v", sess.ID(), err)
					r.endTurn(sess, turn, map[string]any{"kind": "error", "error": failureOf(err)})
					return
				}
			}
			for _, message := range claimed {
				if err := r.appendClaimedUser(sess, message); err != nil {
					r.logf("session %s: append steered message: %v", sess.ID(), err)
					r.endTurn(sess, turn, map[string]any{"kind": "error", "error": failureOf(err)})
					return
				}
			}
		}
		// The request header records the route and the assembled tool schemas a
		// committed request actually used; consumers fold it into lastUsed.
		// The header this step is about to write replaces the one the model has
		// seen. Capture the old one first: a producer that reports a change must
		// compare against what was sent, not against what is being sent now.
		previousHeader, _ := indexedLastRequestHeader(sess)
		if err := r.logRequestHeader(sess, route, turn, step); err != nil {
			r.finishStepError(sess, turn, step, err)
			return
		}
		if err := r.logRequestContext(sess, route); err != nil {
			r.finishStepError(sess, turn, step, err)
			return
		}
		// The frame this step actually sends, priced once here where the route, the
		// system prompt and the tool schema are all in hand. A client reads the three
		// numbers off the log instead of re-deriving them, and an incremental reader
		// folds one row per request rather than the whole artifact.
		if err := r.logRequestFrame(sess, route); err != nil {
			r.finishStepError(sess, turn, step, err)
			return
		}
		// Proactive layer: a request that would exceed the route's image budget
		// drops its oldest images now, so the provider never has to reject it.
		if dropped, err := r.enforceImageBudget(sess, imageBudgetOf(route.ImageBudget)); err != nil {
			r.finishStepError(sess, turn, step, err)
			return
		} else if dropped > 0 {
			r.logf("session %s: offloaded %d images to fit the request budget", sess.ID(), dropped)
		}
		// Context producers run here, after the route and the request envelope are
		// on record and before the request is built: what the log says the model
		// received must already be what it received. DSH runs the same producers
		// in its `agent/pre-step` waterfall; the pipeline in context_inject.go
		// writes their order down instead of reconstructing it from registration.
		if err := r.injectContext(injectInput{
			sess: sess, turn: int64(turn), step: int64(step), route: route,
			stepStartSeq: stepStart.Seq, previousHeader: previousHeader,
		}); err != nil {
			r.finishStepError(sess, turn, step, err)
			return
		}
		// Before the request is built: the prompt the model is about to receive must
		// already be the one the log says it received. Only a changed section writes
		// a row, so a steady session adds nothing here.
		if err := r.commitSystemPrompt(sess, turn, step); err != nil {
			r.finishStepError(sess, turn, step, err)
			return
		}
		// After the route is on record, so the title call can use the same route the
		// turn does. It runs in the background: a name is decoration and must not
		// delay the first token. Only the first step of the first turn can qualify,
		// which maybeGenerateTitle decides from the log.
		if turn == 1 && step == 1 {
			r.maybeGenerateTitle(sess, route, client)
		}
		// DSH sizes each request's output cap against what the window has left
		// (pi-ai clampMaxTokensToContext); asking for the model's whole allowance
		// while the prompt already fills the window is a refusal waiting to happen.
		completion, attempt, prefixDigest, streamErr := r.streamWithRetry(ctx, sess, turn, step, route, client, llm.Request{
			Model: route.Model,
			// The model's own output cap, not a number invented here: a turn cut
			// short by a ceiling the caller never chose reads exactly like a model
			// that ran out of things to say, and sends the person to the wrong place.
			ReasoningEffort: route.ReasoningEffort,
			Tools:           r.tools.toolsFor(presetIDOf(sess)),
			SessionID:       sess.ID(),
		}, func() *session.AssistantAttempt {
			return sess.BeginAssistantAttempt(turn, step)
		}, func(failed *session.AssistantAttempt) {
			r.appendAttempt(sess, turn, step, failed)
			failed.Abandon()
		})
		if streamErr != nil {
			if attempt == nil {
				if ctx.Err() != nil {
					r.endStep(sess, turn, step)
					r.endTurn(sess, turn, haltedReason(ctx))
				} else {
					r.finishStepError(sess, turn, step, streamErr)
				}
				return false
			}
			r.settleFailedAttempt(ctx, sess, turn, step, route, attempt, completion, streamErr)
			return errors.Is(streamErr, ErrCompactionSummary)
		}
		content := assistantContent(completion.Blocks, true)
		seq, err := r.appendAssistantMessage(sess, turn, step, route, completion, content, attempt, false, prefixDigest)
		if err != nil {
			attempt.Abandon()
			r.finishStepError(sess, turn, step, err)
			return
		}
		attempt.Settle(session.EventAssistantMessage, seq)
		// Seed recovery from the assistant message's own tool-call blocks, before
		// any tool/call row is written: a failed append must not leave a call the
		// model asked for permanently unanswered.
		recovery := newStepToolRecovery(completion.Blocks)

		if completion.FinishReason == "max-tokens" {
			// A tool call can arrive with the ceiling; the step must still answer it
			// before closing, or the next request carries a dangling tool_use.
			if err := r.settleToolRecovery(sess, turn, step, recovery); err != nil {
				r.logf("session %s: could not settle tool calls at token limit: %v", sess.ID(), err)
				return true
			}
			r.endStep(sess, turn, step)
			r.endTurn(sess, turn, map[string]any{"kind": "max-tokens"})
			// A reasoning-only stop spent the whole budget thinking and said nothing.
			// With the per-session policy on, follow it up instead of leaving the
			// person to type "keep going" — bounded, so a model stuck at the cap
			// returns control rather than looping on the user's budget.
			r.followupThinkingCap(ctx, sess)
			return
		}

		calls, callErr := r.appendToolCalls(sess, turn, step, completion.Blocks)
		for _, call := range calls {
			recovery.markStarted(call.block.ID, call.seq)
		}
		if callErr != nil {
			// Answer every block the assistant message committed, including the ones
			// whose tool/call row never landed, before the step ends.
			if err := r.settleToolRecovery(sess, turn, step, recovery); err != nil {
				r.logf("session %s: could not settle tool calls after append failed (%v): %v", sess.ID(), callErr, err)
				return true
			}
			r.finishStepError(sess, turn, step, callErr)
			return
		}
		if len(calls) == 0 {
			if err := r.settleToolRecovery(sess, turn, step, recovery); err != nil {
				r.logf("session %s: could not settle tool calls before ending step %d: %v", sess.ID(), step, err)
				return true
			}
			r.endStep(sess, turn, step)
			r.endTurn(sess, turn, map[string]any{"kind": "completed"})
			return
		}
		handedOff := r.runToolCalls(ctx, sess, turn, step, calls)
		// A handoff stops here, before anything else touches the log: no missing
		// results are filled in, the step is not closed and the turn is not ended.
		// The log is left exactly as a crash leaves it -- an open turn whose
		// question has no result -- which is the shape the next process resumes.
		if handedOff || errors.Is(context.Cause(ctx), errHandoff) {
			return
		}
		// Every committed call must be answered, including one whose tool never ran
		// because the step was cancelled.
		if err := r.settleToolRecovery(sess, turn, step, recovery); err != nil {
			r.logf("session %s: could not settle tool calls before ending step %d: %v", sess.ID(), step, err)
			return true
		}
		r.endStep(sess, turn, step)
		// A graceful shutdown suspends the turn here, at the only point where
		// nothing is in flight: every tool call has its result, the response is
		// committed, and the step is closed. The history is sendable and the next
		// resume continues from exactly this line -- which is what "paused" means
		// in this codebase, so the durable record needs no new vocabulary.
		if r.pauseAtCheckpoint(sess.ID()) {
			r.endTurn(sess, turn, haltReason(errPaused))
			return
		}
		// A prompt steered during this step joins the turn at this boundary: it
		// becomes a user message the next request carries, without cancelling the
		// turn that produced the tool results above.
		if ctx.Err() == nil {
			claimed, claimErr := r.claimStepMessages(sess)
			if claimErr != nil {
				r.logf("session %s: claim steered prompts: %v", sess.ID(), claimErr)
				r.endTurn(sess, turn, map[string]any{"kind": "error", "error": failureOf(claimErr)})
				return
			}
			if len(claimed) > 0 {
				for _, message := range claimed {
					if err := r.appendClaimedUser(sess, message); err != nil {
						r.logf("session %s: append steered prompt: %v", sess.ID(), err)
						r.endTurn(sess, turn, map[string]any{"kind": "error", "error": failureOf(err)})
						return
					}
				}
				continue
			}
		}
		if ctx.Err() != nil {
			r.endTurn(sess, turn, haltedReason(ctx))
			return
		}
	}
}

func (r *Runner) appendAssistantMessage(
	sess *session.Session, turn, step int, route modelconfig.Route,
	completion llm.Completion, content []any, attempt *session.AssistantAttempt, interrupted bool, prefixDigest string,
) (int64, error) {
	source := map[string]any{
		"kind":     "model",
		"provider": route.Provider,
		// The requested identity, not the name the provider echoed back: DSH
		// records the model the request asked for and keeps the reported one in
		// `responseModel` beside it (llm-pi-ai/src/replay.ts). A source that named
		// the provider's spelling of the model was a route no catalog could
		// resolve, so the summarizer fell back to whatever was selected now and
		// summarized someone else's history.
		"model": route.Model,
	}
	if completion.Model != "" && completion.Model != route.Model {
		source["responseModel"] = completion.Model
	}
	if len(completion.Replay) > 0 && !interrupted {
		// Record the prefix this response was produced under, so a later request
		// replays its signed thinking only while that prefix still holds.
		source["replayState"] = withPrefixDigest(completion.Replay, prefixDigest)
	}
	data := map[string]any{
		"turn": turn,
		"step": step,
		"message": map[string]any{
			"id":      session.NewID(),
			"role":    "assistant",
			"content": content,
			"source":  source,
		},
		"stream": attempt.CompactStream(),
	}
	if !emptyUsage(completion.Usage) {
		data["usage"] = completion.Usage
	}
	if interrupted {
		data["interrupted"] = true
	}
	event, err := sess.AppendSurface(session.EventAssistantMessage, data)
	if err != nil {
		return 0, err
	}
	return event.Seq, nil
}

func assistantContent(blocks []llm.ContentBlock, includeTools bool) []any {
	out := make([]any, 0, len(blocks))
	for _, block := range blocks {
		switch block.Type {
		case "text":
			out = append(out, map[string]any{"type": "text", "text": block.Text})
		case "reasoning":
			out = append(out, map[string]any{"type": "reasoning", "text": block.Text})
		case "tool-call":
			if !includeTools {
				continue
			}
			out = append(out, map[string]any{
				"type":      "tool-call",
				"id":        block.ID,
				"name":      block.Name,
				"arguments": block.Arguments,
			})
		}
	}
	return out
}

func visibleContent(blocks []llm.ContentBlock) []any {
	out := make([]any, 0, len(blocks))
	for _, block := range blocks {
		if block.Type != "text" && block.Type != "reasoning" {
			continue
		}
		if strings.TrimSpace(block.Text) == "" {
			continue
		}
		out = append(out, map[string]any{"type": block.Type, "text": block.Text})
	}
	return out
}

func (r *Runner) appendToolCalls(sess *session.Session, turn, step int, blocks []llm.ContentBlock) ([]pendingCall, error) {
	var calls []pendingCall
	for _, block := range blocks {
		if block.Type != "tool-call" {
			continue
		}
		event, err := r.appendToolCall(sess, map[string]any{
			"turn":      turn,
			"step":      step,
			"callId":    block.ID,
			"name":      block.Name,
			"arguments": block.Arguments,
		})
		if err != nil {
			// Return what was already committed: the caller answers those calls
			// instead of leaving them without a result.
			return calls, err
		}
		calls = append(calls, pendingCall{block: block, seq: event.Seq})
	}
	return calls, nil
}

// appendToolCall commits one tool/call row, unless a test injected a failure.
func (r *Runner) appendToolCall(sess *session.Session, data map[string]any) (session.Event, error) {
	if r.appendToolCallEvent != nil {
		return r.appendToolCallEvent(sess, data)
	}
	return sess.Append(session.EventToolCall, data)
}

// runToolCalls runs one step's calls and commits their results in the model's
// order.
//
// A call whose tool declares itself concurrency-safe joins a group of neighbours
// that all declare it; the group runs overlapped and its results commit in the
// order the model wrote them, which is what DSH's batch scheduler does with a
// rolling pool bounded by DEFAULT_MAX_PARALLEL_TOOL_CALLS. A call that must run
// alone is a barrier: no group crosses it, so two writers never overlap.
// It reports whether it stopped because a call was handed to the next process; the
// caller must then leave the step open instead of closing it.
func (r *Runner) runToolCalls(ctx context.Context, sess *session.Session, turn, step int, calls []pendingCall) bool {
	for next := 0; next < len(calls); {
		if !toolRunsConcurrently(calls[next].block.Name) {
			outcome := r.executeTool(ctx, sess, calls[next])
			if outcome.Handoff {
				// A decided handoff: record nothing for this call, and none of the
				// calls after it either. The log keeps the step open, which is what
				// the next process resumes.
				return true
			}
			r.appendToolResult(sess, turn, step, calls[next], outcome)
			next++
			continue
		}
		limit := next
		for limit < len(calls) && toolRunsConcurrently(calls[limit].block.Name) {
			limit++
		}
		group := calls[next:limit]
		outcomes := r.executeOverlapping(ctx, sess, group)
		// A group is all-or-nothing. Every member is concurrency-safe, which DSH
		// restricts to read-only tools, so discarding a finished member costs no
		// side effect: the next process re-runs it safely.
		if handoffIn(outcomes) {
			return true
		}
		for index, outcome := range outcomes {
			r.appendToolResult(sess, turn, step, group[index], outcome)
		}
		next = limit
	}
	return false
}

// handoffIn reports whether any outcome in one group is a handoff.
func handoffIn(outcomes []ToolOutcome) bool {
	for _, outcome := range outcomes {
		if outcome.Handoff {
			return true
		}
	}
	return false
}

// executeOverlapping runs one group of concurrency-safe calls, at most
// toolParallelLimit at a time, and returns their outcomes in the group's order.
func (r *Runner) executeOverlapping(ctx context.Context, sess *session.Session, calls []pendingCall) []ToolOutcome {
	outcomes := make([]ToolOutcome, len(calls))
	slots := make(chan struct{}, toolParallelLimit)
	var wait sync.WaitGroup
	for index, call := range calls {
		wait.Add(1)
		go func(index int, call pendingCall) {
			defer wait.Done()
			// A panic in one tool must not take the process with it: the turn's own
			// recover only covers the goroutine that drives it.
			defer func() {
				if recovered := recover(); recovered != nil {
					outcomes[index] = ToolOutcome{Text: fmt.Sprintf("tool %s panicked: %v", call.block.Name, recovered), IsError: true}
				}
			}()
			slots <- struct{}{}
			defer func() { <-slots }()
			outcomes[index] = r.executeTool(ctx, sess, call)
		}(index, call)
	}
	wait.Wait()
	return outcomes
}

// executeTool runs one call without committing its result.
func (r *Runner) executeTool(ctx context.Context, sess *session.Session, call pendingCall) ToolOutcome {
	if ctx.Err() != nil {
		if errors.Is(context.Cause(ctx), errHandoff) {
			// The shutdown took this call over before it ran. Nothing is recorded:
			// the next process decides from the log that no result exists.
			return ToolOutcome{Handoff: true}
		}
		return ToolOutcome{Text: "cancelled", IsError: true}
	}
	return r.tools.ExecuteOutcome(ctx, ToolInvocation{
		SessionID:  sess.ID(),
		SessionDir: sess.Dir(),
		Cwd:        sess.Cwd(),
		Name:       call.block.Name,
		Arguments:  call.block.Arguments,
		CallID:     call.block.ID,
		RootCallID: call.block.ID,
		Emit: func(eventType string, data any) error {
			_, err := sess.Append(eventType, data)
			return err
		},
		Notify: func(text string) {
			r.notifyCompletion(sess, text)
		},
		Session: sess,
	})
}

// appendToolResult commits one call's outcome as its tool/result event, in the
// order the model wrote the calls.
func (r *Runner) appendToolResult(sess *session.Session, turn, step int, call pendingCall, outcome ToolOutcome) {
	content := toolResultContent(outcome, call.block.ID)
	data := map[string]any{
		"turn": turn,
		"step": step,
		"message": map[string]any{
			"id":         session.NewID(),
			"role":       "tool",
			"toolCallId": call.block.ID,
			"content":    content,
			"source":     map[string]any{"kind": "tool", "callId": call.block.ID},
			"isError":    outcome.IsError,
		},
	}
	if outcome.Meta != nil {
		data["meta"] = outcome.Meta
	}
	if outcome.IsError {
		data["error"] = map[string]any{
			"name":   "ToolError",
			"code":   "TOOL_ERROR",
			"reason": outcome.Text,
		}
	}
	// A successful file call tells the instruction snapshot which directories to
	// probe: a session working at the repository root would otherwise never see a
	// subdirectory's AGENTS.md, however much of that subdirectory it edits.
	if !outcome.IsError {
		r.noteTouchedFile(sess, call.block.Name, call.block.Arguments)
	}
	// The call this answers belongs to the envelope, not to the payload.
	if _, err := sess.AppendWithSource(session.EventToolResult, data, []int64{call.seq}); err != nil {
		r.logf("session %s: append tool result: %v", sess.ID(), err)
		// Deliberately no retry and no rollback: an append that returns an error may
		// still have written some (or all) of the frame, so the outcome is unknown
		// rather than failed. The ask keeps its accepted answer -- it is not offered
		// again -- and a shutdown that cannot see a confirmed result reports itself
		// as failed instead of writing a handoff that would drop the answer.
		return
	}
	// The answer this result records is now on disk, so the question can leave the
	// in-flight table a graceful shutdown waits on.
	r.ConfirmQuestionResult(sess.ID(), call.block.ID)
}

// toolResultContent returns the durable content blocks for one result. A
// single-text result keeps the historical truncation; structured results
// truncate only their text block so image attachments survive intact.
func toolResultContent(outcome ToolOutcome, callID string) []any {
	content := make([]any, 0, len(outcome.Content))
	for _, raw := range outcome.Content {
		block, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		copied := make(map[string]any, len(block))
		for key, value := range block {
			copied[key] = value
		}
		content = append(content, copied)
	}
	if len(content) == 0 {
		return []any{map[string]any{"type": "text", "text": truncateUTF8(outcome.Text, toolOutputLimit)}}
	}
	if len(outcome.Text) > toolOutputLimit {
		outcome.Text = truncateUTF8(outcome.Text, toolOutputLimit)
	}
	for _, raw := range content {
		block := raw.(map[string]any)
		if block["type"] != "text" {
			continue
		}
		if text, ok := block["text"].(string); ok {
			block["text"] = truncateUTF8(text, toolOutputLimit)
		}
		return content
	}
	content = append([]any{map[string]any{"type": "text", "text": outcome.Text}}, content...)
	return content
}

func (r *Runner) settleFailedAttempt(
	ctx context.Context, sess *session.Session, turn, step int, route modelconfig.Route,
	attempt *session.AssistantAttempt, completion llm.Completion, streamErr error,
) {
	visible := visibleContent(completion.Blocks)
	if ctx.Err() != nil {
		settled := false
		if len(visible) > 0 {
			interrupted := completion
			interrupted.Blocks = interruptibleBlocks(completion.Blocks)
			seq, err := r.appendAssistantMessage(sess, turn, step, route, interrupted, visible, attempt, true, "")
			if err == nil {
				attempt.Settle(session.EventAssistantMessage, seq)
				settled = true
			}
		}
		if !settled {
			r.appendAttempt(sess, turn, step, attempt)
			attempt.Abandon()
		}
		r.endStep(sess, turn, step)
		r.endTurn(sess, turn, haltedReason(ctx))
		return
	}
	r.appendAttempt(sess, turn, step, attempt)
	attempt.Abandon()
	r.endStep(sess, turn, step)
	r.endTurn(sess, turn, map[string]any{"kind": "error", "error": failureOf(streamErr)})
}

func (r *Runner) appendAttempt(sess *session.Session, turn, step int, attempt *session.AssistantAttempt) {
	if _, err := sess.Append(session.EventAssistantAttempt, map[string]any{
		"turn":   turn,
		"step":   step,
		"stream": attempt.CompactStream(),
	}); err != nil {
		r.logf("session %s: append failed attempt: %v", sess.ID(), err)
	}
}

func interruptibleBlocks(blocks []llm.ContentBlock) []llm.ContentBlock {
	out := make([]llm.ContentBlock, 0, len(blocks))
	for _, block := range blocks {
		if block.Type != "text" && block.Type != "reasoning" {
			continue
		}
		if strings.TrimSpace(block.Text) == "" {
			continue
		}
		out = append(out, block)
	}
	return out
}

func (r *Runner) finishStepError(sess *session.Session, turn, step int, err error) {
	r.endStep(sess, turn, step)
	r.endTurn(sess, turn, map[string]any{"kind": "error", "error": failureOf(err)})
}

func (r *Runner) endStep(sess *session.Session, turn, step int) {
	if _, err := sess.Append(session.EventStepEnd, map[string]any{"turn": turn, "step": step}); err != nil {
		r.logf("session %s: append step end: %v", sess.ID(), err)
	}
}

func (r *Runner) endTurn(sess *session.Session, turn int, reason map[string]any) {
	// A batch claimed for a step that never opened goes back to the queue before
	// the turn settles its claim; otherwise turn/end would discard it.
	if err := r.returnClaims(sess); err != nil {
		r.logf("session %s: return claims: %v", sess.ID(), err)
	}
	if _, err := sess.Append(session.EventTurnEnd, map[string]any{"turn": turn, "reason": reason}); err != nil {
		r.logf("session %s: append turn end: %v", sess.ID(), err)
	}
}

func abortedReason() map[string]any {
	return map[string]any{"kind": "aborted", "reason": map[string]any{"kind": "user"}}
}

func emptyUsage(usage llm.Usage) bool {
	return usage.InputTokens == 0 && usage.OutputTokens == 0 && usage.CacheReadTokens == 0 &&
		usage.CacheWriteTokens == 0 && usage.TotalTokens == 0 && usage.ReasoningTokens == 0
}

// followupThinkingCap queues `continue(auto)` after a reasoning-only output-cap stop.
//
// The decision is read from the log, not from a live counter: a resumed session
// must not start its streak over, and the log is the only thing that survives a
// restart.
func (r *Runner) followupThinkingCap(ctx context.Context, sess *session.Session) {
	state, err := sess.ThinkingCapState(ctx)
	if err != nil {
		r.logf("session %s: read thinking cap policy: %v", sess.ID(), err)
		return
	}
	if !session.ShouldFollowupThinkingCap(state) {
		return
	}
	// Only when nothing else is waiting: a queued prompt is the person's own next
	// turn, and interleaving an automatic one would reorder their conversation.
	if _, err := sess.AppendSurface(session.EventUserMessage, map[string]any{
		"role": "user",
		"id":   session.NewID(),
		"content": []any{map[string]any{
			"type": "text",
			"text": session.ThinkingCapAutoContinueText,
		}},
		"source": map[string]any{"kind": "thinking-cap-auto-continue"},
	}); err != nil {
		r.logf("session %s: append auto-continue: %v", sess.ID(), err)
		return
	}
	// The current turn is still unwinding here, so the follow-up is queued rather
	// than started: Start refuses a session that is already running, by design.
	r.queueFollowup(sess.ID())
}

// logRequestHeader records the request envelope when it differs from the last one.
//
// Writing it every step would grow the log with records that say the same thing,
// and a reader folding `request/header` would see a change on every step. The
// first write of a session is `initial`; a session that already carries one and
// then changes route or tools gets `change`.
func (r *Runner) logRequestHeader(sess *session.Session, route modelconfig.Route, turn, step int) error {
	config := map[string]any{
		"provider":        route.Provider,
		"model":           route.Model,
		"reasoningEffort": route.ReasoningEffort,
	}
	// The header states the output budget the turn ran under, so a max-tokens
	// turn can be explained from the log instead of guessed at. A catalog with no
	// declared cap records nothing, the way DSH omits an unset default.
	if route.MaxTokens > 0 {
		config["maxTokens"] = route.MaxTokens
	}
	header := map[string]any{
		"config": config,
		"tools":  r.tools.toolsFor(presetIDOf(sess)),
	}
	// Normalize to the shape the log stores before comparing or writing it. An
	// in-memory []llm.ToolDef and the []any a reader decodes are not the same
	// value: comparing them made every step look changed and reported the whole
	// tool list as removed.
	encoded, err := json.Marshal(header)
	if err != nil {
		return err
	}
	var normalized map[string]any
	if err := json.Unmarshal(encoded, &normalized); err != nil {
		return err
	}
	header = normalized
	previous, hasPrevious := indexedLastRequestHeader(sess)
	if hasPrevious && sameRequestHeader(previous, header) {
		return nil
	}
	reason := "change"
	if !hasPrevious {
		reason = "initial"
	}
	if _, err := sess.Append(session.EventRequestHeader, map[string]any{"header": header, "reason": reason}); err != nil {
		return err
	}
	// A changed tool list is also a durable developer message, so a reader can see
	// when the agent gained or lost a tool instead of inferring it from a header
	// diff. DSH writes the same row at request derivation.
	return r.appendToolRegistryChange(sess, previous, header, turn, step)
}

// requestContext is the route and window in force for one request, the row a
// context panel divides occupancy by.
type requestContext struct {
	Provider      string `json:"provider"`
	Model         string `json:"model"`
	ContextWindow int    `json:"contextWindow,omitempty"`
}

// logRequestContext records which model and window the request was made against.
//
// DSH emits the same row (packages/core/agent-loop/src/agent.ts) and appends it
// only when one of these values changed, so a long turn carries one row per
// change instead of one per step. Without it a reader can see usage but has no
// window to divide it by, which is why a session could report token totals and
// still show no context percentage.
func (r *Runner) logRequestContext(sess *session.Session, route modelconfig.Route) error {
	current := requestContext{
		Provider:      route.Provider,
		Model:         route.Model,
		ContextWindow: route.ContextWindow,
	}
	if previous, ok := indexedLastRequestContext(sess); ok && previous == current {
		return nil
	}
	_, err := sess.Append(session.EventRequestContext, current)
	return err
}

// lastRequestContext reads the most recently recorded context row.
func indexedLastRequestHeader(sess *session.Session) (map[string]any, bool) {
	var value map[string]any
	_, found, _ := sess.FindEvent(context.Background(), session.EventRequestHeader, -1, func(event session.Event) bool {
		var ok bool
		value, ok = lastRequestHeader([]session.Event{event})
		return ok
	})
	return value, found
}

func indexedLastRequestContext(sess *session.Session) (requestContext, bool) {
	var value requestContext
	_, found, _ := sess.FindEvent(context.Background(), session.EventRequestContext, -1, func(event session.Event) bool {
		var ok bool
		value, ok = lastRequestContext([]session.Event{event})
		return ok
	})
	return value, found
}

func lastRequestContext(events []session.Event) (requestContext, bool) {
	for index := len(events) - 1; index >= 0; index-- {
		if events[index].Type != session.EventRequestContext {
			continue
		}
		var payload requestContext
		if json.Unmarshal(events[index].Data, &payload) != nil {
			continue
		}
		return payload, true
	}
	return requestContext{}, false
}

// lastRequestHeader reads the most recent recorded envelope.
func lastRequestHeader(events []session.Event) (map[string]any, bool) {
	for index := len(events) - 1; index >= 0; index-- {
		if events[index].Type != session.EventRequestHeader {
			continue
		}
		var payload struct {
			Header map[string]any `json:"header"`
		}
		if json.Unmarshal(events[index].Data, &payload) != nil || payload.Header == nil {
			return nil, false
		}
		return payload.Header, true
	}
	return nil, false
}

// sameRequestHeader reports whether two envelopes would send the same request.
//
// Only the parts a provider can see are compared: the route and the tool names.
// Comparing the whole document would report a change whenever a schema's prose was
// rewritten, which is not something the model's request depends on.
func sameRequestHeader(left, right map[string]any) bool {
	if left == nil || right == nil {
		return false
	}
	leftConfig, _ := left["config"].(map[string]any)
	rightConfig, _ := right["config"].(map[string]any)
	for _, key := range []string{"provider", "model", "reasoningEffort"} {
		if stringField(leftConfig, key) != stringField(rightConfig, key) {
			return false
		}
	}
	return strings.Join(toolNamesOf(left["tools"]), ",") == strings.Join(toolNamesOf(right["tools"]), ",")
}

// stringField reads one string out of a loose map.
func stringField(source map[string]any, key string) string {
	if source == nil {
		return ""
	}
	value, _ := source[key].(string)
	return value
}

// toolNamesOf lists the tool names in a recorded schema list.
func toolNamesOf(tools any) []string {
	list, ok := tools.([]any)
	if !ok {
		return nil
	}
	names := make([]string, 0, len(list))
	for _, entry := range list {
		if record, ok := entry.(map[string]any); ok {
			if name, ok := record["name"].(string); ok {
				names = append(names, name)
			}
		}
	}
	return names
}
