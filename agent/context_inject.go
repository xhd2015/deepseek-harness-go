package agent

// Context injection is the pipeline DSH runs as its `agent/pre-step` waterfall.
//
// DSH models injection as a waterfall: every plugin registers a listener, each
// one delegates with `next()` and then appends its own sourced user message, so
// the admitted batch is the claimed input followed by every producer's message
// in reverse nesting order (packages/core/agent/src/runtime-types.ts:510,
// packages/core/agent-loop/src/agent.ts:555). This backend has no plugin
// registry, so the same final order is written down once, as a list, instead of
// being reconstructed from registration order.
//
// The order is the observable contract, not an implementation detail: a reader
// compares the `source.kind` sequence of `user/message` events against a
// recorded DSH session, and a producer that lands one position early changes
// what the model reads.

import (
	"encoding/json"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// injectInput is what one producer may read while preparing a step.
type injectInput struct {
	sess *session.Session
	// turn and step are the positions the messages will carry.
	turn int64
	step int64
	// route is the selection this step will send, already resolved.
	route modelconfig.Route
	// previousHeader is the request envelope the session carried before this
	// step, or nil when nothing was sent yet. It is captured before this step
	// writes its own header, because a producer that reports a change has to
	// compare against what the model saw, not against what is being sent now.
	previousHeader map[string]any
	// stepStartSeq is the seq of this step's step/start event. A producer that
	// measures from "the preceding model-visible message" must stop there: the
	// messages this step sends are already committed, and DSH measures from what
	// the model saw before them.
	stepStartSeq int64
}

// injected is one durable user-role message a producer adds to the batch.
type injected struct {
	text   string
	source map[string]any
}

// contextInjector produces the messages one step adds. A producer keeps no
// in-memory state: everything it needs to decide whether to send is either in
// the session log or in the runner's configuration, so a resumed process
// reaches the same decision.
//
// Most producers send at most one message; the ones that mirror a per-item
// listener (a user-invoked skill, one message each) send several.
type contextInjector interface {
	name() string
	produce(in injectInput) ([]injected, error)
}

// one wraps a single message for the pipeline.
func one(message injected, ok bool) []injected {
	if !ok {
		return nil
	}
	return []injected{message}
}

// contextInjectors is the ordered pipeline.
//
// The positions are DSH's final order for the composition this backend mirrors
// (its `standard` agent preset): workspace instructions, then the model-switch
// notice, then the runtime snapshot, then the skill catalog, then the clock.
// A producer that is not mounted for this deployment still holds its position,
// so mounting it later cannot reorder the others.
func (r *Runner) contextInjectors() []contextInjector {
	producers := []contextInjector{
		instructionsInjector{runner: r},
		modelSelectionInjector{runner: r},
		runtimeContextInjector{runner: r},
		skillCatalogInjector{runner: r},
		skillInvocationInjector{runner: r},
		timeContextInjector{runner: r},
	}
	return producers
}

// injectContext runs the pipeline and commits every produced message in order.
//
// One producer failing fails the step: a half-injected batch would send a
// request that disagrees with the log, which is the one thing this path exists
// to prevent.
func (r *Runner) injectContext(in injectInput) error {
	for _, producer := range r.contextInjectors() {
		messages, err := producer.produce(in)
		if err != nil {
			return err
		}
		for _, message := range messages {
			if err := appendInjected(in.sess, message); err != nil {
				return err
			}
		}
	}
	return nil
}

// appendInjected records one producer's message as an ordinary user message.
func appendInjected(sess *session.Session, message injected) error {
	_, err := sess.AppendSurface(session.EventUserMessage, map[string]any{
		"role":    "user",
		"id":      session.NewID(),
		"content": []any{map[string]any{"type": "text", "text": message.text}},
		"source":  message.source,
	})
	return err
}

// retainedState is DSH's three-state projection of the newest message one
// producer committed (packages/core/agent-loop/src/runtime-context.ts:37):
//
//	!found            the session never recorded one
//	found && !onSurface   one exists but a later replacement shadowed it
//	found && onSurface    it is still the value in force
//
// The middle state is why a producer resends content that did not change: after
// compaction the earlier message is still in the log but no longer in the
// model's history, so the facts it carried are gone from the request.
type retainedState struct {
	event session.Event
	// found reports whether the session ever recorded such a message.
	found bool
	// onSurface reports whether that message is still a surface node.
	onSurface bool
}

// newestOnSurface finds the newest user message a producer committed and whether
// it is still on the surface.
//
// Session.Surface() already folds every replacement op, so membership there is
// the same answer DSH gets from isReplacementSurfaceEvent plus the event's
// source list, without re-reading either.
func newestOnSurface(sess *session.Session, kind string) retainedState {
	return newestOnSurfaceWhere(sess, kind, nil)
}

// newestOnSurfaceWhere is newestOnSurface with a source filter, for a producer
// that must skip a record it cannot read rather than treat it as the newest.
func newestOnSurfaceWhere(sess *session.Session, kind string, accept func(map[string]any) bool) retainedState {
	if sess == nil {
		return retainedState{}
	}
	events := sess.Events()
	var newest *session.Event
	for index := len(events) - 1; index >= 0; index-- {
		if events[index].Type != session.EventUserMessage {
			continue
		}
		if sourceKindOf(events[index]) != kind {
			continue
		}
		if accept != nil && !accept(storedSourceOf(events[index])) {
			continue
		}
		newest = &events[index]
		break
	}
	if newest == nil {
		return retainedState{}
	}
	state := retainedState{event: *newest, found: true}
	for _, event := range sess.Surface() {
		if event.Seq == newest.Seq {
			state.onSurface = true
			break
		}
	}
	return state
}

// sourceKindOf reads the `source.kind` a durable message carries.
func sourceKindOf(event session.Event) string {
	var stored struct {
		Source struct {
			Kind string `json:"kind"`
		} `json:"source"`
	}
	if json.Unmarshal(event.Data, &stored) != nil {
		return ""
	}
	return stored.Source.Kind
}

// storedSourceOf reads a durable message's source object.
func storedSourceOf(event session.Event) map[string]any {
	var stored struct {
		Source map[string]any `json:"source"`
	}
	if json.Unmarshal(event.Data, &stored) != nil {
		return nil
	}
	return stored.Source
}
