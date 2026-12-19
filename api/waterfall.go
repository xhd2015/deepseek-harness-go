package api

import (
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// A waterfall is a question the host asks the client and waits on.
//
// Plain `emit` frames are one-way: a notification nobody can answer. An approval
// is the opposite — the host is blocked until the page decides — so it needs the
// waterfall shape DSH's protocol defines: a downlink `waterfall` frame carrying an
// `eventId`, and an uplink `$events/result` frame naming that same id. Without the
// uplink an approval would be asked and never answered.

// remoteEventResult is the client's answer to one waterfall delivery.
type remoteEventResult struct {
	ClientID string `json:"clientId"`
	EventID  string `json:"eventId"`
	Outcome  struct {
		Kind  string               `json:"kind"`
		Value json.RawMessage      `json:"value"`
		Error *remoteEventRejection `json:"error"`
	} `json:"outcome"`
}

// remoteEventRejection is how a Client declines one waterfall.
//
// The code is the whole point: a question that timed out locally, a user who closed
// the panel, and a turn that was cancelled all arrive as a rejected waterfall, and
// only the code tells them apart.
type remoteEventRejection struct {
	Name    string `json:"name"`
	Code    string `json:"code"`
	Message string `json:"message"`
}

// waterfallGate carries pending questions between the host and the page.
//
// It keeps the frame as well as the answer channel. The frame is not decoration: a
// page that connects while the question is still open has to be told what it is
// looking at, and the frame is the only thing that names its eventId. Without it a
// client that was not attached at publish time can never answer -- it opens the
// event stream, receives nothing, and has no id to send `$events/result` for. That
// is what made every dsh-go question unanswerable from a later connection, while
// the same session answered normally in DSH, whose gateway re-delivers pending
// events to each new owner stream.
type waterfallGate struct {
	mu      sync.Mutex
	pending map[string]*pendingWaterfall
	nextID  int64
}

// pendingWaterfall is one question the host is still waiting on.
type pendingWaterfall struct {
	// answer receives the client's decision; `$events/result` delivers through it.
	answer chan json.RawMessage
	// frame is the encoded waterfall, replayed to every new subscriber.
	frame []byte
}

// newWaterfallGate builds an empty gate.
func newWaterfallGate() *waterfallGate {
	return &waterfallGate{pending: map[string]*pendingWaterfall{}}
}

// ask registers a question and returns its id and the channel the answer arrives on.
//
// The id is minted here rather than by the caller: it is the correlation token both
// frames carry, and one place to mint it means one place to get wrong.
func (g *waterfallGate) ask() (string, chan json.RawMessage) {
	entry := &pendingWaterfall{answer: make(chan json.RawMessage, 1)}
	g.mu.Lock()
	g.nextID++
	id := fmt.Sprintf("remote-event-%d", g.nextID)
	g.pending[id] = entry
	g.mu.Unlock()
	return id, entry.answer
}

// attach records the frame a registered question was published as.
//
// It is separate from ask because the id has to exist before the frame can carry
// it, and a caller that fails to encode must not leave a frame-less entry behind.
func (g *waterfallGate) attach(eventID string, frame []byte) {
	g.mu.Lock()
	if entry, ok := g.pending[eventID]; ok {
		entry.frame = frame
	}
	g.mu.Unlock()
}

// pendingFrames is the encoded waterfall of every question still waiting, in the
// order they were asked.
//
// A subscriber replays these on connect. Re-delivery is safe because the protocol
// already defines a second decision on one eventId as an idempotent no-op, and
// because each subscriber has its own channel: the same frame can be queued for
// every one of them without any record of who has already seen it.
func (g *waterfallGate) pendingFrames() [][]byte {
	g.mu.Lock()
	defer g.mu.Unlock()
	if len(g.pending) == 0 {
		return nil
	}
	ids := make([]string, 0, len(g.pending))
	for id, entry := range g.pending {
		if len(entry.frame) > 0 {
			ids = append(ids, id)
		}
	}
	sort.Slice(ids, func(i, j int) bool { return waterfallSeq(ids[i]) < waterfallSeq(ids[j]) })
	frames := make([][]byte, 0, len(ids))
	for _, id := range ids {
		frames = append(frames, g.pending[id].frame)
	}
	return frames
}

// waterfallSeq reads the sequence number out of a minted event id, so a replay is
// ordered oldest-first. An unreadable id sorts first rather than failing.
func waterfallSeq(eventID string) int64 {
	suffix := strings.TrimPrefix(eventID, "remote-event-")
	n, err := strconv.ParseInt(suffix, 10, 64)
	if err != nil {
		return 0
	}
	return n
}

// settle delivers one answer, reporting whether the question was still open.
func (g *waterfallGate) settle(eventID string, value json.RawMessage) bool {
	g.mu.Lock()
	entry, ok := g.pending[eventID]
	if ok {
		delete(g.pending, eventID)
	}
	g.mu.Unlock()
	if !ok {
		return false
	}
	entry.answer <- value
	return true
}

// cancel drops a question that will never be answered.
func (g *waterfallGate) cancel(eventID string) {
	g.mu.Lock()
	delete(g.pending, eventID)
	g.mu.Unlock()
}

// requestWaterfall publishes one waterfall frame and waits for the client's answer.
//
// A deployment with no client attached gets no listener, so the frame is published
// to nobody and the wait would never end. That is what the timeout is for: the
// caller fails closed rather than hanging a turn on a page that is not there.
func (s *Service) requestWaterfall(event, agentID string, request map[string]any) (json.RawMessage, bool) {
	if s.events == nil {
		return nil, false
	}
	eventID, answer := s.waterfalls.ask()
	frame, err := encodeValue(map[string]any{
		"type":    "waterfall",
		"event":   event,
		"eventId": eventID,
		"agentId": agentID,
		"request": request,
	})
	if err != nil {
		s.waterfalls.cancel(eventID)
		s.logf("encode waterfall %q: %v", event, err)
		return nil, false
	}
	// Keep the frame before publishing it: a client that connects after this call
	// has to be told what it is answering, and only this frame names the eventId.
	s.waterfalls.attach(eventID, frame)
	s.events.publish(frame)
	window := s.cfg.EventWait
	if window <= 0 {
		window = defaultEventWait
	}
	timer := time.NewTimer(window)
	defer timer.Stop()
	select {
	case value := <-answer:
		return value, true
	case <-timer.C:
		// Nobody answered. Drop the registration so a late reply is rejected
		// instead of settling a question the host has already given up on.
		s.waterfalls.cancel(eventID)
		return nil, false
	}
}

// eventResult answers $events/result: the client's decision on one waterfall.
func (s *Service) eventResult(args json.RawMessage) (any, error) {
	var result remoteEventResult
	if err := decodeEitherShape(args, &result); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if result.EventID == "" {
		return nil, fail(CodeBadRequest, "an eventId is required")
	}
	switch result.Outcome.Kind {
	case "result":
		// A listener that answered. Settling an unknown id means the question was
		// already settled or never existed; reporting success would let a stale page
		// believe it decided something.
		//
		// A question frame settles the ask its call is blocked on, and reports success
		// even when that ask is already gone: DSH's `$events/result` is an idempotent
		// no-op for a settled or superseded delivery, so a client that needs to know
		// what happened must read the projection rather than this reply.
		if s.settleQuestionFrame(result.EventID, result.Outcome.Value) {
			return map[string]any{"ok": true}, nil
		}
		// An approval frame settles the approval the tool call is waiting on, so the
		// decision unblocks the call. The waterfall wait is settled too, for frames
		// that are genuinely answers rather than approvals.
		settledApproval := s.settleApprovalFrame(result.EventID, result.Outcome.Value)
		settledWait := s.waterfalls.settle(result.EventID, result.Outcome.Value)
		if !settledApproval && !settledWait {
			return nil, fail(CodeNotFound, "no waterfall is waiting for "+result.EventID)
		}
		return map[string]any{"ok": true}, nil
	case "next":
		// The listener declined to answer: the host keeps the question open for the
		// next listener rather than treating silence as consent.
		return map[string]any{"ok": true}, nil
	case "rejected":
		// A rejected question is settled by its code: a local countdown expiring keeps
		// the questions answerable, while a cancelled panel or turn ends the ask.
		if s.rejectQuestionFrame(result.EventID, result.Outcome.Error) {
			return map[string]any{"ok": true}, nil
		}
		s.waterfalls.cancel(result.EventID)
		return map[string]any{"ok": true}, nil
	default:
		return nil, fail(CodeBadRequest, "unknown waterfall outcome "+result.Outcome.Kind)
	}
}

// defaultEventWait bounds a waterfall wait when the deployment sets no window.
const defaultEventWait = 5 * time.Minute

// approvalFrames maps a published waterfall frame to the approval it asks about.
//
// The two ids exist for different reasons: the waterfall id correlates the frame
// with its answer, and the approval id names the audit pair on the session. Keeping
// the mapping explicit is what lets a page answer by the id it was given.
type approvalFrames struct {
	mu      sync.Mutex
	byEvent map[string]approvalFrame
}

// approvalFrame is what one published waterfall asks about.
type approvalFrame struct {
	approvalID string
	sessionID  string
}

// newApprovalFrames builds an empty map.
func newApprovalFrames() *approvalFrames {
	return &approvalFrames{byEvent: map[string]approvalFrame{}}
}

// track records which approval one frame asks about.
func (f *approvalFrames) track(eventID, approvalID, sessionID string) {
	f.mu.Lock()
	f.byEvent[eventID] = approvalFrame{approvalID: approvalID, sessionID: sessionID}
	f.mu.Unlock()
}

// take consumes the mapping and reports the approval it named.
func (f *approvalFrames) take(eventID string) (string, bool) {
	f.mu.Lock()
	entry, ok := f.byEvent[eventID]
	if ok {
		delete(f.byEvent, eventID)
	}
	f.mu.Unlock()
	return entry.approvalID, ok
}

// publishWaterfall sends one waterfall frame and reports its id, without waiting.
func (s *Service) publishWaterfall(event, agentID string, request map[string]any) (string, error) {
	if s.events == nil {
		return "", fmt.Errorf("no event stream to publish on")
	}
	eventID, answer := s.waterfalls.ask()
	frame, err := encodeValue(map[string]any{
		"type":    "waterfall",
		"event":   event,
		"eventId": eventID,
		"agentId": agentID,
		"request": request,
	})
	if err != nil {
		s.waterfalls.cancel(eventID)
		return "", err
	}
	// The answer channel is kept so the shared wait can settle; `$events/result`
	// delivers through it.
	_ = answer
	// The frame is kept too, so a client that connects while this question is still
	// open receives it on connect. Without that replay the question is answerable
	// only by whoever happened to be attached at this instant, which is why a
	// dsh-go ask could not be answered from the page that was opened later.
	s.waterfalls.attach(eventID, frame)
	s.events.publish(frame)
	return eventID, nil
}

// withdrawWaterfall tells every connected page that one question is over.
//
// DSH's protocol carries a `cancel` frame for exactly this: a question that was
// delivered and will never be answered. Without it a consumer keeps the card on
// screen and invites a decision that is already recorded.
//
// The gate is released here too, and that half is not bookkeeping. The frame kept
// by `ask`/`attach` is what `pendingFrames` replays to every subscriber that
// connects later, so an entry left behind is a question advertised to every page
// that arrives after it was decided. `WithdrawQuestion` has always released it
// (through `waterfalls.cancel`); `WithdrawApproval` did not, and an approval that
// timed out was replayed for the life of the daemon -- one card per reconnect, all
// of them offering a button whose decision was on disk.
//
// The release happens before the frame is published: `subscribe` queues
// `pendingFrames` before the subscriber becomes visible, so publishing first would
// leave a window in which a connecting client takes the entry this call is about
// to drop.
func (s *Service) withdrawWaterfall(eventID string) {
	if eventID == "" {
		return
	}
	s.waterfalls.cancel(eventID)
	if s.events == nil {
		return
	}
	frame, err := encodeValue(map[string]any{
		"type":    "cancel",
		"eventId": eventID,
	})
	if err != nil {
		s.logf("encode waterfall cancel: %v", err)
		return
	}
	s.events.publish(frame)
}
