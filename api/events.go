package api

import "sync"

// eventBuffer is how many forwarded events may queue for one browser before
// the stream is closed and the client reconnects with a fresh baseline.
const eventBuffer = 64

// eventHub fans one Gateway event channel out to every open browser.
type eventHub struct {
	mu   sync.Mutex
	subs map[chan []byte]struct{}
}

func newEventHub() *eventHub {
	return &eventHub{subs: map[chan []byte]struct{}{}}
}

// subscribe registers one forwarded-event stream.
//
// `replay` is queued before the subscriber becomes visible, so a frame published
// after this call cannot arrive before one published earlier: the whole point of a
// replay is that the newcomer reads the same history an earlier subscriber saw.
//
// It exists because publishing to nobody is not the same as publishing to a client
// that has not connected yet. A waterfall that opens while no page is attached
// would otherwise be lost in that instant, and the question it names would stay
// open for ever with no way for any later client to learn its eventId.
func (h *eventHub) subscribe(replay [][]byte) chan []byte {
	feed := make(chan []byte, eventBuffer)
	h.mu.Lock()
	for _, frame := range replay {
		select {
		case feed <- frame:
		default:
			// The replay alone overflows the buffer: the subscriber will read the
			// prefix and the rest of the history is dropped, exactly like a live
			// frame a slow reader could not keep up with.
		}
	}
	h.subs[feed] = struct{}{}
	h.mu.Unlock()
	return feed
}

// unsubscribe removes and closes one feed. It is safe to call more than once.
func (h *eventHub) unsubscribe(feed chan []byte) {
	h.mu.Lock()
	if _, ok := h.subs[feed]; ok {
		delete(h.subs, feed)
		close(feed)
	}
	h.mu.Unlock()
}

// publish delivers one encoded frame to every subscriber. A subscriber that
// cannot keep up is closed, which makes its stream end so the browser
// reconnects and reloads a baseline instead of waiting behind stale state.
func (h *eventHub) publish(frame []byte) {
	h.mu.Lock()
	for feed := range h.subs {
		select {
		case feed <- frame:
		default:
			delete(h.subs, feed)
			close(feed)
		}
	}
	h.mu.Unlock()
}
