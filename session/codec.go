package session

import (
	"github.com/xhd2015/agent-pro/agent/dsh/sessionformat"
)

// Header, Event, SurfaceOp and their DSH wire forms live in the shared DSH
// session format core (agent-pro/agent/dsh/sessionformat), so every DSH reader
// and writer — dsh-go's store and Node dsh adapters alike — agree on one
// definition. These aliases keep the session package's API unchanged.
type Header = sessionformat.Header
type Event = sessionformat.Event
type SurfaceOp = sessionformat.SurfaceOp

// SplitSurface is the op DSH writes onto ordinary appended surface events.
var SplitSurface = sessionformat.SplitSurface

// DecodeHeader parses and validates one physical header line.
func DecodeHeader(raw []byte) (Header, error) { return sessionformat.DecodeHeader(raw) }

// EncodeHeader marshals one physical header line.
func EncodeHeader(header Header) ([]byte, error) { return sessionformat.EncodeHeader(header) }

// DecodeEvent parses and validates one physical event envelope.
func DecodeEvent(raw []byte, expectedSeq int64) (Event, error) {
	return sessionformat.DecodeEvent(raw, expectedSeq)
}

// SurfaceType reports whether DSH treats this event type as part of the
// model-visible surface.
func SurfaceType(typ string) bool { return sessionformat.SurfaceType(typ) }
