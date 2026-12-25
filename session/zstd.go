package session

import "github.com/xhd2015/agent-pro/agent/dsh/sessionformat"

// The Zstandard framing and DSH log codec live in the shared DSH session
// format core (agent-pro/agent/dsh/sessionformat): dsh-go reads and writes the
// same frames the transfer core rewrites. These aliases keep this package on
// that one implementation.

const zstdMagic uint32 = sessionformat.ZstdMagic

var errTornTail = sessionformat.ErrTornTail

type frameRange = sessionformat.FrameRange
type frameEncoder = sessionformat.FrameEncoder
type frameDecoder = sessionformat.FrameDecoder

func newFrameEncoder() (*frameEncoder, error) { return sessionformat.NewFrameEncoder() }
func newFrameDecoder() (*frameDecoder, error) { return sessionformat.NewFrameDecoder() }

func zstdFrames(buf []byte) (frames []frameRange, tornStart int, err error) {
	return sessionformat.ZstdFrames(buf)
}

func decodeLog(raw []byte, compression Compression) ([]byte, error) {
	return sessionformat.DecodeLog(raw, string(compression))
}
