package session

import "github.com/xhd2015/agent-pro/agent/sessiontransfer"

// The Zstandard framing and DSH log codec live in the shared DSH transfer core
// (agent-pro/agent/sessiontransfer): dsh-go reads and writes the same frames the
// transfer core rewrites. These aliases keep this package on that one
// implementation.

const zstdMagic uint32 = sessiontransfer.ZstdMagic

var errTornTail = sessiontransfer.ErrTornTail

type frameRange = sessiontransfer.FrameRange
type frameEncoder = sessiontransfer.FrameEncoder
type frameDecoder = sessiontransfer.FrameDecoder

func newFrameEncoder() (*frameEncoder, error) { return sessiontransfer.NewFrameEncoder() }
func newFrameDecoder() (*frameDecoder, error) { return sessiontransfer.NewFrameDecoder() }

func zstdFrames(buf []byte) (frames []frameRange, tornStart int, err error) {
	return sessiontransfer.ZstdFrames(buf)
}

func decodeLog(raw []byte, compression Compression) ([]byte, error) {
	return sessiontransfer.DecodeLog(raw, string(compression))
}
