package session

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"reflect"

	"github.com/klauspost/compress/zstd"
	logreader "github.com/xhd2015/agent-pro/agent/dsh/sessions"
)

const defaultSessionBytes = 32 << 20

var ErrReadBudget = errors.New("session read exceeds its memory budget")

// artifactReader lets the incremental bus index the log without retaining payloads.
type artifactReader struct {
	artifact artifact
	budget   int
}

func (r artifactReader) StatLog(string) (logreader.LogRef, error) {
	info, err := os.Stat(r.artifact.path)
	if err != nil {
		return logreader.LogRef{}, err
	}
	return r.ref(info), nil
}

func (r artifactReader) ref(info fs.FileInfo) logreader.LogRef {
	return logreader.LogRef{
		Path: r.artifact.path, Encoding: string(r.artifact.compression),
		FormatVersion: r.artifact.version, Size: info.Size(),
		ModTimeUnixNano: info.ModTime().UnixNano(), Identity: fileIdentity(info),
	}
}

// The fields differ between Unix and Windows. Only use fields that survive an
// append, so replacing a file cannot be mistaken for its ordinary growth.
func fileIdentity(info fs.FileInfo) string {
	value := reflect.Indirect(reflect.ValueOf(info.Sys()))
	if value.Kind() != reflect.Struct {
		return ""
	}
	dev, ino := value.FieldByName("Dev"), value.FieldByName("Ino")
	if dev.IsValid() && ino.IsValid() && dev.CanInterface() && ino.CanInterface() {
		return fmt.Sprintf("%v:%v", dev.Interface(), ino.Interface())
	}
	created := value.FieldByName("CreationTime")
	if created.IsValid() && created.CanInterface() {
		return fmt.Sprint(created.Interface())
	}
	return ""
}

func (r artifactReader) ReadLog(_ string, opts logreader.ReadLogOptions) (logreader.LogBatch, error) {
	file, err := os.Open(r.artifact.path)
	if err != nil {
		return logreader.LogBatch{}, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return logreader.LogBatch{}, err
	}
	ref := r.ref(info)
	batch := logreader.LogBatch{Ref: ref, Next: opts.From}
	if opts.From > ref.Size {
		batch.Rewound = true
		return batch, nil
	}
	if opts.From == ref.Size {
		batch.Done = true
		return batch, nil
	}
	if r.artifact.compression == CompressionNone {
		err = r.readPlain(file, opts, &batch)
	} else {
		err = r.readFrames(file, opts, &batch)
	}
	batch.Done = !batch.Torn && batch.Next == ref.Size
	batch.More = !batch.Torn && !batch.Done
	return batch, err
}

func (r artifactReader) readPlain(file *os.File, opts logreader.ReadLogOptions, batch *logreader.LogBatch) error {
	in := bufio.NewReaderSize(io.NewSectionReader(file, opts.From, batch.Ref.Size-opts.From), 32<<10)
	for len(batch.Events) < opts.MaxEvents {
		line, err := readLogLine(in, r.budget/4)
		if err == io.EOF {
			batch.Torn = len(line) != 0
			break
		}
		if err != nil {
			return fmt.Errorf("session: read row at %d: %w", batch.Next, err)
		}
		offset := batch.Next
		batch.Next += int64(len(line))
		if offset == 0 || len(line) == 1 {
			continue
		}
		event, err := indexEnvelope(line)
		if err != nil {
			return fmt.Errorf("session: row at byte %d: %w", offset, err)
		}
		event.Offset, event.Length = offset, int64(len(line))
		batch.Events = append(batch.Events, event)
		if batch.Next-opts.From >= opts.Window {
			break
		}
	}
	return nil
}

func (r artifactReader) readFrames(file *os.File, opts logreader.ReadLogOptions, batch *logreader.LogBatch) error {
	for batch.Next < batch.Ref.Size && len(batch.Events) < opts.MaxEvents {
		start := batch.Next
		end, err := completeFrameEnd(file, start, batch.Ref.Size)
		if err == io.ErrUnexpectedEOF {
			batch.Torn = true
			return nil
		}
		if err != nil {
			return err
		}
		reader, err := r.frameReader(file, start, end)
		if err != nil {
			return err
		}
		if err := r.indexFrame(reader, start, end, batch); err != nil {
			reader.Close()
			return err
		}
		reader.Close()
		batch.Next = end
		if batch.Next-opts.From >= opts.Window {
			break
		}
	}
	return nil
}

func (r artifactReader) frameReader(file *os.File, start, end int64) (*zstd.Decoder, error) {
	return zstd.NewReader(io.NewSectionReader(file, start, end-start),
		zstd.WithDecoderConcurrency(1), zstd.WithDecoderMaxWindow(uint64(r.budget/4)),
		zstd.WithDecoderLowmem(true))
}

func (r artifactReader) indexFrame(reader io.Reader, start, end int64, batch *logreader.LogBatch) error {
	in := bufio.NewReaderSize(reader, 32<<10)
	for ordinal := 0; ; ordinal++ {
		line, err := readLogLine(in, r.budget/4)
		if err == io.EOF {
			if len(line) != 0 {
				return fmt.Errorf("session: incomplete row in complete frame at byte %d", start)
			}
			return nil
		}
		if err != nil {
			return fmt.Errorf("session: decode frame at byte %d: %w", start, err)
		}
		if start == 0 && ordinal == 0 || len(line) == 1 {
			continue
		}
		if len(batch.Events) >= r.budget/512 {
			return fmt.Errorf("session: frame at byte %d has too many event locations: %w", start, ErrReadBudget)
		}
		event, err := indexEnvelope(line)
		if err != nil {
			return err
		}
		event.Offset, event.FrameEnd, event.Line, event.Length = start, end, ordinal, int64(len(line))
		batch.Events = append(batch.Events, event)
	}
}

// readLogLine returns a newline-terminated row. Any returned slice is valid
// until the next read. The fallback buffer is bounded for oversized rows.
func readLogLine(in *bufio.Reader, max int) ([]byte, error) {
	part, err := in.ReadSlice('\n')
	if len(part) > max {
		return nil, ErrReadBudget
	}
	if err != bufio.ErrBufferFull {
		return part, err
	}
	line := bytes.NewBuffer(make([]byte, 0, min(max, len(part)*2)))
	line.Write(part)
	for err == bufio.ErrBufferFull {
		part, err = in.ReadSlice('\n')
		if line.Len()+len(part) > max {
			return nil, ErrReadBudget
		}
		line.Write(part)
	}
	return line.Bytes(), err
}

type dataPresence bool

func (d *dataPresence) UnmarshalJSON([]byte) error {
	*d = true
	return nil
}

func indexEnvelope(raw []byte) (logreader.LogEvent, error) {
	var row struct {
		Seq             *int64          `json:"seq"`
		Type            string          `json:"type"`
		Time            int64           `json:"time"`
		Data            dataPresence    `json:"data"`
		SurfaceOp       json.RawMessage `json:"surfaceOp"`
		SourceEventSeqs dataPresence    `json:"sourceEventSeqs"`
		Ignorable       bool            `json:"ignorable"`
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&row); err != nil {
		return logreader.LogEvent{}, err
	}
	if err := decoder.Decode(new(json.RawMessage)); err != io.EOF {
		return logreader.LogEvent{}, fmt.Errorf("session: extra data after event")
	}
	if row.Seq == nil || *row.Seq < 0 || row.Type == "" || !row.Data {
		return logreader.LogEvent{}, fmt.Errorf("session: invalid event envelope")
	}
	return logreader.LogEvent{Seq: *row.Seq, Type: row.Type, Time: row.Time, SurfaceOp: row.SurfaceOp}, nil
}

// completeFrameEnd walks headers and skips compressed blocks without allocating
// space for the frame. Its caller streams decompression through a section reader.
func completeFrameEnd(file io.ReaderAt, start, size int64) (int64, error) {
	var prefix [5]byte
	if size-start < int64(len(prefix)) {
		return 0, io.ErrUnexpectedEOF
	}
	if _, err := file.ReadAt(prefix[:], start); err != nil {
		return 0, err
	}
	descriptor := prefix[4]
	if binary.LittleEndian.Uint32(prefix[:4]) != zstdMagic || descriptor&0x18 != 0 {
		return 0, fmt.Errorf("session: invalid Zstandard header at byte %d", start)
	}
	offset := start + 5
	dictionarySize := descriptor & 3
	if dictionarySize == 3 {
		dictionarySize = 4
	}
	offset += int64(dictionarySize)
	single := descriptor&0x20 != 0
	if !single {
		offset++
	}
	if flag := descriptor >> 6; flag != 0 {
		offset += 1 << flag
	} else if single {
		offset++
	}
	for {
		if size-offset < 3 {
			return 0, io.ErrUnexpectedEOF
		}
		var header [3]byte
		if _, err := file.ReadAt(header[:], offset); err != nil {
			return 0, err
		}
		block := uint32(header[0]) | uint32(header[1])<<8 | uint32(header[2])<<16
		offset += 3
		switch (block >> 1) & 3 {
		case 1:
			offset++
		case 3:
			return 0, fmt.Errorf("session: invalid Zstandard block at byte %d", offset-3)
		default:
			offset += int64(block >> 3)
		}
		if block&1 != 0 {
			break
		}
	}
	if descriptor&4 != 0 {
		offset += 4
	}
	if offset > size {
		return 0, io.ErrUnexpectedEOF
	}
	return offset, nil
}

func (r artifactReader) header() (Header, error) {
	file, err := os.Open(r.artifact.path)
	if err != nil {
		return Header{}, err
	}
	defer file.Close()
	var reader io.Reader = file
	if r.artifact.compression == CompressionZstd {
		info, err := file.Stat()
		if err != nil {
			return Header{}, err
		}
		end, err := completeFrameEnd(file, 0, info.Size())
		if err != nil {
			return Header{}, err
		}
		frame, err := r.frameReader(file, 0, end)
		if err != nil {
			return Header{}, err
		}
		defer frame.Close()
		reader = frame
	}
	line, err := readLogLine(bufio.NewReaderSize(reader, 32<<10), r.budget/4)
	if err != nil {
		return Header{}, err
	}
	return DecodeHeader(line)
}

// rewriteCompressedHeader re-encodes the first frame, including any legacy
// seed rows there, and copies the subsequent frames byte-for-byte.
func rewriteCompressedHeader(source *os.File, target io.Writer, header []byte) error {
	info, err := source.Stat()
	if err != nil {
		return err
	}
	end, err := completeFrameEnd(source, 0, info.Size())
	if err != nil {
		return err
	}
	reader, err := (artifactReader{budget: defaultSessionBytes}).frameReader(source, 0, end)
	if err != nil {
		return err
	}
	defer reader.Close()
	plain := bufio.NewReaderSize(reader, 32<<10)
	if _, err := readLogLine(plain, headerMaxBytes); err != nil {
		return err
	}
	encoder, err := zstd.NewWriter(target, zstd.WithEncoderConcurrency(1), zstd.WithEncoderCRC(true))
	if err != nil {
		return err
	}
	if _, err := encoder.Write(header); err != nil {
		_ = encoder.Close()
		return err
	}
	if _, err := io.Copy(encoder, plain); err != nil {
		_ = encoder.Close()
		return err
	}
	if err := encoder.Close(); err != nil {
		return err
	}
	_, err = io.Copy(target, io.NewSectionReader(source, end, info.Size()-end))
	return err
}
