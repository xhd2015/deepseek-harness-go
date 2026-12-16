package llm

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"sort"
	"unicode/utf8"
)

// RequestBufferLimit bounds retained encoding buffers for one streamed request.
// It does not limit the size of the body sent on the wire.
const RequestBufferLimit = 16 << 20

// MessageSource visits a fixed model context in order. Each invocation starts
// from the beginning. It stops when the visitor returns an error.
type MessageSource func(context.Context, func(Message) error) error

// StreamSource encodes one request directly from source into the HTTP body.
// system is the joined system and developer text for Anthropic's separate field.
func (c *Client) StreamSource(ctx context.Context, req Request, system string, source MessageSource, emit func(Chunk) error) (Completion, error) {
	if req.Model == "" {
		req.Model = c.cfg.Model
	}
	switch c.cfg.Protocol {
	case ProtocolOpenAIChat, ProtocolAnthropicMessages, ProtocolOpenAIResponses:
	default:
		return Completion{}, &Failure{Code: "INVALID_REQUEST", Message: "unknown protocol: " + c.cfg.Protocol}
	}

	reader, writer := io.Pipe()
	produceCtx, cancel := context.WithCancel(ctx)
	produced := make(chan error, 1)
	go func() {
		err := writeRequest(produceCtx, writer, c.cfg.Protocol, req, system, source)
		writer.CloseWithError(err)
		produced <- err
	}()
	result, err := c.consumeStream(ctx, req, reader, emit)
	cancel()
	reader.Close()
	if writeErr := <-produced; writeErr != nil &&
		(err == nil || !errors.Is(writeErr, io.ErrClosedPipe) && !errors.Is(writeErr, context.Canceled)) {
		return result, writeErr
	}
	return result, err
}

type streamImage struct {
	data   []byte
	prefix string
}

func streamDataURL(image Image) any {
	return streamImage{data: image.Data, prefix: "data:" + image.MediaType + ";base64,"}
}

// requestJSON writes JSON fragments straight into a small buffered pipe. Large
// strings and base64 fields are encoded in chunks.
type requestJSON struct {
	*bufio.Writer
	err error
}

func (w *requestJSON) text(value string) {
	if w.err == nil {
		_, w.err = w.WriteString(value)
	}
}

func (w *requestJSON) stringPart(value string) {
	const chunk = 16 << 10
	for len(value) > 0 && w.err == nil {
		end := min(len(value), chunk)
		for end < len(value) && !utf8.RuneStart(value[end]) {
			end--
			if end == 0 {
				end = min(len(value), chunk)
				break
			}
		}
		encoded, err := json.Marshal(value[:end])
		if err != nil {
			w.err = err
			return
		}
		_, w.err = w.Write(encoded[1 : len(encoded)-1])
		value = value[end:]
	}
}

func (w *requestJSON) value(value any) {
	if w.err != nil {
		return
	}
	switch v := value.(type) {
	case string:
		w.text(`"`)
		w.stringPart(v)
		w.text(`"`)
	case streamImage:
		w.text(`"`)
		w.stringPart(v.prefix)
		if w.err == nil {
			encoder := base64.NewEncoder(base64.StdEncoding, w.Writer)
			_, w.err = encoder.Write(v.data)
			if err := encoder.Close(); w.err == nil {
				w.err = err
			}
		}
		w.text(`"`)
	case map[string]any:
		w.text("{")
		w.fields(v)
		w.text("}")
	case []any:
		w.text("[")
		for i, item := range v {
			if i != 0 {
				w.text(",")
			}
			w.value(item)
		}
		w.text("]")
	default:
		encoded, err := json.Marshal(v)
		if err != nil {
			w.err = err
			return
		}
		_, w.err = w.Write(encoded)
	}
}

func (w *requestJSON) fields(fields map[string]any) {
	keys := make([]string, 0, len(fields))
	for key := range fields {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	for i, key := range keys {
		if i != 0 {
			w.text(",")
		}
		w.value(key)
		w.text(":")
		w.value(fields[key])
	}
}

func writeRequest(ctx context.Context, body io.Writer, protocol string, req Request, system string, source MessageSource) error {
	w := &requestJSON{Writer: bufio.NewWriterSize(body, 32<<10)}
	var fields map[string]any
	key := "messages"
	switch protocol {
	case ProtocolAnthropicMessages:
		fields = anthropicRequestFields(req, system)
	case ProtocolOpenAIResponses:
		key = "input"
		fields = responsesRequestFields(req)
	default:
		fields = chatRequestFields(req)
	}
	w.text("{")
	w.fields(fields)
	w.text(",")
	w.value(key)
	w.text(":[")
	first := true
	next := func() {
		if !first {
			w.text(",")
		}
		first = false
	}
	entry := func(item any) {
		next()
		w.value(item)
	}

	var anthropicToolRound bool
	var chatImages []Image
	var chatImageBytes int
	endToolRound := func() {
		if anthropicToolRound {
			w.text("]}")
			anthropicToolRound = false
		}
		if len(chatImages) > 0 {
			entry(map[string]any{"role": "user", "content": openAIToolContentUsing(Message{
				Content: "Attached image(s) from tool result:", Images: chatImages,
			}, streamDataURL)})
			chatImages = nil
			chatImageBytes = 0
		}
	}

	err := source(ctx, func(message Message) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if message.Role != "tool" {
			endToolRound()
		}
		// Anthropic collects these roles in the already supplied system field.
		if protocol == ProtocolAnthropicMessages && (message.Role == "system" || message.Role == "developer") {
			return w.err
		}
		switch protocol {
		case ProtocolOpenAIResponses:
			for _, item := range responsesInput(message, streamDataURL) {
				entry(item)
			}
		case ProtocolAnthropicMessages:
			switch {
			case message.Role == "tool":
				if anthropicToolRound {
					w.text(",")
				} else {
					next()
					w.text(`{"role":"user","content":[`)
					anthropicToolRound = true
				}
				w.value(map[string]any{"type": "tool_result", "tool_use_id": message.ToolCallID,
					"is_error": message.IsError, "content": anthropicToolContentUsing(message, func(image Image) any {
						return streamImage{data: image.Data}
					})})
			case message.Role != "assistant" && len(message.Images) > 0:
				entry(map[string]any{"role": "user", "content": anthropicToolContentUsing(message, func(image Image) any {
					return streamImage{data: image.Data}
				})})
			default:
				_, items := anthropicMessages([]Message{message})
				for _, item := range items {
					entry(item)
				}
			}
		default:
			switch {
			case message.Role == "tool":
				entry(map[string]any{"role": "tool", "tool_call_id": message.ToolCallID, "content": openAIToolText(message)})
				for _, image := range message.Images {
					chatImageBytes += len(image.Data) + len(image.MediaType) + len(image.Name) + 128
					if chatImageBytes > RequestBufferLimit {
						return &Failure{Code: "REQUEST_BUFFER_LIMIT", Message: "tool-round images exceed the streaming request buffer"}
					}
					chatImages = append(chatImages, image)
				}
			case message.Role != "assistant" && len(message.Images) > 0:
				role := message.Role
				if role == "developer" {
					role = "system"
				}
				entry(map[string]any{"role": role, "content": openAIToolContentUsing(message, streamDataURL)})
			default:
				for _, item := range openAIMessages([]Message{message}) {
					entry(item)
				}
			}
		}
		return w.err
	})
	if err != nil {
		return err
	}
	endToolRound()
	w.text("]}")
	if w.err != nil {
		return w.err
	}
	return w.Flush()
}
