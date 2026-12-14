package agent

import (
	"encoding/base64"
	"encoding/json"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/session"
)

type transcriptBlock struct {
	Type      string `json:"type"`
	Text      string `json:"text"`
	ID        string `json:"id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	// MediaType and Data are the INLINE form: what a caller sent before the bytes
	// were stored. A log written by this backend keeps Attachment below instead,
	// but an older event, or one written by a caller that stored nothing, carries
	// these, and dropping them here silently loses the image.
	MediaType  string         `json:"mediaType"`
	Data       string         `json:"data"`
	Attachment *attachmentRef `json:"attachment"`
}

// attachmentRef is the durable form: the bytes live in the content-addressed
// store and the log holds only this reference.
type attachmentRef struct {
	AttachmentID string `json:"attachmentId"`
	MediaType    string `json:"mediaType"`
	Name         string `json:"name"`
}

type transcriptSource struct {
	Kind        string          `json:"kind"`
	Provider    string          `json:"provider"`
	Model       string          `json:"model"`
	ReplayState json.RawMessage `json:"replayState"`
	CallID      string          `json:"callId"`
}

type transcriptMessage struct {
	ID         string            `json:"id"`
	Role       string            `json:"role"`
	Content    []transcriptBlock `json:"content"`
	Source     transcriptSource  `json:"source"`
	ToolCallID string            `json:"toolCallId"`
	IsError    bool              `json:"isError"`
}

// history rebuilds the model-facing conversation from durable surface events.
// message/edit records are folded before the model sees the transcript, so an
// edit changes what the agent reads without changing any message's identity.
func (r *Runner) history(sess *session.Session) []llm.Message {
	messages, _ := r.buildHistory(sess, session.SeqRange{})
	return limitHistory(messages, r.cfg.HistoryLimit)
}

// buildHistory is history() without the output cap, optionally restricted to one
// seq span, and it reports where each message came from.
//
// A summarization call has to replay exactly what the request sent — the same
// per-event projection, the same edits, the same signatures — or its prompt stops
// being a prefix of the conversation and the provider's cache misses every time.
// Writing a second projection for it is how dsh-go once dropped tool calls,
// images and message edits from every checkpoint, so both callers share this one:
// `history()` adds the cap, the summarizer adds the instruction.
//
// A zero span means the whole surface. The sources are the surface seqs the
// request is derived from, in order, with -1 standing for the system head; they
// are what lets a caller select a prefix without guessing at message counts.
func (r *Runner) buildHistory(sess *session.Session, span session.SeqRange) ([]llm.Message, []int64) {
	messages := []llm.Message{{Role: "system", Content: r.systemPromptFor(sess)}}
	offloaded := offloadedImageIndexes(sess)
	sources := []int64{-1}
	// The surface, not the raw log. Compaction replaces a span by recording a
	// summary and the range it stands for; reading every event would hand the model
	// the history the compaction exists to remove, which is why a session could
	// "compact successfully" and still exceed the window on the next request.
	for _, event := range sess.Surface() {
		if span.End > 0 && (event.Seq < span.Start || event.Seq > span.End) {
			continue
		}
		switch event.Type {
		case session.EventCompactionSummary:
			// The replacement text stands in for the span it shadowed. Without this
			// the model would see a gap where its own earlier work used to be.
			var stored struct {
				Summary []struct {
					Text string `json:"text"`
				} `json:"summary"`
			}
			if err := json.Unmarshal(event.Data, &stored); err != nil {
				continue
			}
			var text strings.Builder
			for _, block := range stored.Summary {
				if block.Text == "" {
					continue
				}
				text.WriteString(block.Text)
				text.WriteString("\n")
			}
			if strings.TrimSpace(text.String()) == "" {
				continue
			}
			messages = append(messages, llm.Message{
				Role:    "system",
				Content: "Earlier conversation, compacted:\n\n" + strings.TrimSpace(text.String()),
			})
			sources = append(sources, event.Seq)
		case session.EventUserMessage:
			var stored transcriptMessage
			if err := json.Unmarshal(event.Data, &stored); err != nil {
				continue
			}
			var text strings.Builder
			for _, block := range stored.Content {
				if block.Type != "text" {
					continue
				}
				if text.Len() > 0 {
					text.WriteString("\n\n")
				}
				text.WriteString(block.Text)
			}
			// The images a user sent are part of the turn, not decoration. The
			// history is rebuilt from these events for EVERY request, so a user
			// row that dropped them would make the model blind to the screenshot on
			// the very first turn -- not only after a second message arrives.
			images, notes := splitOffloadedImages(r.userImages(stored.Content), offloaded[event.Seq])
			if len(notes) > 0 {
				// The placeholder is part of the message, so the model learns why an
				// image it was told about is not there any more.
				content := strings.Join(append([]string{text.String()}, notes...), "\n\n")
				text.Reset()
				text.WriteString(strings.TrimSpace(content))
			}
			messages = append(messages, llm.Message{
				Role:    "user",
				Content: text.String(),
				Images:  images,
			})
			sources = append(sources, event.Seq)
		case session.EventAssistantMessage:
			var stored struct {
				Message transcriptMessage `json:"message"`
			}
			if err := json.Unmarshal(event.Data, &stored); err != nil {
				continue
			}
			message := llm.Message{
				Role:    "assistant",
				Content: assistantText(stored.Message.Content),
				Blocks:  transcriptBlocks(stored.Message.Content),
				Replay:  stored.Message.Source.ReplayState,
			}
			// The digest the response was produced under decides whether its
			// signed thinking may be replayed (agent/prefix_binding.go).
			var replay struct {
				Response struct {
					PrefixDigest string `json:"prefixDigest"`
				} `json:"response"`
			}
			if json.Unmarshal(stored.Message.Source.ReplayState, &replay) == nil {
				message.PrefixDigest = replay.Response.PrefixDigest
			}
			restoreSignatures(&message)
			messages = append(messages, message)
			sources = append(sources, event.Seq)
		case session.EventToolResult:
			var stored struct {
				Message transcriptMessage `json:"message"`
			}
			if err := json.Unmarshal(event.Data, &stored); err != nil {
				continue
			}
			callID := stored.Message.ToolCallID
			if callID == "" {
				callID = stored.Message.Source.CallID
			}
			messages = append(messages, llm.Message{
				Role:       "tool",
				Content:    assistantText(stored.Message.Content),
				Images:     r.toolImages(stored.Message.Content),
				ToolCallID: callID,
				IsError:    stored.Message.IsError,
			})
			sources = append(sources, event.Seq)
		}
	}
	messages = applyMessageEdits(messages, sources, sess.Events())
	messages, _ = r.bindThinkingToPrefix(sess, messages)
	return messages, sources
}

// applyMessageEdits applies every committed message/edit record. A target that
// is no longer a current node is skipped: a later compaction can shadow the
// node an older edit names, and refusing would make a valid log unreadable.
func applyMessageEdits(messages []llm.Message, sources []int64, events []session.Event) []llm.Message {
	type edit struct {
		Seq     int64  `json:"seq"`
		Text    string `json:"text"`
		Deleted bool   `json:"deleted"`
	}
	deleted := map[int]bool{}
	for _, event := range events {
		if event.Type != session.EventMessageEdit {
			continue
		}
		var data struct {
			Edits []edit `json:"edits"`
		}
		if err := json.Unmarshal(event.Data, &data); err != nil {
			continue
		}
		for _, change := range data.Edits {
			index := -1
			for position, seq := range sources {
				if seq == change.Seq {
					index = position
					break
				}
			}
			if index < 0 || index == 0 {
				continue
			}
			if change.Deleted {
				deleted[index] = true
				continue
			}
			messages[index].Content = change.Text
			messages[index].Blocks = nil
			messages[index].Images = nil
		}
	}
	if len(deleted) == 0 {
		return messages
	}
	out := make([]llm.Message, 0, len(messages)-len(deleted))
	for index, message := range messages {
		if deleted[index] {
			continue
		}
		out = append(out, message)
	}
	return out
}

// toolImages reloads inline image blocks referenced by a stored tool result.
// A missing attachment is skipped rather than failing the whole history.
// userImages resolves the images one user turn carried.
//
// Two forms are read: the durable attachment reference this backend writes, and
// whatever an older log holds. An unreadable attachment is skipped rather than
// failing the turn -- a pruned object must not make an entire conversation
// unusable.
func (r *Runner) userImages(blocks []transcriptBlock) []llm.Image {
	var images []llm.Image
	for _, block := range blocks {
		if block.Type != "image" {
			continue
		}
		if block.Attachment != nil && block.Attachment.AttachmentID != "" {
			data, err := r.tools.loadAttachment(block.Attachment.AttachmentID)
			if err != nil || len(data) == 0 {
				continue
			}
			images = append(images, llm.Image{
				MediaType: firstNonEmpty(block.Attachment.MediaType, block.MediaType, sniffImageMediaType(data)),
				Data:      data,
				Name:      block.Attachment.Name,
			})
			continue
		}
		if strings.TrimSpace(block.Data) == "" {
			continue
		}
		raw := block.Data
		if strings.HasPrefix(raw, "data:") {
			if comma := strings.Index(raw, ","); comma >= 0 {
				raw = raw[comma+1:]
			}
		}
		data, err := base64.StdEncoding.DecodeString(raw)
		if err != nil || len(data) == 0 {
			continue
		}
		images = append(images, llm.Image{
			MediaType: firstNonEmpty(block.MediaType, sniffImageMediaType(data)),
			Data:      data,
			Name:      block.Name,
		})
	}
	return images
}

// firstNonEmpty returns the first non-empty value.
func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if strings.TrimSpace(value) != "" {
			return value
		}
	}
	return ""
}

func (r *Runner) toolImages(blocks []transcriptBlock) []llm.Image {
	var images []llm.Image
	for _, block := range blocks {
		if block.Type != "image" || block.Attachment == nil || block.Attachment.AttachmentID == "" {
			continue
		}
		data, err := r.tools.loadAttachment(block.Attachment.AttachmentID)
		if err != nil || len(data) == 0 {
			continue
		}
		mediaType := block.Attachment.MediaType
		if mediaType == "" {
			mediaType = sniffImageMediaType(data)
		}
		images = append(images, llm.Image{MediaType: mediaType, Data: data, Name: block.Attachment.Name})
	}
	return images
}

// systemPromptFor builds the instructions for one session.
//
// A preset that names its own prompt replaces the default text entirely; a preset
// that only narrows the tools keeps it, because the tool list is what changed.
func (r *Runner) systemPromptFor(sess *session.Session) string {
	// The request carries the live prompt, not the recorded one.
	//
	// The log keeps a single system node at the surface head (DSH's format allows
	// no second one), so a section that changes after it cannot rewrite that row.
	// Reading the row here would freeze the session on the prompt it was created
	// under — a preset switch, a new skill or a changed profile would never reach
	// the model. DSH builds the system field per request the same way.
	return renderPromptSections(r.promptSectionsFor(sess))
}

// committedSystemPrompt returns the newest system prompt the session recorded.
//
// The newest row is the current one: DSH appends a row when a section changes, so
// the surface holds the history of prompts and the last of them is in force. A
// session written before this backend recorded them has none, and the caller
// falls back to computing one -- which is why an old session still starts a turn
// with the prompt it was created under instead of an empty one.
func committedSystemPrompt(sess *session.Session) (string, bool) {
	if sess == nil {
		return "", false
	}
	for i := len(sess.Surface()) - 1; i >= 0; i-- {
		event := sess.Surface()[i]
		if event.Type != session.EventSystemMessage {
			continue
		}
		var stored struct {
			Message struct {
				Content []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"content"`
			} `json:"message"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			continue
		}
		var text strings.Builder
		for _, block := range stored.Message.Content {
			if block.Type != "text" || block.Text == "" {
				continue
			}
			if text.Len() > 0 {
				text.WriteString("\n")
			}
			text.WriteString(block.Text)
		}
		if strings.TrimSpace(text.String()) == "" {
			continue
		}
		return text.String(), true
	}
	return "", false
}

// commitSystemPrompt writes the system prompt when it differs from the one in
// force, the way DSH's assembly.systemUpdates() does: a step that changed no
// section adds no row.
func (r *Runner) commitSystemPrompt(sess *session.Session, turn, step int) error {
	// One system node, at the surface head — DSH's format allows exactly that
	// (session-format-v3-to-v4: "system/message requires a protected first surface
	// head"), and a session whose head is a user message is unreadable there.
	// The request's system prompt is computed at request time either way, so a
	// later change needs no row.
	if len(sess.Surface()) > 0 {
		return nil
	}
	rendered := renderPromptSections(r.promptSectionsFor(sess))
	if committed, ok := committedSystemPrompt(sess); ok && committed == rendered {
		return nil
	}
	_, err := sess.AppendSurface(session.EventSystemMessage, map[string]any{
		"turn": turn,
		"step": step,
		"message": map[string]any{
			"role": "system",
			// DSH's v4 reader requires an id on every system message row.
			"id":      session.NewID(),
			"content": []map[string]any{{"type": "text", "text": rendered}},
			"source":  map[string]any{"kind": "system-prompt"},
		},
	})
	return err
}

// presetIDOf reads the preset in force for one session.
//
// A later switch wins over the header: the header records how the session was
// created, and a `select` is a decision the user made since.
func presetIDOf(sess *session.Session) string {
	if sess == nil {
		return DefaultPresetID
	}
	id := sess.Header().AgentPreset
	for _, event := range sess.Events() {
		if event.Type != session.EventAgentPreset {
			continue
		}
		var payload struct {
			AgentPreset string `json:"agentPreset"`
		}
		if json.Unmarshal(event.Data, &payload) == nil && payload.AgentPreset != "" {
			id = payload.AgentPreset
		}
	}
	if id == "" {
		return DefaultPresetID
	}
	return id
}

func assistantText(blocks []transcriptBlock) string {
	var text strings.Builder
	for _, block := range blocks {
		if block.Type != "text" || block.Text == "" {
			continue
		}
		if text.Len() > 0 {
			text.WriteString("\n\n")
		}
		text.WriteString(block.Text)
	}
	return text.String()
}

func transcriptBlocks(blocks []transcriptBlock) []llm.ContentBlock {
	out := make([]llm.ContentBlock, 0, len(blocks))
	for _, block := range blocks {
		switch block.Type {
		case "text":
			if block.Text != "" {
				out = append(out, llm.ContentBlock{Type: "text", Text: block.Text})
			}
		case "reasoning":
			out = append(out, llm.ContentBlock{Type: "reasoning", Text: block.Text})
		case "tool-call":
			out = append(out, llm.ContentBlock{
				Type: "tool-call", ID: block.ID, Name: block.Name, Arguments: block.Arguments,
			})
		}
	}
	return out
}

// restoreSignatures copies provider replay signatures onto reasoning blocks.
func restoreSignatures(message *llm.Message) {
	if len(message.Replay) == 0 || len(message.Blocks) == 0 {
		return
	}
	var envelope struct {
		Blocks []struct {
			Type      string `json:"type"`
			Signature string `json:"signature"`
		} `json:"blocks"`
	}
	if err := json.Unmarshal(message.Replay, &envelope); err != nil {
		return
	}
	if len(envelope.Blocks) != len(message.Blocks) {
		return
	}
	for i := range envelope.Blocks {
		if envelope.Blocks[i].Type == "reasoning" {
			message.Blocks[i].Signature = envelope.Blocks[i].Signature
		}
	}
}

// limitHistory keeps the system prompt plus a trailing window that starts on a
// user message, so tool calls and their results never enter a request
// unpaired.
func limitHistory(messages []llm.Message, limit int) []llm.Message {
	if limit <= 0 || len(messages) <= limit {
		return messages
	}
	if limit == 1 {
		return messages[:1]
	}
	cut := len(messages) - (limit - 1)
	for cut < len(messages) && messages[cut].Role != "user" {
		cut++
	}
	if cut >= len(messages) {
		return messages[:1]
	}
	out := make([]llm.Message, 0, 1+len(messages)-cut)
	out = append(out, messages[0])
	out = append(out, messages[cut:]...)
	return out
}
