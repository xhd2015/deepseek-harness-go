package agent

import (
	"context"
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
	messages, _ = r.bindThinkingToPrefix(sess, messages)
	return messages
}

// buildHistory projects the current conversation or one selected span, including
// edits and image offloads. Callers bind signed thinking to their own prompt and
// tool schemas before sending it.
//
// A zero span means the whole surface. The sources are the surface seqs the
// request is derived from, in order, with -1 standing for the system head; they
// are what lets a caller select a prefix without guessing at message counts.
func (r *Runner) buildHistory(sess *session.Session, span session.SeqRange) ([]llm.Message, []int64) {
	messages, sources, err := r.buildHistoryChecked(context.Background(), sess, span)
	if err != nil {
		r.logf("session %s: read model context: %v", sess.ID(), err)
	}
	return messages, sources
}

func (r *Runner) buildHistoryChecked(ctx context.Context, sess *session.Session, span session.SeqRange) ([]llm.Message, []int64, error) {
	messages := []llm.Message{{Role: "system", Content: r.systemPromptFor(sess)}}
	offloaded := offloadedImageIndexes(sess)
	sources := []int64{-1}
	// The surface, not the raw log. Compaction replaces a span by recording a
	// summary and the range it stands for; reading every event would hand the model
	// the history the compaction exists to remove, which is why a session could
	// "compact successfully" and still exceed the window on the next request.
	var used int
	seen := false
	err := sess.WalkModelContextEvents(ctx, span, func(event session.Event) error {
		seen = true
		before := len(messages)
		if message, ok, _ := r.modelMessage(event, offloaded[event.Seq], r.tools.loadAttachment); ok {
			messages = append(messages, message)
			sources = append(sources, event.Seq)
		}
		for _, message := range messages[before:] {
			used += historyMessageBytes(message)
			if used > sess.MaterializeLimit() {
				return session.ErrReadBudget
			}
		}
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	if !seen && span != (session.SeqRange{}) {
		return nil, nil, nil
	}
	edits, err := sess.ReadEvents(ctx, session.EventMessageEdit)
	if err != nil {
		return nil, nil, err
	}
	messages, sources = applyMessageEdits(messages, sources, edits)
	// A damaged history may hold an assistant tool-call with no answer. Providers
	// reject that shape, so the model-facing list answers it right after the
	// assistant message instead of forwarding the dangling call.
	if missing := unansweredToolCallIDs(messages); len(missing) > 0 {
		started, err := sess.StartedToolCallIDs(ctx, missing)
		if err != nil {
			return nil, nil, err
		}
		messages, sources = reconcileToolCallMessages(messages, sources, started)
		total := 0
		for _, message := range messages {
			total += historyMessageBytes(message)
			if total > sess.MaterializeLimit() {
				return nil, nil, session.ErrReadBudget
			}
		}
	}
	return messages, sources, nil
}

// modelMessage builds the provider-neutral message and reports whether resolving
// its content consulted an attachment outside the pinned event snapshot.
func (r *Runner) modelMessage(event session.Event, offloaded map[int]bool, load func(string) ([]byte, error)) (message llm.Message, ok, external bool) {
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
			return llm.Message{}, false, false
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
			return llm.Message{}, false, false
		}
		return llm.Message{
			Role:    "system",
			Content: "Earlier conversation, compacted:\n\n" + strings.TrimSpace(text.String()),
		}, true, false
	case session.EventUserMessage:
		var stored transcriptMessage
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			return llm.Message{}, false, false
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
		images, notes := splitOffloadedImages(userImages(stored.Content, load), offloaded)
		if len(notes) > 0 {
			// The placeholder is part of the message, so the model learns why an
			// image it was told about is not there any more.
			content := strings.Join(append([]string{text.String()}, notes...), "\n\n")
			text.Reset()
			text.WriteString(strings.TrimSpace(content))
		}
		return llm.Message{
			Role:    "user",
			Content: text.String(),
			Images:  images,
		}, true, hasImageAttachment(stored.Content)
	case session.EventAssistantMessage:
		var stored struct {
			Message transcriptMessage `json:"message"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			return llm.Message{}, false, false
		}
		message := llm.Message{
			Role:    "assistant",
			Content: assistantText(stored.Message.Content),
			Blocks:  transcriptBlocks(stored.Message.Content),
		}
		restoreRequestReplay(&message, stored.Message.Source.ReplayState)
		return message, true, false
	case session.EventToolResult:
		var stored struct {
			Message transcriptMessage `json:"message"`
		}
		if err := json.Unmarshal(event.Data, &stored); err != nil {
			return llm.Message{}, false, false
		}
		callID := stored.Message.ToolCallID
		if callID == "" {
			callID = stored.Message.Source.CallID
		}
		return llm.Message{
			Role:       "tool",
			Content:    assistantText(stored.Message.Content),
			Images:     toolImages(stored.Message.Content, load),
			ToolCallID: callID,
			IsError:    stored.Message.IsError,
		}, true, hasImageAttachment(stored.Message.Content)
	}
	return llm.Message{}, false, false
}

func hasImageAttachment(blocks []transcriptBlock) bool {
	for _, block := range blocks {
		if block.Type == "image" && block.Attachment != nil && block.Attachment.AttachmentID != "" {
			return true
		}
	}
	return false
}

func historyMessageBytes(message llm.Message) int {
	size := 256 + len(message.Content) + len(message.Replay) + len(message.PrefixDigest) + len(message.ToolCallID)
	for _, block := range message.Blocks {
		size += 128 + len(block.Text) + len(block.ID) + len(block.Name) + len(block.Arguments) + len(block.Signature)
	}
	for _, image := range message.Images {
		size += 64 + len(image.Data) + len(image.Name) + len(image.MediaType)
	}
	return size
}

// applyMessageEdits applies every committed message/edit record. A target that
// is no longer a current node is skipped: a later compaction can shadow the
// node an older edit names, and refusing would make a valid log unreadable.
func applyMessageEdits(messages []llm.Message, sources []int64, events []session.Event) ([]llm.Message, []int64) {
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
		return messages, sources
	}
	out := make([]llm.Message, 0, len(messages)-len(deleted))
	outSources := make([]int64, 0, cap(out))
	for index, message := range messages {
		if deleted[index] {
			continue
		}
		out = append(out, message)
		outSources = append(outSources, sources[index])
	}
	return out, outSources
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
	return userImages(blocks, r.tools.loadAttachment)
}

func userImages(blocks []transcriptBlock, load func(string) ([]byte, error)) []llm.Image {
	var images []llm.Image
	for _, block := range blocks {
		if block.Type != "image" {
			continue
		}
		if block.Attachment != nil && block.Attachment.AttachmentID != "" {
			data, err := load(block.Attachment.AttachmentID)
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

func toolImages(blocks []transcriptBlock, load func(string) ([]byte, error)) []llm.Image {
	var images []llm.Image
	for _, block := range blocks {
		if block.Type != "image" || block.Attachment == nil || block.Attachment.AttachmentID == "" {
			continue
		}
		data, err := load(block.Attachment.AttachmentID)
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
func committedSystemPrompt(ctx context.Context, sess *session.Session) (string, bool, error) {
	events, err := sess.ReadModelContextEvents(ctx, session.SeqRange{}, session.EventSystemMessage)
	if err != nil {
		return "", false, err
	}
	for i := len(events) - 1; i >= 0; i-- {
		event := events[i]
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
		return text.String(), true, nil
	}
	return "", false, nil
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
	present, err := sess.HasModelContext(context.Background())
	if err != nil {
		return err
	}
	if present {
		return nil
	}
	rendered := renderPromptSections(r.promptSectionsFor(sess))
	_, err = sess.AppendSurface(session.EventSystemMessage, map[string]any{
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
	for _, event := range sess.Events(session.EventAgentPreset) {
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

// restoreRequestReplay keeps the provider output and signature data needed to
// reconstruct a request from the durable replay envelope.
func restoreRequestReplay(message *llm.Message, replay json.RawMessage) {
	if len(replay) == 0 {
		return
	}
	var envelope struct {
		Response struct {
			Output       json.RawMessage `json:"output"`
			PrefixDigest string          `json:"prefixDigest"`
		} `json:"response"`
		Blocks []struct {
			Type      string `json:"type"`
			Signature string `json:"signature"`
		} `json:"blocks"`
	}
	if err := json.Unmarshal(replay, &envelope); err != nil {
		return
	}
	message.PrefixDigest = envelope.Response.PrefixDigest
	if output := envelope.Response.Output; len(output) > 0 {
		const prefix = `{"response":{"output":`
		message.Replay = make(json.RawMessage, 0, len(prefix)+len(output)+2)
		message.Replay = append(message.Replay, prefix...)
		message.Replay = append(message.Replay, output...)
		message.Replay = append(message.Replay, '}', '}')
	}
	if len(envelope.Blocks) == len(message.Blocks) {
		for i, block := range envelope.Blocks {
			if block.Type == "reasoning" {
				message.Blocks[i].Signature = block.Signature
			}
		}
	}
}
