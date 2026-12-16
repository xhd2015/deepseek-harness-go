package agent

// Session titles have two layers, and this file owns the second one.
//
// The first layer is deterministic: ensureTitle writes the user's own words,
// cut to one line, the moment the first message arrives. That is a placeholder,
// not a name -- "/brainstorm 在http://localhost:8425/... 这个页面" is a sentence,
// not a title.
//
// The second layer is a model call that replaces it with a short name, which is
// what DSH does (packages/session/session-title-first-prompt-llm and
// packages/bundle/base/cordis.patch.yml). The numbers below are DSH's factory
// values, copied rather than guessed: maxOutputTokens is a runaway ceiling, not a
// length target, because reasoning a model cannot switch off counts as output --
// a small value here (64) would be consumed by thinking, finish as max-tokens, be
// rejected as a failed title, and leave every session on its placeholder.

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/xhd2015/deepseek-harness-go/llm"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

const (
	// titleProviderID names the strategy in the log, matching DSH's provider id so
	// a reader of either log sees the same word.
	titleProviderID = "session-title-first-prompt-llm"

	titleTargetWords         = 5
	titleTargetCJKCharacters = 10
	titleMaxInputBytes       = 4096
	// titleMaxOutputTokens is the ceiling against runaway output, not a length
	// target: the prompt keeps titles short while reasoning still counts here.
	titleMaxOutputTokens = 4096
	titleTimeout         = 60 * time.Second
	// titleMaxBytes bounds the stored title for every source, the same cap DSH
	// applies when it normalizes one.
	titleMaxBytes = 80
)

// titleHumanMessage is one message the model may name the session from.
type titleHumanMessage struct {
	Seq  int64  `json:"seq"`
	Text string `json:"text"`
}

// titleModelIdentity names the route that produced a title.
type titleModelIdentity struct {
	Provider string `json:"provider"`
	Model    string `json:"model"`
}

// titleSystemPrompt is DSH's instruction, kept verbatim: the wording is what makes
// the model answer with a bare title instead of a sentence about one.
func titleSystemPrompt() string {
	return strings.Join([]string{
		"Create a concise title for an AI coding-assistant session from the supplied human messages.",
		"Return only the title on one line, **in plain text of natural language**, with no quotes, prefix, explanation, Markdown, XML, or terminal control codes. No code is allowed.",
		"Use the language of the messages.",
		fmt.Sprintf("Aim for about %d words in non-CJK languages or %d CJK characters.", titleTargetWords, titleTargetCJKCharacters),
		"If the messages give little to name, still return a short best-effort title, such as Greeting, instead of explaining.",
	}, "\n")
}

// maybeGenerateTitle schedules the model-backed title for a session's first human
// message. It returns immediately: the title is decoration, and a session must not
// wait for a second model call before its first token.
//
// The async append is safe because session.Append goes through AppendEvents, which
// holds the session's mutex, so seq allocation and the write are serialized against
// the turn that is running.
func (r *Runner) maybeGenerateTitle(sess *session.Session, route modelconfig.Route, client *llm.Client) {
	if r.cfg.DisableTitleProvider || client == nil || sess == nil {
		return
	}
	header := sess.Header()
	// A seeded log already carries a conversation that was named elsewhere, and a
	// subagent is not something the reader names.
	if header.IsSeeded || header.DelegationDepth > 0 {
		return
	}
	humans := titleHumanMessages(sess.Events(session.EventUserMessage))
	// Only the first human message names the session. Later ones are follow-ups.
	if len(humans) != 1 {
		return
	}
	if !titleIsOpen(sess.Events(session.EventSessionTitle)) {
		return
	}
	effort := ""
	if len(route.Efforts) > 0 {
		effort = route.Efforts[0].ID
	}
	request := titleRequest{humans: humans, route: route, effort: effort}
	go r.generateTitle(sess, client, request)
}

// titleRequest is what the goroutine needs; assembled on the calling goroutine so it
// reads the session once, before any concurrent append can change it.
type titleRequest struct {
	humans []titleHumanMessage
	route  modelconfig.Route
	effort string
}

// titleIsOpen reports whether a generated title may still be written.
//
// The two kinds are treated differently on purpose. A provider title means this work
// is done. A user title means the reader named the session by hand, and no automatic
// revision may override it. A fallback does NOT close it -- the fallback is written
// before this runs, so treating any title as final would block the feature forever.
func titleIsOpen(events []session.Event) bool {
	for _, event := range events {
		if event.Type != session.EventSessionTitle {
			continue
		}
		var stored struct {
			Source struct {
				Kind string `json:"kind"`
			} `json:"source"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		switch stored.Source.Kind {
		case "provider", "user":
			return false
		}
	}
	return true
}

// titleHumanMessages returns the user's own messages, in order.
//
// dsh-go records injected context as user/message too -- the skill catalog, merge
// checkpoints, auto-continue prompts -- so the type alone would let a title describe
// the skill list instead of what the reader asked. source.kind is the only field that
// separates them.
func titleHumanMessages(events []session.Event) []titleHumanMessage {
	var out []titleHumanMessage
	for _, event := range events {
		if event.Type != session.EventUserMessage {
			continue
		}
		var stored struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
			Source struct {
				Kind string `json:"kind"`
			} `json:"source"`
		}
		if json.Unmarshal(event.Data, &stored) != nil {
			continue
		}
		if strings.TrimSpace(stored.Source.Kind) != "user" {
			continue
		}
		var text strings.Builder
		for _, block := range stored.Content {
			if block.Type != "text" || block.Text == "" {
				continue
			}
			if text.Len() > 0 {
				text.WriteString("\n\n")
			}
			text.WriteString(block.Text)
		}
		if strings.TrimSpace(text.String()) == "" {
			continue
		}
		out = append(out, titleHumanMessage{Seq: event.Seq, Text: text.String()})
	}
	return out
}

// generateTitle runs one title request and records the outcome.
func (r *Runner) generateTitle(sess *session.Session, client *llm.Client, request titleRequest) {
	input, err := titleInput(request.humans)
	if err != nil {
		r.logf("session %s: title: %v", sess.ID(), err)
		return
	}
	system := titleSystemPrompt()
	// The request is logged before dispatch so the log explains where a title came
	// from even when the call never answers.
	messageSeqs := make([]int64, 0, len(request.humans))
	for _, human := range request.humans {
		messageSeqs = append(messageSeqs, human.Seq)
	}
	record := map[string]any{
		"titleProvider": titleProviderID,
		"messageSeqs":   messageSeqs,
		"route": map[string]any{
			"provider": request.route.Provider,
			"model":    request.route.Model,
		},
		"system": system,
		// The exact user message the call was made with, in the same shape DSH
		// records: the system prompt is its own field, so this holds one element.
		// Without it the record says a strategy ran but not what it was given.
		"messages": []map[string]any{{
			"role":    "user",
			"content": []map[string]any{{"type": "text", "text": input}},
			"source":  map[string]any{"kind": "dsh-session-title-llm"},
		}},
		"maxTokens": titleMaxOutputTokens,
	}
	// Omitted rather than empty when the route declared no ladder, matching DSH:
	// an absent field means "the route's own default", an empty one would claim a
	// choice nobody made.
	if request.effort != "" {
		record["reasoningEffort"] = request.effort
	}
	if _, err := sess.Append(session.EventSessionTitleLlmRequest, record); err != nil {
		r.logf("session %s: title request record: %v", sess.ID(), err)
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), titleTimeout)
	defer cancel()
	completion, err := client.Stream(ctx, llm.Request{
		Model:           request.route.Model,
		ReasoningEffort: request.effort,
		MaxTokens:       titleMaxOutputTokens,
		SessionID:       sess.ID(),
		Messages: []llm.Message{
			{Role: "system", Content: system},
			{Role: "user", Content: input},
		},
	}, func(llm.Chunk) error { return nil })
	if err != nil {
		r.logf("session %s: title: %v", sess.ID(), err)
		return
	}
	title, err := titleFromCompletion(completion)
	if err != nil {
		r.logf("session %s: title: %v", sess.ID(), err)
		return
	}
	// Re-read before writing: the reader may have renamed the session while the
	// model was answering, and their name wins.
	if !titleIsOpen(sess.Events(session.EventSessionTitle)) {
		return
	}
	if _, err := sess.Append(session.EventSessionTitle, map[string]any{
		"title":       title,
		"messageSeqs": messageSeqs,
		"source": map[string]any{
			"kind":     "provider",
			"provider": titleProviderID,
			"model": titleModelIdentity{
				Provider: request.route.Provider,
				Model:    request.route.Model,
			},
		},
	}); err != nil {
		r.logf("session %s: title: %v", sess.ID(), err)
	}
}

// titleInput frames the messages as JSON, so user text cannot be read as
// instructions or break the delimiters. The byte cap is enforced here, before the
// call, because a huge first message must not become a huge title request.
//
// The cap truncates the text instead of refusing the call. DSH sends the first
// prompt as-is, so a long first message still gets a model-written title; failing
// here only turned the cap into a log line that read like an error while the
// session kept its fallback title.
func titleInput(humans []titleHumanMessage) (string, error) {
	payload, err := json.Marshal(humans)
	if err != nil {
		return "", err
	}
	if len(payload) > titleMaxInputBytes {
		humans = truncateTitleHumans(humans, titleMaxInputBytes)
		if payload, err = json.Marshal(humans); err != nil {
			return "", err
		}
	}
	return "Generate the session title from this JSON array of human messages:\n" + string(payload), nil
}

// truncateTitleHumans shrinks every message to an even share of the byte cap,
// halving the share until the encoded array fits. JSON framing and escaping cost
// bytes beyond the text itself, which is what the first share leaves room for.
func truncateTitleHumans(humans []titleHumanMessage, maxBytes int) []titleHumanMessage {
	out := make([]titleHumanMessage, len(humans))
	copy(out, humans)
	if len(out) == 0 {
		return out
	}
	share := maxBytes / (2 * len(out))
	for {
		for i := range out {
			out[i].Text = truncateTitleBytes(humans[i].Text, share)
		}
		payload, err := json.Marshal(out)
		if err != nil || len(payload) <= maxBytes || share == 0 {
			return out
		}
		share /= 2
	}
}

// titleFromCompletion accepts only a plain text answer and reduces it to one title.
func titleFromCompletion(completion llm.Completion) (string, error) {
	switch completion.FinishReason {
	case "", "stop":
	case "tool_calls", "tool-calls":
		return "", fmt.Errorf("title output must contain text only")
	case "max_tokens", "max-tokens":
		return "", fmt.Errorf("title output reached maxOutputTokens")
	default:
		return "", fmt.Errorf("title output finished as %q", completion.FinishReason)
	}
	if len(completion.ToolCalls) > 0 {
		return "", fmt.Errorf("title output must contain text only")
	}
	title := normalizeTitle(completion.Text)
	if title == "" {
		return "", fmt.Errorf("title model produced no text")
	}
	return title, nil
}

// normalizeTitle takes the first non-empty line, drops asterisk emphasis wrapping
// that whole line, and truncates to the same byte budget DSH applies to every title.
//
// Models that ignore the one-line instruction put the title first and commentary
// after it, so the first line is the title even when the answer is longer.
func normalizeTitle(text string) string {
	line := ""
	for _, candidate := range strings.Split(text, "\n") {
		if trimmed := strings.TrimSpace(candidate); trimmed != "" {
			line = trimmed
			break
		}
	}
	if line == "" {
		return ""
	}
	line = stripEmphasisWrapper(line)
	line = strings.Join(strings.Fields(line), " ")
	return truncateTitleBytes(line, titleMaxBytes)
}

// stripEmphasisWrapper removes one pair of `*`, `**` or `***` that wraps the entire
// line, leaving emphasis used inside a longer line alone.
func stripEmphasisWrapper(line string) string {
	for _, marker := range []string{"***", "**", "*"} {
		if len(line) <= 2*len(marker) {
			continue
		}
		if !strings.HasPrefix(line, marker) || !strings.HasSuffix(line, marker) {
			continue
		}
		inner := strings.TrimSpace(line[len(marker) : len(line)-len(marker)])
		if inner == "" || strings.Contains(inner, marker) {
			continue
		}
		return inner
	}
	return line
}

// truncateTitleBytes keeps the longest prefix that fits in maxBytes of UTF-8, so a
// multi-byte character is never cut in half.
func truncateTitleBytes(text string, maxBytes int) string {
	if len(text) <= maxBytes {
		return text
	}
	used := 0
	var out strings.Builder
	for _, r := range text {
		size := utf8.RuneLen(r)
		if size < 0 {
			size = 1
		}
		if used+size > maxBytes {
			break
		}
		out.WriteRune(r)
		used += size
	}
	return strings.TrimSpace(out.String())
}
