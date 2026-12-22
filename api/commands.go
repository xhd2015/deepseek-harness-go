package api

import (
	"encoding/json"
	"errors"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/modelconfig"
	"github.com/xhd2015/deepseek-harness-go/session"
)

// Human commands are lines like `/compact`. The page sends the line and expects
// the command to happen; this backend answers the ones it implements and says so
// plainly for the rest, because a slash command that silently does nothing is
// indistinguishable from one that did nothing because there was nothing to do.

// supportedCommand is one slash command this backend implements.
type supportedCommand struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	// Argumentless commands reject trailing input rather than ignoring it: a
	// `/compact foo` that quietly compacts would confirm a misuse.
	Argumentless bool `json:"argumentless,omitempty"`
}

// supportedCommands lists what this backend can run.
var supportedCommands = []supportedCommand{
	{Name: "compact", Description: "Compact older conversation history", Argumentless: true},
	{Name: "permission", Description: "Switch the permission preset (sandbox mode + approval policy)"},
}

// commandsList answers commands/list.
func (s *Service) commandsList(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
	}
	if err := decodeEitherShape(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	return map[string]any{"commands": supportedCommands}, nil
}

// commandsExecute answers commands/execute: run one slash command.
//
// The lifecycle is recorded first, so a session read back lists the command even
// when it failed — the user typed it, and the log should say what happened.
func (s *Service) commandsExecute(args json.RawMessage) (any, error) {
	var request struct {
		// DSH's controller names the receiving agent `agentId` on this call; the
		// page and this backend's own callers use `sessionId`. Both are the same
		// identity, so either field resolves the session.
		SessionID      string                  `json:"sessionId"`
		AgentID        string                  `json:"agentId"`
		Line           string                  `json:"line"`
		ModelSelection *session.ModelSelection `json:"modelSelection"`
	}
	// The page sends this one flat, like the question answer: three named
	// parameters rather than the single `request` object most methods use.
	if err := decodeEitherShape(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	line := strings.TrimSpace(request.Line)
	if !strings.HasPrefix(line, "/") {
		// Not a command at all: the caller should have sent a prompt.
		return nil, nil
	}
	name, rawInput := parseCommandLine(line)
	var command *supportedCommand
	for i := range supportedCommands {
		if supportedCommands[i].Name == name {
			command = &supportedCommands[i]
			break
		}
	}
	if command == nil {
		return nil, nil
	}
	// A model suggestion is only meaningful to `/compact`; other commands ignore
	// it. Parsing it before the command row is recorded keeps a malformed request
	// from leaving a command/run row with no command/done beside it.
	var modelSuggestion *modelconfig.Selection
	if name == "compact" {
		var suggestionErr error
		modelSuggestion, suggestionErr = compactionModelSuggestion(request.ModelSelection)
		if suggestionErr != nil {
			return nil, fail(CodeBadRequest, suggestionErr.Error())
		}
	}
	sessionID := request.SessionID
	if strings.TrimSpace(sessionID) == "" {
		sessionID = request.AgentID
	}
	// Every command arm below addresses the session through this field, so the
	// alias has to land there, not only in the open call.
	request.SessionID = sessionID
	opened, err := s.openSession(sessionID)
	if err != nil {
		return nil, err
	}
	commandID := "command-" + session.NewID()
	if _, err := opened.Append(session.EventCommandRun, map[string]any{
		"commandId": commandID,
		"name":      name,
		"args":      rawInput,
		"source":    map[string]any{"kind": "user"},
	}); err != nil {
		return nil, fail(CodeInternal, "record command: "+err.Error())
	}
	settle := func(kind, text string, sourceSeq int64) (any, error) {
		payload := map[string]any{"commandId": commandID, "kind": kind}
		if text != "" {
			payload["text"] = text
		}
		if sourceSeq > 0 {
			payload["sourceEventSeq"] = sourceSeq
		}
		if _, appendErr := opened.Append(session.EventCommandDone, payload); appendErr != nil {
			return nil, fail(CodeInternal, "record command result: "+appendErr.Error())
		}
		return map[string]any{
			"commandId": commandID,
			"result":    map[string]any{"kind": kind, "text": text},
		}, nil
	}

	switch name {
	case "compact":
		if rawInput != "" {
			return settle("error", "Usage: /compact (no arguments)", 0)
		}
		if s.cfg.Runner == nil {
			return settle("error", "Compaction is unavailable: this backend has no runner.", 0)
		}
		// The command's own identity travels with the fold: DSH passes
		// `invocation.commandId` into `compactNow` and writes it on every event of
		// the compaction (compaction-basic/src/index.ts, compaction/src/types.ts),
		// which is how one `/compact` reads as one row whose summary a reader can
		// resolve. Without it the checkpoint looked like an automatic fold and the
		// command row pointed at a fold the log could not find.
		compacted, compactErr := s.cfg.Runner.Compact(request.SessionID, agent.CompactOptions{
			SourceCommandID: commandID,
			Model:           modelSuggestion,
		})
		if compactErr != nil {
			switch {
			case errors.Is(compactErr, agent.ErrCompactionBusy):
				return settle("error", "Compaction is unavailable because this process has an active compaction, or the agent is not idle.", 0)
			case errors.Is(compactErr, agent.ErrCompactionCancelled):
				return settle("error", "Compaction cancelled.", 0)
			case !compacted && errors.Is(compactErr, agent.ErrCompactionSummary):
				// DSH's own wording (packages/compaction/command-compact): the row
				// says what happened, the recorded attempt carries the reason.
				return settle("error", "Compaction could not produce a useful summary. The attempt is recorded in the session log.", 0)
			default:
				return settle("error", compactErr.Error(), 0)
			}
		}
		if !compacted {
			return settle("success", "No compactable history yet.", 0)
		}
		// The source event is the summary's seq: the page scrolls to it.
		state := session.FoldCompaction(opened.Events(session.EventCompactionStart, session.EventCompactionSummary, session.EventCompactionEnd))
		return settle("success", "Compacted older conversation history.", state.LastEndSeq)
	case "permission":
		if s.cfg.Runner == nil {
			return settle("error", "Permissions are unavailable: this backend has no runner.", 0)
		}
		if rawInput == "" {
			state := session.FoldPermission(opened.Events(session.EventPermissionPreset, session.EventSandboxMode, session.EventApprovalPolicy))
			names := make([]string, 0, len(session.PermissionPresets()))
			for _, preset := range session.PermissionPresets() {
				names = append(names, preset.Name)
			}
			return settle("success", "current preset "+state.Preset+" (available: "+strings.Join(names, ", ")+")", 0)
		}
		preset, ok := session.PresetNamed(rawInput)
		if !ok {
			names := make([]string, 0, len(session.PermissionPresets()))
			for _, candidate := range session.PermissionPresets() {
				names = append(names, candidate.Name)
			}
			return settle("error", "unknown preset \""+rawInput+"\" (available: "+strings.Join(names, ", ")+")", 0)
		}
		if err := applyPreset(opened, preset); err != nil {
			return settle("error", err.Error(), 0)
		}
		return settle("success", "preset "+preset.Name, 0)
	default:
		return nil, nil
	}
}

// parseCommandLine splits `/name args` into its two parts.
func parseCommandLine(line string) (name, rawInput string) {
	trimmed := strings.TrimPrefix(strings.TrimSpace(line), "/")
	parsed, rest, _ := strings.Cut(trimmed, " ")
	return strings.TrimSpace(parsed), strings.TrimSpace(rest)
}

// runPromptCommand executes a slash command that arrived as prompt text.
//
// It reports handled=false for anything that is not a command this backend knows,
// so ordinary messages beginning with a slash still reach the model instead of
// being swallowed.
func (s *Service) runPromptCommand(sessionID, text string) (bool, any, error) {
	name, rawInput := parseCommandLine(text)
	known := false
	for i := range supportedCommands {
		if supportedCommands[i].Name == name {
			known = true
			break
		}
	}
	if !known {
		return false, nil, nil
	}
	body, err := json.Marshal(map[string]any{"sessionId": sessionID, "line": text})
	if err != nil {
		return true, nil, fail(CodeInternal, err.Error())
	}
	value, err := s.commandsExecute(body)
	if err != nil {
		return true, nil, err
	}
	_ = rawInput
	return true, value, nil
}
