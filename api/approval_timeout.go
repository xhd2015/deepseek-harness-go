package api

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/xhd2015/deepseek-harness-go/agent"
)

// Approval timeout is deployment configuration, not session state: one runner
// instance serves every session it hosts, so one policy applies to all of them,
// with per-session overrides for a caller that wants them. The file lives in
// this backend's data directory and is rewritten as a whole, the same way the
// compaction rules are.
//
// The shipped default is no window at all (DSH's behaviour): an unanswered
// question stays answerable and a page that connects later still sees it.

const (
	approvalTimeoutFileName = "approval-timeout.json"
	approvalTimeoutVersion  = 1
)

type approvalTimeoutFile struct {
	Version   int              `json:"version"`
	DefaultMs int64            `json:"defaultMs,omitempty"`
	Sessions  map[string]int64 `json:"sessions,omitempty"`
}

type approvalTimeoutReply struct {
	ApprovalTimeoutMs int64  `json:"approvalTimeoutMs"`
	Source            string `json:"source"`
}

const (
	approvalTimeoutSourceDefault = "default"
	approvalTimeoutSourceSession = "session"
)

// LoadApprovalTimeout reads the durable policy for one data directory. A missing
// file means the shipped default (wait indefinitely); a corrupt or negative file
// is an error rather than a silent reset, because a window that cannot be read
// must not quietly change how long a call blocks.
func LoadApprovalTimeout(dataDir string) (agent.ApprovalTimeout, error) {
	if strings.TrimSpace(dataDir) == "" {
		return agent.ApprovalTimeout{}, nil
	}
	path := filepath.Join(dataDir, approvalTimeoutFileName)
	body, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return agent.ApprovalTimeout{}, nil
		}
		return agent.ApprovalTimeout{}, fmt.Errorf("read %s: %w", approvalTimeoutFileName, err)
	}
	var file approvalTimeoutFile
	if err := json.Unmarshal(body, &file); err != nil {
		return agent.ApprovalTimeout{}, fmt.Errorf("parse %s: %w", approvalTimeoutFileName, err)
	}
	if file.Version != 0 && file.Version != approvalTimeoutVersion {
		return agent.ApprovalTimeout{}, fmt.Errorf("%s: unsupported version %d", approvalTimeoutFileName, file.Version)
	}
	if file.DefaultMs < 0 {
		return agent.ApprovalTimeout{}, fmt.Errorf("%s: defaultMs must not be negative: %d", approvalTimeoutFileName, file.DefaultMs)
	}
	policy := agent.ApprovalTimeout{Default: time.Duration(file.DefaultMs) * time.Millisecond}
	if len(file.Sessions) > 0 {
		policy.Sessions = make(map[string]time.Duration, len(file.Sessions))
		for id, ms := range file.Sessions {
			if strings.TrimSpace(id) == "" {
				return agent.ApprovalTimeout{}, fmt.Errorf("%s: session id must not be empty", approvalTimeoutFileName)
			}
			if ms < 0 {
				return agent.ApprovalTimeout{}, fmt.Errorf("%s: session %s timeout must not be negative: %d", approvalTimeoutFileName, id, ms)
			}
			policy.Sessions[id] = time.Duration(ms) * time.Millisecond
		}
	}
	if err := agent.ValidateApprovalTimeout(policy); err != nil {
		return agent.ApprovalTimeout{}, fmt.Errorf("%s: %w", approvalTimeoutFileName, err)
	}
	return policy, nil
}

// SaveApprovalTimeout writes the policy for one data directory atomically. An
// empty data directory has no durability; the caller still applies it in memory.
func SaveApprovalTimeout(dataDir string, policy agent.ApprovalTimeout) error {
	if err := agent.ValidateApprovalTimeout(policy); err != nil {
		return err
	}
	if strings.TrimSpace(dataDir) == "" {
		return nil
	}
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return fmt.Errorf("write %s: %w", approvalTimeoutFileName, err)
	}
	file := approvalTimeoutFile{
		Version:   approvalTimeoutVersion,
		DefaultMs: int64(policy.Default / time.Millisecond),
	}
	if len(policy.Sessions) > 0 {
		file.Sessions = make(map[string]int64, len(policy.Sessions))
		for id, window := range policy.Sessions {
			file.Sessions[id] = int64(window / time.Millisecond)
		}
	}
	body, err := json.Marshal(file)
	if err != nil {
		return fmt.Errorf("encode %s: %w", approvalTimeoutFileName, err)
	}
	path := filepath.Join(dataDir, approvalTimeoutFileName)
	temp := path + ".tmp"
	if err := os.WriteFile(temp, append(body, '\n'), 0o644); err != nil {
		return fmt.Errorf("write %s: %w", approvalTimeoutFileName, err)
	}
	if err := os.Rename(temp, path); err != nil {
		return fmt.Errorf("replace %s: %w", approvalTimeoutFileName, err)
	}
	return nil
}

// approvalTimeout answers approval/timeout: the window in effect for the named
// session (or the source default when no session is named), and whether that
// answer came from a session override or the default.
func (s *Service) approvalTimeout(args json.RawMessage) (any, error) {
	var request struct {
		SessionID string `json:"sessionId"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if s.cfg.Runner == nil {
		return nil, fail(CodeUnimplemented, "approval waits are not configured")
	}
	policy := s.cfg.Runner.ApprovalTimeout()
	return approvalTimeoutReplyOf(policy, request.SessionID), nil
}

// setApprovalTimeout answers approval/timeout/set: validate, persist, then apply
// to the running runner. Persistence comes first so a failure leaves the live
// runner and the durable file agreeing.
//
// A named session writes only that session's override; no session writes the
// source default. `approvalTimeoutMs` of zero means no window (wait
// indefinitely); a named session with `clear: true` drops its override and
// follows the source default again.
func (s *Service) setApprovalTimeout(args json.RawMessage) (any, error) {
	var request struct {
		SessionID         string `json:"sessionId"`
		ApprovalTimeoutMs int64  `json:"approvalTimeoutMs"`
		Clear             bool   `json:"clear"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if request.ApprovalTimeoutMs < 0 {
		return nil, fail(CodeBadRequest, fmt.Sprintf("approvalTimeoutMs must not be negative: %d", request.ApprovalTimeoutMs))
	}
	if s.cfg.Runner == nil {
		return nil, fail(CodeUnimplemented, "approval waits are not configured")
	}
	policy := s.cfg.Runner.ApprovalTimeout()
	if policy.Sessions == nil {
		policy.Sessions = map[string]time.Duration{}
	}
	sessionID := strings.TrimSpace(request.SessionID)
	window := time.Duration(request.ApprovalTimeoutMs) * time.Millisecond
	if request.Clear {
		if sessionID == "" {
			return nil, fail(CodeBadRequest, "clear needs a session id: the source default is set by writing its window")
		}
		delete(policy.Sessions, sessionID)
	} else if sessionID == "" {
		policy.Default = window
	} else {
		policy.Sessions[sessionID] = window
	}
	if err := agent.ValidateApprovalTimeout(policy); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if s.cfg.SaveApprovalTimeout != nil {
		if err := s.cfg.SaveApprovalTimeout(policy); err != nil {
			return nil, fail(CodeInternal, err.Error())
		}
	}
	s.cfg.Runner.ApplyApprovalTimeout(policy)
	return approvalTimeoutReplyOf(policy, sessionID), nil
}

// approvalTimeoutReplyOf renders the effective answer for one session.
func approvalTimeoutReplyOf(policy agent.ApprovalTimeout, sessionID string) approvalTimeoutReply {
	id := strings.TrimSpace(sessionID)
	if window, ok := policy.Sessions[id]; ok && id != "" {
		return approvalTimeoutReply{ApprovalTimeoutMs: int64(window / time.Millisecond), Source: approvalTimeoutSourceSession}
	}
	return approvalTimeoutReply{ApprovalTimeoutMs: int64(policy.Default / time.Millisecond), Source: approvalTimeoutSourceDefault}
}
