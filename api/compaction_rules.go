package api

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/agent"
)

// Compaction rules are deployment configuration, not session state: one
// runner instance serves every session it hosts, so one rule pair applies to
// all of them. The file lives in this backend's data directory and is
// rewritten as a whole, the same way the archive set is.

const (
	compactionRulesFileName = "compaction-rules.json"
	compactionRulesVersion  = 1
)

type compactionRulesFile struct {
	Version        int     `json:"version"`
	Percent        float64 `json:"percent,omitempty"`
	AbsoluteTokens int64   `json:"absoluteTokens,omitempty"`
}

type compactionRulesReply struct {
	Percent        float64 `json:"percent,omitempty"`
	AbsoluteTokens int64   `json:"absoluteTokens,omitempty"`
}

// LoadCompactionRules reads the durable rules for one data directory. A
// missing file means no rules (the runner defaults); a corrupt or out-of-range
// file is an error rather than a silent reset, because a rule that cannot be
// read must not quietly change when compaction runs.
func LoadCompactionRules(dataDir string) (agent.CompactionRules, error) {
	if strings.TrimSpace(dataDir) == "" {
		return agent.CompactionRules{}, nil
	}
	path := filepath.Join(dataDir, compactionRulesFileName)
	body, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return agent.CompactionRules{}, nil
		}
		return agent.CompactionRules{}, fmt.Errorf("read %s: %w", compactionRulesFileName, err)
	}
	var file compactionRulesFile
	if err := json.Unmarshal(body, &file); err != nil {
		return agent.CompactionRules{}, fmt.Errorf("parse %s: %w", compactionRulesFileName, err)
	}
	if file.Version != 0 && file.Version != compactionRulesVersion {
		return agent.CompactionRules{}, fmt.Errorf("%s: unsupported version %d", compactionRulesFileName, file.Version)
	}
	rules := agent.CompactionRules{Percent: file.Percent, AbsoluteTokens: file.AbsoluteTokens}
	if err := agent.ValidateCompactionRules(rules); err != nil {
		return agent.CompactionRules{}, fmt.Errorf("%s: %w", compactionRulesFileName, err)
	}
	return rules, nil
}

// SaveCompactionRules writes the rules for one data directory atomically. An
// empty data directory has no durability; the caller still applies the rules
// in memory.
func SaveCompactionRules(dataDir string, rules agent.CompactionRules) error {
	if err := agent.ValidateCompactionRules(rules); err != nil {
		return err
	}
	if strings.TrimSpace(dataDir) == "" {
		return nil
	}
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return fmt.Errorf("write %s: %w", compactionRulesFileName, err)
	}
	body, err := json.Marshal(compactionRulesFile{
		Version:        compactionRulesVersion,
		Percent:        rules.Percent,
		AbsoluteTokens: rules.AbsoluteTokens,
	})
	if err != nil {
		return fmt.Errorf("encode %s: %w", compactionRulesFileName, err)
	}
	path := filepath.Join(dataDir, compactionRulesFileName)
	temp := path + ".tmp"
	if err := os.WriteFile(temp, append(body, '\n'), 0o644); err != nil {
		return fmt.Errorf("write %s: %w", compactionRulesFileName, err)
	}
	if err := os.Rename(temp, path); err != nil {
		return fmt.Errorf("replace %s: %w", compactionRulesFileName, err)
	}
	return nil
}

// compactionRules answers compaction/rules: the rules configured on this
// runner, with zero fields omitted for "not set".
func (s *Service) compactionRules(args json.RawMessage) (any, error) {
	var request struct{}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if s.cfg.Runner == nil {
		return nil, fail(CodeUnimplemented, "compaction is not configured")
	}
	rules := s.cfg.Runner.CompactionRules()
	return compactionRulesReply{Percent: rules.Percent, AbsoluteTokens: rules.AbsoluteTokens}, nil
}

// setCompactionRules answers compaction/rules/set: validate, persist, then
// apply to the running runner. Persistence comes first so a failure leaves the
// live runner and the durable file agreeing.
func (s *Service) setCompactionRules(args json.RawMessage) (any, error) {
	var request struct {
		Percent        float64 `json:"percent"`
		AbsoluteTokens int64   `json:"absoluteTokens"`
	}
	if err := decodeRequest(args, &request); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	rules := agent.CompactionRules{Percent: request.Percent, AbsoluteTokens: request.AbsoluteTokens}
	if err := agent.ValidateCompactionRules(rules); err != nil {
		return nil, fail(CodeBadRequest, err.Error())
	}
	if s.cfg.Runner == nil {
		return nil, fail(CodeUnimplemented, "compaction is not configured")
	}
	if s.cfg.SaveCompactionRules != nil {
		if err := s.cfg.SaveCompactionRules(rules); err != nil {
			return nil, fail(CodeInternal, err.Error())
		}
	}
	s.cfg.Runner.SetCompactionRules(rules)
	return compactionRulesReply{Percent: rules.Percent, AbsoluteTokens: rules.AbsoluteTokens}, nil
}
