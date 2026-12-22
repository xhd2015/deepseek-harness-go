package api

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/agent"
)

func TestCompactionRulesEndpointReadsAndSets(t *testing.T) {
	f := newFixture(t)
	empty := f.invoke(t, "compaction/rules", map[string]any{"request": map[string]any{}}).mustSucceed(t)
	var reply struct {
		Percent        float64 `json:"percent"`
		AbsoluteTokens int64   `json:"absoluteTokens"`
	}
	decode(t, empty, &reply)
	if reply.Percent != 0 || reply.AbsoluteTokens != 0 {
		t.Fatalf("default reply = %+v, want zero", reply)
	}
	set := f.invoke(t, "compaction/rules/set", map[string]any{
		"request": map[string]any{"percent": 0.8, "absoluteTokens": 60000},
	}).mustSucceed(t)
	decode(t, set, &reply)
	if reply.Percent != 0.8 || reply.AbsoluteTokens != 60000 {
		t.Fatalf("set reply = %+v", reply)
	}
	if got := f.runner.CompactionRules(); got.Percent != 0.8 || got.AbsoluteTokens != 60000 {
		t.Fatalf("runner rules = %+v", got)
	}
	decode(t, f.invoke(t, "compaction/rules", map[string]any{"request": map[string]any{}}).mustSucceed(t), &reply)
	if reply.Percent != 0.8 || reply.AbsoluteTokens != 60000 {
		t.Fatalf("read after set = %+v", reply)
	}
	// Both zero clears the settings back to defaults.
	f.invoke(t, "compaction/rules/set", map[string]any{
		"request": map[string]any{"percent": 0, "absoluteTokens": 0},
	}).mustSucceed(t)
	if got := f.runner.CompactionRules(); got != (agent.CompactionRules{}) {
		t.Fatalf("cleared rules = %+v, want zero", got)
	}
}

func TestCompactionRulesEndpointRejectsOutOfRange(t *testing.T) {
	f := newFixture(t)
	f.invoke(t, "compaction/rules/set", map[string]any{
		"request": map[string]any{"percent": 0.5, "absoluteTokens": 10000},
	}).mustSucceed(t)
	for _, request := range []map[string]any{
		{"percent": -0.1},
		{"percent": 1},
		{"percent": 1.5},
		{"absoluteTokens": -1},
	} {
		f.invoke(t, "compaction/rules/set", map[string]any{"request": request}).mustFail(t, CodeBadRequest)
	}
	if got := f.runner.CompactionRules(); got.Percent != 0.5 || got.AbsoluteTokens != 10000 {
		t.Fatalf("rejected requests changed the runner: %+v", got)
	}
}

func TestCompactionRulesEndpointPersistsBeforeApplying(t *testing.T) {
	f := newFixture(t)
	var saved *agent.CompactionRules
	f.service.cfg.SaveCompactionRules = func(rules agent.CompactionRules) error {
		saved = &rules
		return nil
	}
	f.invoke(t, "compaction/rules/set", map[string]any{
		"request": map[string]any{"percent": 0.7, "absoluteTokens": 50000},
	}).mustSucceed(t)
	if saved == nil || saved.Percent != 0.7 || saved.AbsoluteTokens != 50000 {
		t.Fatalf("saved = %+v", saved)
	}
	if got := f.runner.CompactionRules(); got.Percent != 0.7 || got.AbsoluteTokens != 50000 {
		t.Fatalf("runner rules = %+v", got)
	}
	// A persistence failure must not apply the rule in memory.
	f.service.cfg.SaveCompactionRules = func(agent.CompactionRules) error {
		return errors.New("disk full")
	}
	f.invoke(t, "compaction/rules/set", map[string]any{
		"request": map[string]any{"percent": 0.2, "absoluteTokens": 9000},
	}).mustFail(t, CodeInternal)
	if got := f.runner.CompactionRules(); got.Percent != 0.7 || got.AbsoluteTokens != 50000 {
		t.Fatalf("failed save changed the runner: %+v", got)
	}
}

func TestCompactionRulesFileRoundTrip(t *testing.T) {
	dir := t.TempDir()
	missing, err := LoadCompactionRules(dir)
	if err != nil || missing != (agent.CompactionRules{}) {
		t.Fatalf("missing file = %+v, %v", missing, err)
	}
	want := agent.CompactionRules{Percent: 0.8, AbsoluteTokens: 60000}
	if err := SaveCompactionRules(dir, want); err != nil {
		t.Fatal(err)
	}
	body, err := os.ReadFile(filepath.Join(dir, compactionRulesFileName))
	if err != nil {
		t.Fatal(err)
	}
	var file compactionRulesFile
	if err := json.Unmarshal(body, &file); err != nil {
		t.Fatal(err)
	}
	if file.Version != compactionRulesVersion || file.Percent != 0.8 || file.AbsoluteTokens != 60000 {
		t.Fatalf("stored file = %+v", file)
	}
	got, err := LoadCompactionRules(dir)
	if err != nil || got != want {
		t.Fatalf("load = %+v, %v", got, err)
	}
	// Corrupt or out-of-range files are errors, not a silent reset.
	if err := os.WriteFile(filepath.Join(dir, compactionRulesFileName), []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadCompactionRules(dir); err == nil {
		t.Fatal("corrupt file loaded")
	}
	if err := os.WriteFile(filepath.Join(dir, compactionRulesFileName), []byte(`{"version":1,"percent":1}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadCompactionRules(dir); err == nil {
		t.Fatal("out-of-range file loaded")
	}
}
