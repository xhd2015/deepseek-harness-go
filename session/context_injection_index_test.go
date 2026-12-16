package session

import (
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"testing"
)

func TestContextInjectionProjectionRebuildAndCatchUp(t *testing.T) {
	for _, compression := range []Compression{CompressionNone, CompressionZstd} {
		t.Run(string(compression), func(t *testing.T) {
			ctx := t.Context()
			store, err := NewStoreWithConfig(Config{Root: t.TempDir(), Compression: compression})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { store.Close() })
			s, err := store.Create(t.TempDir(), "")
			if err != nil {
				t.Fatal(err)
			}
			appendEvent := func(kind string, data any) Event {
				t.Helper()
				event, err := s.AppendSurface(kind, data)
				if err != nil {
					t.Fatal(err)
				}
				return event
			}
			source := func(kind string, fields map[string]any) Event {
				t.Helper()
				fields["kind"] = kind
				return appendEvent(EventUserMessage, map[string]any{"source": fields})
			}
			source("user", map[string]any{"clientTimeZone": "Europe/Paris"})
			change := InstructionChange{Action: "set", Scope: "subdir", Path: "subdir/AGENTS.md", Digest: "v1"}
			baseline := source(InstructionSourceKind, map[string]any{
				"baseline": true, "baselineIdentity": "repo", "changes": []InstructionChange{change},
			})
			entries := []SkillCatalogEntry{{Name: "review", Description: "Review changes"}}
			catalog := source(SkillCatalogSourceKind, map[string]any{"entries": entries})
			source(SkillCatalogSourceKind, map[string]any{"entries": "malformed"})
			read := func(visible bool, want InstructionChange) {
				t.Helper()
				instructions, err := s.ReadInstructionContext(ctx)
				if err != nil {
					t.Fatal(err)
				}
				if instructions.BaselineIdentity != "repo" || instructions.BaselineVisible != visible ||
					instructions.Files[want.Scope] != want || !reflect.DeepEqual(instructions.ScopeOrder, []string{want.Scope}) {
					t.Fatalf("instruction state: %+v", instructions)
				}
				skills, err := s.ReadSkillCatalogContext(ctx)
				if err != nil || !skills.Published || skills.Visible != visible || skills.Digest != SkillCatalogDigest(entries, false) {
					t.Fatalf("skill catalog: %+v, %v", skills, err)
				}
			}
			read(true, change)
			// A current projection may append new source rows but may not
			// replay rows it has already consumed.
			if _, err := s.index.db.Exec(`CREATE TRIGGER reject_context_replay BEFORE INSERT ON context_message_source
				WHEN NEW.seq<=` + strconv.FormatInt(catalog.Seq, 10) + ` BEGIN SELECT RAISE(ABORT,'replayed old context'); END`); err != nil {
				t.Fatal(err)
			}
			turn, err := s.Append(EventTurnStart, map[string]int{"turn": 1})
			if err != nil {
				t.Fatal(err)
			}
			first := source("user", map[string]any{"clientTimeZone": "Asia/Shanghai"})
			second := source("user", map[string]any{"clientTimeZone": "America/New_York"})
			last := source("user", map[string]any{"clientTimeZone": "Asia/Shanghai"})
			timeMessage := source("time-context", map[string]any{})
			change.Digest = "v2"
			source(InstructionSourceKind, map[string]any{"changes": []InstructionChange{change}})
			if _, err := s.AppendReplacing(EventUserMessage, []byte(`{"content":[]}`), SeqRange{Start: baseline.Seq, End: catalog.Seq}); err != nil {
				t.Fatal(err)
			}
			read(false, change)
			gotTurn, zones, err := s.ContextTurnZones(ctx)
			if err != nil || gotTurn != turn.Seq || !reflect.DeepEqual(zones, []string{"Asia/Shanghai", "America/New_York"}) {
				t.Fatalf("turn zones: %v %v %v", gotTurn, zones, err)
			}
			var direct []int64
			err = s.WalkSourcedUserMessages(ctx, "user", second.Seq, func(event Event) error {
				direct = append(direct, event.Seq)
				return nil
			})
			if err != nil || !reflect.DeepEqual(direct, []int64{second.Seq, last.Seq}) {
				t.Fatalf("current input: %v %v (earlier input %d)", direct, err, first.Seq)
			}
			if seq, timestamp, err := s.LatestContextSource(ctx, "time-context"); err != nil || seq != timeMessage.Seq || timestamp != timeMessage.Time {
				t.Fatalf("clock: %v %v %v", seq, timestamp, err)
			}
			if _, err := s.index.db.Exec(`DROP TRIGGER reject_context_replay;
				UPDATE context_injection_ready SET version=0; DELETE FROM context_message_source; DELETE FROM context_instruction_scope`); err != nil {
				t.Fatal(err)
			}
			read(false, change)
			if err := os.RemoveAll(filepath.Join(s.Dir(), "sink")); err != nil {
				t.Fatal(err)
			}
			read(false, change)
		})
	}
}
