package session

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestDiskProjectionSurvivesIdleEvictionAndRestart(t *testing.T) {
	for _, encoding := range []Compression{CompressionNone, CompressionZstd} {
		t.Run(string(encoding), func(t *testing.T) {
			ctx := t.Context()
			root := t.TempDir()
			store, err := NewStoreWithConfig(Config{Root: root, Compression: encoding})
			if err != nil {
				t.Fatal(err)
			}
			defer store.Close()
			sess, err := store.Create(t.TempDir(), "")
			if err != nil {
				t.Fatal(err)
			}
			for _, id := range []string{"first", "second", "tail"} {
				if _, err := sess.AppendSurface(EventUserMessage, map[string]string{"id": id}); err != nil {
					t.Fatal(err)
				}
			}
			replacement, err := sess.AppendReplacing(EventUserMessage, []byte(`{"id":"summary"}`), SeqRange{Start: 0, End: 1})
			if err != nil {
				t.Fatal(err)
			}
			want := fmt.Sprintf("[%d 2]", replacement.Seq)
			check := func(s *Session) {
				t.Helper()
				got, err := s.ReadModelContextEvents(ctx, SeqRange{})
				if err != nil {
					t.Fatal(err)
				}
				var seqs []int64
				for _, event := range got {
					seqs = append(seqs, event.Seq)
				}
				if fmt.Sprint(seqs) != want {
					t.Fatalf("context %v, want %s", seqs, want)
				}
			}
			check(sess)
			id := sess.ID()
			index := filepath.Join(sess.Dir(), "sink", "session-index-v3.sqlite")
			if _, err := os.Stat(index); err != nil {
				t.Fatal(err)
			}

			sess.mu.Lock()
			sess.lastAccess = time.Now().Add(-11 * time.Minute)
			sess.mu.Unlock()
			store.mu.Lock()
			store.idleTimer.Stop()
			store.mu.Unlock()
			store.sweepIdle()
			if store.IsOpen(id) {
				t.Fatal("idle session handle was kept")
			}
			if _, err := os.Stat(index); err != nil {
				t.Fatal("eviction removed the disk projection", err)
			}
			reopened, err := store.Open(id)
			if err != nil {
				t.Fatal(err)
			}
			check(reopened)
			if stats := reopened.index.bus.Stats(); stats.BytesRead != 0 {
				t.Fatalf("warm reopen read %d event bytes", stats.BytesRead)
			}
			if err := store.Close(); err != nil {
				t.Fatal(err)
			}
			restarted, err := NewStore(root)
			if err != nil {
				t.Fatal(err)
			}
			defer restarted.Close()
			warm, err := restarted.Open(id)
			if err != nil {
				t.Fatal(err)
			}
			check(warm)
			if stats := warm.index.bus.Stats(); stats.BytesRead != 0 {
				t.Fatalf("restart read %d event bytes", stats.BytesRead)
			}
			if _, err := warm.Append(EventSessionTitle, map[string]string{"title": "new tail"}); err != nil {
				t.Fatal(err)
			}
			baseline, err := warm.IndexBaseline(ctx)
			if err != nil || baseline.Values["title"] != "new tail" {
				t.Fatalf("baseline %#v, %v", baseline, err)
			}
			if stats := warm.index.bus.Stats(); stats.BytesRead <= 0 || stats.BytesRead > 1024 {
				t.Fatalf("append read %d bytes, want only its tail", stats.BytesRead)
			}
		})
	}
}

func TestIndexedReaderPagesLargeLogWithinBudget(t *testing.T) {
	ctx := context.Background()
	store, err := NewStoreWithConfig(Config{Root: t.TempDir(), SessionBytes: 4 << 20})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	sess, err := store.Create(t.TempDir(), "")
	if err != nil {
		t.Fatal(err)
	}
	sent := strings.Repeat("x", 640<<10)
	for i := 0; i < 5; i++ {
		if _, err := sess.AppendSurface(EventUserMessage, map[string]string{"text": sent}); err != nil {
			t.Fatal(err)
		}
		if _, err := sess.Append(EventTurnEnd, map[string]any{"turn": i}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := sess.ReadEvents(ctx); !errors.Is(err, ErrReadBudget) {
		t.Fatalf("unbounded read error %v", err)
	}
	window, err := sess.ReadPage(ctx, PageRequest{ThroughSeq: sess.LastSeq(), MaxMessages: 1})
	if err != nil || !window.HasMore || len(window.Records) != 2 || window.Records[0].Seq != 8 {
		t.Fatalf("page contains %d records, hasMore=%t, err=%v", len(window.Records), window.HasMore, err)
	}
}
