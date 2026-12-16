package session

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

func TestToolResultProjectionCatchesUpAndRebuilds(t *testing.T) {
	for _, encoding := range []Compression{CompressionNone, CompressionZstd} {
		t.Run(string(encoding), func(t *testing.T) {
			ctx := t.Context()
			root := t.TempDir()
			store, err := NewStoreWithConfig(Config{Root: root, Compression: encoding})
			if err != nil {
				t.Fatal(err)
			}
			defer store.Close()
			s, err := store.Create(t.TempDir(), "")
			if err != nil {
				t.Fatal(err)
			}
			first := appendIndexedToolCall(t, s)
			second := appendIndexedToolCall(t, s)
			result, err := s.AppendWithSource(EventToolResult, map[string]string{"text": "recorded"}, []int64{first, second})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := s.AppendReplacing(EventToolResult, json.RawMessage(`{"text":"pruned"}`),
				SeqRange{Start: result.Seq, End: result.Seq}); err != nil {
				t.Fatal(err)
			}
			check := func(s *Session, calls ...int64) {
				t.Helper()
				if err := s.AppendMissingToolResults(ctx, calls, unexpectedToolRecovery); err != nil {
					t.Fatal(err)
				}
			}
			check(s, second, first)
			// Keep the event checkpoint and discard the mapping as if a
			// previous binary indexed a newer log without maintaining it.
			if _, err := s.index.db.Exec("UPDATE tool_result_ready SET cursor=x'00'; DELETE FROM tool_result_source"); err != nil {
				t.Fatal(err)
			}
			third := appendIndexedToolCall(t, s)
			if _, err := s.AppendWithSource(EventToolResult, map[string]string{"text": "new"}, []int64{third}); err != nil {
				t.Fatal(err)
			}
			check(s, first, second, third)

			if err := store.Close(); err != nil {
				t.Fatal(err)
			}
			restarted, err := NewStore(root)
			if err != nil {
				t.Fatal(err)
			}
			defer restarted.Close()
			reopened, err := restarted.Open(s.ID())
			if err != nil {
				t.Fatal(err)
			}
			check(reopened, first, second, third)
			if err := os.RemoveAll(filepath.Join(reopened.Dir(), "sink")); err != nil {
				t.Fatal(err)
			}
			check(reopened, first, second, third)
		})
	}
}

func TestToolResultLookupUsesIndexAndSerializesRecovery(t *testing.T) {
	s := newIndexedToolSession(t)
	old := appendIndexedToolCall(t, s)
	if _, err := s.AppendWithSource(EventToolResult, map[string]string{"text": "old"}, []int64{old}); err != nil {
		t.Fatal(err)
	}
	missing := appendIndexedToolCall(t, s)
	if err := s.AppendMissingToolResults(t.Context(), []int64{old}, unexpectedToolRecovery); err != nil {
		t.Fatal(err)
	}
	// Any attempt to hydrate old result payloads now fails. Appending and
	// indexing the missing result must still succeed.
	if _, err := s.index.db.Exec("UPDATE event SET length=0 WHERE type=?", EventToolResult); err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	outcomes := make(chan error, 2)
	for range 2 {
		wg.Go(func() {
			outcomes <- s.AppendMissingToolResults(t.Context(), []int64{old, missing, missing}, toolRecoveryFixture)
		})
	}
	wg.Wait()
	close(outcomes)
	for err := range outcomes {
		if err != nil {
			t.Fatal(err)
		}
	}

	if err := s.AppendMissingToolResults(t.Context(), []int64{old, missing}, unexpectedToolRecovery); err != nil {
		t.Fatal(err)
	}
	var count int
	if err := s.index.db.QueryRow("SELECT count(*) FROM event WHERE type=?", EventToolResult).Scan(&count); err != nil {
		t.Fatal(err)
	}
	if count != 2 {
		t.Fatalf("got %d result events, want the old result and one recovery", count)
	}
}

func TestToolResultProjectionRollsBackWithCheckpoint(t *testing.T) {
	s := newIndexedToolSession(t)
	call := appendIndexedToolCall(t, s)
	if err := s.AppendMissingToolResults(t.Context(), []int64{call}, func(int64) (json.RawMessage, error) {
		return nil, errUnexpectedRecovery
	}); !errors.Is(err, errUnexpectedRecovery) {
		t.Fatal(err)
	}
	before, err := s.index.Load(s.ID())
	if err != nil {
		t.Fatal(err)
	}

	if _, err := s.AppendWithSource(EventToolResult, map[string]string{"text": "on disk"}, []int64{call}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.index.db.Exec(`CREATE TRIGGER fail_tool_result BEFORE INSERT ON tool_result_source
		BEGIN SELECT RAISE(ABORT, 'projection failed'); END`); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendMissingToolResults(t.Context(), []int64{call}, unexpectedToolRecovery); err == nil || errors.Is(err, errUnexpectedRecovery) {
		t.Fatalf("expected the projection error, got %v", err)
	}
	after, err := s.index.Load(s.ID())
	if err != nil || string(before) != string(after) {
		t.Fatalf("the failed projection advanced the checkpoint: %v", err)
	}
	if _, err := s.index.db.Exec("DROP TRIGGER fail_tool_result"); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendMissingToolResults(t.Context(), []int64{call}, unexpectedToolRecovery); err != nil {
		t.Fatal(err)
	}
}

func TestToolResultLookupRejectsTornTail(t *testing.T) {
	s := newIndexedToolSession(t)
	call := appendIndexedToolCall(t, s)
	if _, err := s.file.WriteString(`{"seq":`); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendMissingToolResults(t.Context(), []int64{call}, unexpectedToolRecovery); !errors.Is(err, errTornTail) {
		t.Fatalf("wanted an incomplete log error, got %v", err)
	}
}

func newIndexedToolSession(t *testing.T) *Session {
	t.Helper()
	store, err := NewStoreWithConfig(Config{Root: t.TempDir(), Compression: CompressionNone})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	s, err := store.Create(t.TempDir(), "")
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func appendIndexedToolCall(t *testing.T, s *Session) int64 {
	t.Helper()
	call, err := s.Append(EventToolCall, map[string]string{"callId": "reused-id"})
	if err != nil {
		t.Fatal(err)
	}
	return call.Seq
}

func toolRecoveryFixture(int64) (json.RawMessage, error) {
	return json.RawMessage(`{"text":"unknown outcome"}`), nil
}

var errUnexpectedRecovery = errors.New("unexpected fallback tool result")

func unexpectedToolRecovery(int64) (json.RawMessage, error) { return nil, errUnexpectedRecovery }
