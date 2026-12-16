package session

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"os"
)

const toolResultSchema = `
CREATE TABLE IF NOT EXISTS tool_result_source (call_seq INTEGER PRIMARY KEY, result_seq INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS tool_result_ready (version INTEGER PRIMARY KEY, cursor BLOB NOT NULL);
`

const toolResultsReady = `SELECT EXISTS(SELECT 1 FROM tool_result_ready r
	JOIN checkpoint c ON c.id=1 AND c.value=r.cursor WHERE r.version=1)`

const markToolResultsReady = `INSERT INTO tool_result_ready(version,cursor) VALUES(1,?)
	ON CONFLICT(version) DO UPDATE SET cursor=excluded.cursor`

func indexToolResult(tx *sql.Tx, seq int64, sources []int64) error {
	for _, source := range sources {
		if _, err := tx.Exec("INSERT OR IGNORE INTO tool_result_source(call_seq,result_seq) VALUES(?,?)", source, seq); err != nil {
			return err
		}
	}
	return nil
}

// toolResultSources decodes just the references in the event envelope.
func (r *payloadReader) toolResultSources(row indexedRow) ([]int64, error) {
	raw, err := r.readRaw(row)
	if err != nil {
		return nil, err
	}
	var envelope struct {
		SourceEventSeqs []int64 `json:"sourceEventSeqs"`
	}
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return nil, fmt.Errorf("session: read tool result sources at seq %d: %w", row.seq, err)
	}
	return envelope.SourceEventSeqs, nil
}

// ensureToolResultIndex backfills tool results when a checkpoint came from a
// reader that did not maintain this projection.
func (i *logIndex) ensureToolResultIndex(ctx context.Context) error {
	var ready bool
	if err := i.db.QueryRowContext(ctx, toolResultsReady).Scan(&ready); err != nil || ready {
		return err
	}
	if err := i.reserveReader(ctx); err != nil {
		return err
	}
	defer func() { <-i.readSlots }()
	tx, err := i.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if err := tx.QueryRowContext(ctx, toolResultsReady).Scan(&ready); err != nil || ready {
		return err
	}
	var checkpoint []byte
	if err := tx.QueryRowContext(ctx, "SELECT value FROM checkpoint WHERE id=1").Scan(&checkpoint); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, "DELETE FROM tool_result_source"); err != nil {
		return err
	}
	file, err := os.Open(i.reader.artifact.path)
	if err != nil {
		return err
	}
	payload := payloadReader{artifactReader: i.reader, file: file}
	defer payload.close()
	rows, err := tx.QueryContext(ctx, eventLocations+" WHERE type=? ORDER BY seq", EventToolResult)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var row indexedRow
		if err := rows.Scan(&row.seq, &row.offset, &row.frameEnd, &row.line, &row.length); err != nil {
			return err
		}
		sources, err := payload.toolResultSources(row)
		if err != nil {
			return err
		}
		if err := indexToolResult(tx, row.seq, sources); err != nil {
			return err
		}
	}
	if err := rows.Err(); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, markToolResultsReady, checkpoint); err != nil {
		return err
	}
	return tx.Commit()
}

func (i *logIndex) missingToolResults(ctx context.Context, calls []int64) ([]int64, error) {
	keys, err := json.Marshal(calls)
	if err != nil {
		return nil, err
	}
	rows, err := i.db.QueryContext(ctx, `SELECT DISTINCT requested.value, (`+toolResultsReady+`), r.call_seq IS NOT NULL
		FROM json_each(?) requested
		LEFT JOIN tool_result_source r ON r.call_seq=requested.value
		ORDER BY requested.value`, string(keys))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var missing []int64
	for rows.Next() {
		var call int64
		var ready, answered bool
		if err := rows.Scan(&call, &ready, &answered); err != nil {
			return nil, err
		}
		if !ready {
			return nil, fmt.Errorf("session: tool result index is behind the log checkpoint")
		}
		if !answered {
			missing = append(missing, call)
		}
	}
	return missing, rows.Err()
}

// AppendMissingToolResults appends a fallback only for calls whose result
// is absent from the caught-up log. makeResult runs under the write lock and
// must not call back into the session. The caller must stop the step on error.
func (s *Session) AppendMissingToolResults(ctx context.Context, calls []int64, makeResult func(int64) (json.RawMessage, error)) error {
	if len(calls) == 0 {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return err
	}
	if s.torn {
		return fmt.Errorf("session: cannot determine tool results after an incomplete record: %w", errTornTail)
	}
	if err := s.index.ensureToolResultIndex(ctx); err != nil {
		return err
	}
	missing, err := s.index.missingToolResults(ctx, calls)
	if err != nil {
		return err
	}
	for _, call := range missing {
		if err := ctx.Err(); err != nil {
			return err
		}
		data, err := makeResult(call)
		if err != nil {
			return err
		}
		// Preserve the existing one-result frames. A subsequent check can
		// recover any remaining calls after a partial write.
		if _, err := s.appendEventsLocked([]Event{{
			Type: EventToolResult, Data: data, SourceEventSeqs: []int64{call},
		}}); err != nil {
			return fmt.Errorf("session: recover result for call %d: %w", call, err)
		}
	}
	return nil
}
