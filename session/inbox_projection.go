package session

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"time"
)

const inboxSchema = `
CREATE TABLE IF NOT EXISTS inbox_projection (
	version INTEGER PRIMARY KEY, cursor BLOB NOT NULL, state BLOB,
	next_step INTEGER NOT NULL, fault TEXT NOT NULL
);
`

const inboxAtCursor = ` FROM inbox_projection p
	JOIN checkpoint c ON c.id=1 AND p.cursor=c.value WHERE p.version=1`

const advanceInboxCursor = `UPDATE inbox_projection SET cursor=? WHERE version=1
	AND cursor=(SELECT value FROM checkpoint WHERE id=1)`

func isInboxEvent(kind string) bool {
	switch kind {
	case EventAgentInboxSpliced, EventStepStart, EventTurnEnd, EventSessionEndSeed:
		return true
	default:
		return false
	}
}

// InboxState reads the durable queues and claims at the current session cursor.
func (s *Session) InboxState() (InboxState, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	ctx := context.Background()
	if err := s.syncInboxLocked(ctx); err != nil {
		return InboxState{}, err
	}
	projection, err := readInboxProjection(ctx, s.index.db, s.MaterializeLimit())
	if err != nil {
		return InboxState{}, err
	}
	if projection.fault != "" {
		return InboxState{}, errors.New(projection.fault)
	}
	return projection.state, nil
}

// InboxHasNextStep reports whether a steer is waiting at the current session
// cursor without materializing its message content.
func (s *Session) InboxHasNextStep() (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	ctx := context.Background()
	if err := s.syncInboxLocked(ctx); err != nil {
		return false, err
	}
	var count, size int
	var fault string
	if err := s.index.db.QueryRowContext(ctx, "SELECT p.next_step,COALESCE(length(p.state),0),p.fault"+inboxAtCursor).
		Scan(&count, &size, &fault); err != nil {
		return false, err
	}
	if fault != "" {
		return false, errors.New(fault)
	}
	if size > s.MaterializeLimit() {
		return false, fmt.Errorf("session: inbox projection: %w", ErrReadBudget)
	}
	return count != 0, nil
}

func (s *Session) syncInboxLocked(ctx context.Context) error {
	if err := s.syncIndexLocked(ctx); err != nil {
		return err
	}
	s.lastAccess = time.Now()
	return s.index.ensureInbox(ctx)
}

type inboxProjection struct {
	state InboxState
	fault string
}

type inboxQueryer interface {
	QueryRowContext(context.Context, string, ...any) *sql.Row
}

func readInboxProjection(ctx context.Context, db inboxQueryer, limit int) (inboxProjection, error) {
	var projection inboxProjection
	var raw []byte
	var size int
	if err := db.QueryRowContext(ctx, "SELECT CASE WHEN length(p.state)<=? THEN p.state END,COALESCE(length(p.state),0),p.fault"+inboxAtCursor, limit).
		Scan(&raw, &size, &projection.fault); err != nil {
		return inboxProjection{}, err
	}
	if size > limit {
		return inboxProjection{}, fmt.Errorf("session: inbox projection: %w", ErrReadBudget)
	}
	if len(raw) != 0 {
		if err := json.Unmarshal(raw, &projection.state); err != nil {
			return inboxProjection{}, fmt.Errorf("session: decode inbox projection: %w", err)
		}
	}
	return projection, nil
}

// advanceInbox updates an initialized projection in the same transaction as
// the new event offsets and log cursor.
func (i *logIndex) advanceInbox(tx *sql.Tx, cursor []byte, firstSeq int64, changed bool) error {
	ctx := context.Background()
	if !changed {
		_, err := tx.Exec(advanceInboxCursor, cursor)
		return err
	}
	limit := i.reader.budget / 2
	p, err := readInboxProjection(ctx, tx, limit)
	switch {
	case err == sql.ErrNoRows:
		return nil
	case errors.Is(err, ErrReadBudget):
		// Let the next inbox reader retry with its read budget. Other
		// session projections can still advance.
		return nil
	case err != nil:
		return err
	}
	if p.fault != "" {
		_, err := tx.Exec(advanceInboxCursor, cursor)
		return err
	}
	if err := i.foldInboxRows(ctx, tx, firstSeq, &p); err != nil {
		if errors.Is(err, ErrReadBudget) {
			return nil
		}
		return err
	}
	return p.save(ctx, tx, cursor, limit)
}

// ensureInbox replays just the inbox events on the first read of a session
// whose index does not have a usable inbox checkpoint.
func (i *logIndex) ensureInbox(ctx context.Context) error {
	const readyQuery = "SELECT EXISTS(SELECT 1" + inboxAtCursor + ")"
	var ready bool
	if err := i.db.QueryRowContext(ctx, readyQuery).Scan(&ready); err != nil || ready {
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
	if err := tx.QueryRowContext(ctx, readyQuery).Scan(&ready); err != nil || ready {
		return err
	}
	var cursor []byte
	if err := tx.QueryRowContext(ctx, "SELECT value FROM checkpoint WHERE id=1").Scan(&cursor); err != nil {
		return err
	}
	var p inboxProjection
	if err := i.foldInboxRows(ctx, tx, 0, &p); err != nil {
		return err
	}
	if err := p.save(ctx, tx, cursor, i.reader.budget/2); err != nil {
		return err
	}
	return tx.Commit()
}

func (i *logIndex) foldInboxRows(ctx context.Context, tx *sql.Tx, firstSeq int64, p *inboxProjection) error {
	rows, err := tx.QueryContext(ctx, `SELECT seq,offset,frame_end,line,length,type FROM event
		WHERE seq>=? AND type IN (?,?,?,?) ORDER BY seq`,
		firstSeq, EventAgentInboxSpliced, EventStepStart, EventTurnEnd, EventSessionEndSeed)
	if err != nil {
		return err
	}
	defer rows.Close()
	var payload *payloadReader
	defer func() {
		if payload != nil {
			payload.close()
		}
	}()
	for rows.Next() {
		var row indexedRow
		var kind string
		if err := rows.Scan(&row.seq, &row.offset, &row.frameEnd, &row.line, &row.length, &kind); err != nil {
			return err
		}
		event := Event{Seq: row.seq, Type: kind}
		if kind != EventStepStart {
			if payload == nil {
				file, err := os.Open(i.reader.artifact.path)
				if err != nil {
					return err
				}
				payload = &payloadReader{artifactReader: i.reader, file: file}
			}
			event, err = payload.read(row)
			if err != nil {
				return fmt.Errorf("session: read inbox event %d: %w", row.seq, err)
			}
		}
		if err := p.state.foldEvent(event); err != nil {
			p.fault = err.Error()
			p.state = InboxState{}
			return nil
		}
		// Only a splice can add bytes to the live state.
		if kind == EventAgentInboxSpliced {
			if _, err := p.encode(i.reader.budget / 2); err != nil {
				return err
			}
		}
	}
	return rows.Err()
}

func (p inboxProjection) encode(limit int) ([]byte, error) {
	if p.state.NextTurn == nil && p.state.NextStep == nil && p.state.Pending == nil && p.state.Interrupted == nil {
		return nil, nil
	}
	state, err := json.Marshal(p.state)
	if err != nil {
		return nil, err
	}
	if len(state) > limit {
		return nil, fmt.Errorf("session: inbox projection: %w", ErrReadBudget)
	}
	return state, nil
}

func (p inboxProjection) save(ctx context.Context, tx *sql.Tx, cursor []byte, limit int) error {
	state, err := p.encode(limit)
	if err != nil {
		return err
	}
	_, err = tx.ExecContext(ctx, `INSERT INTO inbox_projection(version,cursor,state,next_step,fault)
		VALUES(1,?,?,?,?) ON CONFLICT(version) DO UPDATE SET cursor=excluded.cursor,state=excluded.state,
		next_step=excluded.next_step,fault=excluded.fault`, cursor, state, len(p.state.NextStep), p.fault)
	return err
}
