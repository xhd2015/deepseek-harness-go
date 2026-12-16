package session

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"
)

func (s *Session) syncIndexLocked(ctx context.Context) error {
	if s.closed {
		return fmt.Errorf("session: log is closed")
	}
	info, err := os.Stat(s.index.path)
	if err != nil && !os.IsNotExist(err) {
		return err
	}
	if info == nil || !os.SameFile(info, s.index.identity) {
		if err := s.index.db.Close(); err != nil {
			return err
		}
		replacement, err := openLogIndex(s.index.reader.artifact.path, s.compression, s.store.sessionBytes, s.store.readSlots)
		if err != nil {
			return err
		}
		s.index = replacement
	}
	snapshot, err := s.index.sync(ctx, s.ID())
	if err != nil {
		return err
	}
	s.torn = !snapshot.CaughtUp
	if !s.writable || snapshot.LastSeq > s.lastSeq {
		s.lastSeq = snapshot.LastSeq
	}
	return nil
}

// ReadEvents reads the requested event types through the current durable cursor.
func (s *Session) ReadEvents(ctx context.Context, types ...string) ([]Event, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.readEventsLocked(ctx, -1, false, types, s.store.sessionBytes/2)
}

// ReadModelContextEvents resolves the active context within an optional span.
func (s *Session) ReadModelContextEvents(ctx context.Context, span SeqRange, types ...string) ([]Event, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return nil, err
	}
	s.lastAccess = time.Now()
	query, args := modelContextQuery(s.lastSeq, span, types)
	return s.collectLocked(ctx, query, args, s.store.sessionBytes/2)
}

// WalkModelContextEvents walks the active context without keeping a second
// slice of event bodies. The callback must not call back into the session.
func (s *Session) WalkModelContextEvents(ctx context.Context, span SeqRange, visit func(Event) error, types ...string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return err
	}
	s.lastAccess = time.Now()
	query, args := modelContextQuery(s.lastSeq, span, types)
	return s.index.walk(ctx, query, args, func(event Event, _ int64) error { return visit(event) })
}

func modelContextQuery(through int64, span SeqRange, types []string) (string, []any) {
	if span == (SeqRange{}) {
		return eventQuery(through, true, types)
	}
	query := eventLocations + ` WHERE context_order BETWEEN
		(SELECT context_order FROM event WHERE seq=?)
		AND (SELECT context_order FROM event WHERE seq=?)`
	args := []any{span.Start, span.End}
	if len(types) != 0 {
		query += " AND type IN (?" + strings.Repeat(",?", len(types)-1) + ")"
		for _, kind := range types {
			args = append(args, kind)
		}
	}
	return query + " ORDER BY context_order", args
}

// MaterializeLimit is the byte allowance for one assembled session result.
func (s *Session) MaterializeLimit() int {
	return s.store.sessionBytes / 2
}

func (s *Session) readEventsLocked(ctx context.Context, through int64, surface bool, types []string, limit int) ([]Event, error) {
	if err := s.syncIndexLocked(ctx); err != nil {
		return nil, err
	}
	s.lastAccess = time.Now()
	if through < 0 {
		through = s.lastSeq
	}
	query, args := eventQuery(through, surface, types)
	return s.collectLocked(ctx, query, args, limit)
}

func (s *Session) collectLocked(ctx context.Context, query string, args []any, limit int) ([]Event, error) {
	var used int64
	events := make([]Event, 0)
	err := s.index.walk(ctx, query, args, func(event Event, length int64) error {
		used += length + 128
		if limit > 0 && used > int64(limit) {
			return ErrReadBudget
		}
		events = append(events, event)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return events, nil
}

var stopVisit = errors.New("stop session visit")

// FindEvent returns the newest durable event of the specified type at or
// before through for which match returns true. A negative through uses the
// current cursor. The matcher must not call back into the session.
func (s *Session) FindEvent(ctx context.Context, kind string, through int64, match func(Event) bool) (Event, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return Event{}, false, err
	}
	s.lastAccess = time.Now()
	if through < 0 {
		through = s.lastSeq
	}
	var result Event
	query, args := eventLocations+" WHERE seq<=?", []any{through}
	if kind != "" {
		query += " AND type=?"
		args = append(args, kind)
	}
	err := s.index.walk(ctx, query+" ORDER BY seq DESC", args, func(event Event, _ int64) error {
		if match == nil || match(event) {
			result = event
			return stopVisit
		}
		return nil
	})
	if errors.Is(err, stopVisit) {
		return result, true, nil
	}
	return Event{}, false, err
}

// OnModelContext reports whether the indexed event survives all replacements.
func (s *Session) OnModelContext(ctx context.Context, seq int64) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return false, err
	}
	s.lastAccess = time.Now()
	var present bool
	err := s.index.db.QueryRowContext(ctx, "SELECT context_order IS NOT NULL FROM event WHERE seq=?", seq).Scan(&present)
	if err == sql.ErrNoRows {
		return false, nil
	}
	return present, err
}

// WalkEvents reads each matching event in sequence and releases its buffers
// before the next one. A callback error stops the walk.
func (s *Session) WalkEvents(ctx context.Context, visit func(Event) error, types ...string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return err
	}
	s.lastAccess = time.Now()
	query, args := eventQuery(s.lastSeq, false, types)
	return s.index.walk(ctx, query, args, func(event Event, _ int64) error { return visit(event) })
}

// HasModelContext reports whether there is any active context event without
// decoding its payload.
func (s *Session) HasModelContext(ctx context.Context) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return false, err
	}
	s.lastAccess = time.Now()
	var exists bool
	err := s.index.db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM event WHERE context_order IS NOT NULL)").Scan(&exists)
	return exists, err
}

// LatestMessageTime returns the maximum recorded conversation timestamp through
// the given sequence. A negative value includes the whole committed log.
func (s *Session) LatestMessageTime(ctx context.Context, through int64) (int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return 0, err
	}
	s.lastAccess = time.Now()
	if through < 0 {
		through = s.lastSeq
	}
	var latest int64
	err := s.index.db.QueryRowContext(ctx, "SELECT COALESCE(MAX(time),0) FROM event WHERE seq<=? AND type IN (?,?,?)",
		through, EventUserMessage, EventAssistantMessage, EventToolResult).Scan(&latest)
	return latest, err
}

// WalkThrough streams an inclusive committed prefix in sequence order.
func (s *Session) WalkThrough(ctx context.Context, through int64, visit func(Event) error) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return err
	}
	s.lastAccess = time.Now()
	query, args := eventQuery(through, false, nil)
	return s.index.walk(ctx, query, args, func(event Event, _ int64) error { return visit(event) })
}

// LatestTurnBoundary returns the newest turn/start or turn/end event. An
// empty session has no boundary and returns the zero event.
func (s *Session) LatestTurnBoundary(ctx context.Context) (Event, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return Event{}, err
	}
	s.lastAccess = time.Now()
	events, err := s.collectLocked(ctx, eventLocations+" WHERE type IN (?,?) ORDER BY seq DESC LIMIT 1",
		[]any{EventTurnStart, EventTurnEnd}, s.MaterializeLimit())
	if err != nil || len(events) == 0 {
		return Event{}, err
	}
	return events[0], nil
}

// OpenTurnClosers reads only the unfinished turn and preserves its repair order.
func (s *Session) OpenTurnClosers(ctx context.Context, cause string) ([]Event, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return nil, err
	}
	s.lastAccess = time.Now()
	var seq int64
	var kind string
	err := s.index.db.QueryRowContext(ctx, "SELECT seq,type FROM event WHERE type IN (?,?) ORDER BY seq DESC LIMIT 1",
		EventTurnStart, EventTurnEnd).Scan(&seq, &kind)
	if err == sql.ErrNoRows || err == nil && kind == EventTurnEnd {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	recovery := newTurnRecovery(cause)
	err = s.index.walk(ctx, eventLocations+" WHERE seq>=? AND type IN (?,?,?,?,?,?) ORDER BY seq",
		[]any{seq, EventTurnStart, EventStepStart, EventStepEnd, EventAssistantMessage, EventToolCall, EventToolResult},
		func(event Event, _ int64) error { recovery.observe(event); return nil })
	if err != nil {
		return nil, err
	}
	if recovery.last.Seq != s.lastSeq {
		if err := s.index.db.QueryRowContext(ctx, "SELECT seq,time FROM event WHERE seq=?", s.lastSeq).
			Scan(&recovery.last.Seq, &recovery.last.Time); err != nil {
			return nil, err
		}
		recovery.observe(recovery.last)
	}
	return recovery.closers(), nil
}

// ModelContextSeqs reads only the ordered sequence numbers in a context span.
func (s *Session) ModelContextSeqs(ctx context.Context, span SeqRange) ([]int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return nil, err
	}
	s.lastAccess = time.Now()
	rows, err := s.index.db.QueryContext(ctx, `SELECT seq FROM event WHERE context_order BETWEEN
		(SELECT context_order FROM event WHERE seq=?)
		AND (SELECT context_order FROM event WHERE seq=?) ORDER BY context_order`, span.Start, span.End)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var seqs []int64
	for rows.Next() {
		var seq int64
		if err := rows.Scan(&seq); err != nil {
			return nil, err
		}
		if len(seqs) >= s.MaterializeLimit()/8 {
			return nil, ErrReadBudget
		}
		seqs = append(seqs, seq)
	}
	return seqs, rows.Err()
}

// IsMessageSeq reports whether a durable sequence identifies a message.
func (s *Session) IsMessageSeq(ctx context.Context, seq int64) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return false, err
	}
	s.lastAccess = time.Now()
	var present bool
	err := s.index.db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM event WHERE seq=? AND message=1)", seq).Scan(&present)
	return present, err
}

// ThinkingCapState folds the continuation policy without keeping historical
// assistant bodies in a slice.
func (s *Session) ThinkingCapState(ctx context.Context) (ThinkingCapAutoContinueState, error) {
	var state ThinkingCapAutoContinueState
	baseline, err := s.IndexBaseline(ctx)
	if err != nil {
		return state, err
	}
	if enabled, _ := baseline.Values[ThinkingCapProjectionKey].(bool); !enabled {
		return state, nil
	}
	err = s.WalkEvents(ctx, func(event Event) error {
		state.observe(event)
		return nil
	}, ThinkingCapAutoContinueEvent, EventAssistantMessage, EventTurnEnd, EventUserMessage)
	return state, err
}
