package session

import (
	"context"
	"database/sql"
	"time"
)

// ReadPage reads a turn-aligned window without hydrating earlier events.
func (s *Session) ReadPage(ctx context.Context, req PageRequest) (Page, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return Page{}, err
	}
	s.lastAccess = time.Now()
	return s.readPageLocked(ctx, req)
}

func (s *Session) readPageLocked(ctx context.Context, req PageRequest) (Page, error) {
	through := min(req.ThroughSeq, s.lastSeq)
	if req.BeforeSeq != nil {
		if *req.BeforeSeq <= 0 {
			return Page{Records: []Event{}}, nil
		}
		through = min(through, *req.BeforeSeq-1)
	}
	if through < 0 {
		return Page{Records: []Event{}}, nil
	}
	db := s.index.db
	start := int64(0)
	messageCount := req.MaxMessages
	if req.TurnWindow != nil && req.MaxMessages > 0 {
		messageCount = max(messageCount, req.TurnWindow.MinMessages)
	}
	if messageCount > 0 {
		err := db.QueryRowContext(ctx, "SELECT seq FROM event WHERE seq<=? AND message=1 ORDER BY seq DESC LIMIT 1 OFFSET ?", through, messageCount-1).Scan(&start)
		if err != nil && err != sql.ErrNoRows {
			return Page{}, err
		}
		if window := req.TurnWindow; start > 0 && window != nil && window.MinTurns > 0 {
			var turn int64
			err := db.QueryRowContext(ctx, "SELECT seq FROM event WHERE seq<=? AND type=? ORDER BY seq DESC LIMIT 1 OFFSET ?", through, EventTurnStart, window.MinTurns-1).Scan(&turn)
			if err != nil && err != sql.ErrNoRows {
				return Page{}, err
			}
			start = min(start, turn)
		}
		if start > 0 {
			if err := db.QueryRowContext(ctx, "SELECT COALESCE(MAX(seq)+1,0) FROM event WHERE seq<? AND type=?", start, EventTurnEnd).Scan(&start); err != nil {
				return Page{}, err
			}
		}
	}
	// Keep a bounded suffix when a caller asks for an unbounded page, or
	// when the requested number of complete turns exceeds the byte budget.
	limit := s.store.sessionBytes / 4
	var size int64
	if err := db.QueryRowContext(ctx, "SELECT COALESCE(SUM(length+128),0) FROM event WHERE seq BETWEEN ? AND ?", start, through).Scan(&size); err != nil {
		return Page{}, err
	}
	var firstOver sql.NullInt64
	if size > int64(limit) {
		err := db.QueryRowContext(ctx, `
		SELECT MAX(seq) FROM (
			SELECT seq, SUM(length+128) OVER (ORDER BY seq DESC) AS used
			FROM event WHERE seq BETWEEN ? AND ?
		) WHERE used > ?`, start, through, limit).Scan(&firstOver)
		if err != nil {
			return Page{}, err
		}
	}
	if firstOver.Valid {
		var boundary sql.NullInt64
		err := db.QueryRowContext(ctx, "SELECT MIN(seq)+1 FROM event WHERE seq BETWEEN ? AND ? AND type=?", firstOver.Int64, through-1, EventTurnEnd).Scan(&boundary)
		if err != nil {
			return Page{}, err
		}
		if boundary.Valid {
			start = boundary.Int64
		} else if firstOver.Int64 < through {
			// This one turn is larger than the storage budget. Resume from
			// the first returned seq on the next page.
			start = firstOver.Int64 + 1
		} else {
			return Page{}, ErrReadBudget
		}
	}
	records, err := s.collectLocked(ctx, eventLocations+" WHERE seq BETWEEN ? AND ? ORDER BY seq", []any{start, through}, limit)
	return Page{Records: records, HasMore: start > 0}, err
}

// IndexBaseline returns the derived projection at the current durable cursor.
func (s *Session) IndexBaseline(ctx context.Context) (ProjectionBaseline, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return ProjectionBaseline{}, err
	}
	return s.indexBaselineLocked()
}

func (s *Session) indexBaselineLocked() (ProjectionBaseline, error) {
	var raw []byte
	if err := s.index.db.QueryRow("SELECT baseline FROM checkpoint WHERE id=1").Scan(&raw); err != nil {
		return ProjectionBaseline{}, err
	}
	fold, err := decodeBaseline(raw)
	if err != nil {
		return ProjectionBaseline{}, err
	}
	return fold.value(s.lastSeq), nil
}

// FollowPage reads the bounded initial page and installs its live tail at the
// same committed cursor.
func (s *Session) FollowPage(ctx context.Context, req PageRequest) (Page, ProjectionBaseline, AssistantStreamBaseline, <-chan FeedItem, func(), error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return Page{}, ProjectionBaseline{}, AssistantStreamBaseline{}, nil, nil, err
	}
	s.lastAccess = time.Now()
	req.ThroughSeq = s.lastSeq
	page, err := s.readPageLocked(ctx, req)
	if err != nil {
		return Page{}, ProjectionBaseline{}, AssistantStreamBaseline{}, nil, nil, err
	}
	baseline, err := s.indexBaselineLocked()
	if err != nil {
		return Page{}, ProjectionBaseline{}, AssistantStreamBaseline{}, nil, nil, err
	}
	assistant := s.assistantBaselineLocked()
	live, cancel := s.followLocked()
	return page, baseline, assistant, live, cancel, nil
}
