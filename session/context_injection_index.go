package session

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"os"
	"time"
)

const contextInjectionVersion = 1

const contextInjectionSchema = `
CREATE TABLE IF NOT EXISTS context_injection_ready (id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL, cursor BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS context_message_source (
	seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, zone TEXT NOT NULL, baseline INTEGER NOT NULL, identity TEXT NOT NULL, catalog_digest TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS context_source_by_kind ON context_message_source(kind,seq);
CREATE TABLE IF NOT EXISTS context_instruction_scope (
	scope TEXT PRIMARY KEY, first_seq INTEGER NOT NULL, first_position INTEGER NOT NULL,
	action TEXT NOT NULL, path TEXT NOT NULL, digest TEXT NOT NULL, active INTEGER NOT NULL
);
`

const clearContextInjection = `DELETE FROM context_injection_ready; DELETE FROM context_message_source; DELETE FROM context_instruction_scope;`

const contextInjectionReady = `SELECT EXISTS(SELECT 1 FROM context_injection_ready r
	JOIN checkpoint c ON c.id=1 AND c.value=r.cursor WHERE r.id=1 AND r.version=?)`

const markContextInjection = `INSERT INTO context_injection_ready(id,version,cursor) VALUES(1,?,?)
	ON CONFLICT(id) DO UPDATE SET version=excluded.version,cursor=excluded.cursor`

// InstructionSourceKind identifies workspace instruction messages.
const InstructionSourceKind = "agent-instructions"

// InstructionChange is one workspace instruction transition recorded in a user message.
type InstructionChange struct {
	Action string `json:"action"`
	Scope  string `json:"scope"`
	Path   string `json:"path"`
	Digest string `json:"digest,omitempty"`
}

func cacheContextMessageSource(tx *sql.Tx, event Event) error {
	var message struct {
		Source map[string]json.RawMessage `json:"source"`
	}
	if json.Unmarshal(event.Data, &message) != nil {
		return nil
	}
	var kind string
	if json.Unmarshal(message.Source["kind"], &kind) != nil || kind == "" {
		return nil
	}
	var zone, identity, catalogDigest string
	var baseline bool
	switch kind {
	case "user":
		_ = json.Unmarshal(message.Source["clientTimeZone"], &zone)
	case SkillCatalogSourceKind:
		catalogDigest = recordedSkillCatalogDigest(message.Source)
	case InstructionSourceKind:
		_ = json.Unmarshal(message.Source["baseline"], &baseline)
		_ = json.Unmarshal(message.Source["baselineIdentity"], &identity)
	}
	if _, err := tx.Exec("INSERT INTO context_message_source(seq,kind,zone,baseline,identity,catalog_digest) VALUES(?,?,?,?,?,?)",
		event.Seq, kind, zone, baseline, identity, catalogDigest); err != nil {
		return err
	}
	if kind != InstructionSourceKind {
		return nil
	}
	var changes []InstructionChange
	if json.Unmarshal(message.Source["changes"], &changes) != nil {
		return nil
	}
	for position, change := range changes {
		if change.Action == "remove" {
			if _, err := tx.Exec("UPDATE context_instruction_scope SET active=0 WHERE scope=?", change.Scope); err != nil {
				return err
			}
			continue
		}
		// Keep discovery order so a removed file can be found again at the same
		// precedence if it returns.
		if _, err := tx.Exec(`INSERT INTO context_instruction_scope(scope,first_seq,first_position,action,path,digest,active)
			VALUES(?,?,?,?,?,?,1) ON CONFLICT(scope) DO UPDATE SET action=excluded.action,path=excluded.path,digest=excluded.digest,active=1`,
			change.Scope, event.Seq, position, change.Action, change.Path, change.Digest); err != nil {
			return err
		}
	}
	return nil
}

func (i *logIndex) ensureContextInjection(ctx context.Context) error {
	var ready bool
	if err := i.db.QueryRowContext(ctx, contextInjectionReady, contextInjectionVersion).Scan(&ready); err != nil || ready {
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
	if err := tx.QueryRowContext(ctx, contextInjectionReady, contextInjectionVersion).Scan(&ready); err != nil || ready {
		return err
	}
	var cursor []byte
	if err := tx.QueryRowContext(ctx, "SELECT value FROM checkpoint WHERE id=1").Scan(&cursor); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, clearContextInjection); err != nil {
		return err
	}
	file, err := os.Open(i.reader.artifact.path)
	if err != nil {
		return err
	}
	reader := payloadReader{artifactReader: i.reader, file: file}
	defer reader.close()
	rows, err := tx.QueryContext(ctx, eventLocations+" WHERE type=? ORDER BY seq", EventUserMessage)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var row indexedRow
		if err := rows.Scan(&row.seq, &row.offset, &row.frameEnd, &row.line, &row.length); err != nil {
			return err
		}
		event, err := reader.read(row)
		if err != nil {
			return fmt.Errorf("session: rebuild context injection at seq %d: %w", row.seq, err)
		}
		if err := cacheContextMessageSource(tx, event); err != nil {
			return err
		}
	}
	if err := rows.Err(); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, markContextInjection, contextInjectionVersion, cursor); err != nil {
		return err
	}
	return tx.Commit()
}

func (s *Session) syncContextInjectionLocked(ctx context.Context) error {
	if err := s.syncIndexLocked(ctx); err != nil {
		return err
	}
	s.lastAccess = time.Now()
	return s.index.ensureContextInjection(ctx)
}

const sourcedMessageLocations = `SELECT e.seq,e.offset,e.frame_end,e.line,e.length
	FROM context_message_source m JOIN event e ON e.seq=m.seq WHERE m.kind=?`

// WalkSourcedUserMessages visits messages of one source kind at or after from in log order.
func (s *Session) WalkSourcedUserMessages(ctx context.Context, kind string, from int64, visit func(Event) error) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncContextInjectionLocked(ctx); err != nil {
		return err
	}
	return s.index.walk(ctx, sourcedMessageLocations+" AND m.seq>=? ORDER BY m.seq", []any{kind, from},
		func(event Event, _ int64) error { return visit(event) })
}

// FindSourcedUserMessage returns the newest message of kind and its current model-context membership.
func (s *Session) FindSourcedUserMessage(ctx context.Context, kind string) (event Event, found, visible bool, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err = s.syncContextInjectionLocked(ctx); err != nil {
		return
	}
	err = s.index.walk(ctx, sourcedMessageLocations+" ORDER BY m.seq DESC LIMIT 1", []any{kind}, func(candidate Event, _ int64) error {
		event = candidate
		found = true
		return nil
	})
	if err != nil || !found {
		return
	}
	err = s.index.db.QueryRowContext(ctx, "SELECT context_order IS NOT NULL FROM event WHERE seq=?", event.Seq).Scan(&visible)
	return
}

// InstructionContext holds the instruction scopes already introduced in the log.
type InstructionContext struct {
	BaselineIdentity string
	BaselineVisible  bool
	Files            map[string]InstructionChange
	ScopeOrder       []string
}

// ReadInstructionContext returns the known instruction scopes and whether the latest baseline survived compaction.
func (s *Session) ReadInstructionContext(ctx context.Context) (InstructionContext, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var state InstructionContext
	if err := s.syncContextInjectionLocked(ctx); err != nil {
		return state, err
	}
	if err := s.index.db.QueryRowContext(ctx, `SELECT
		COALESCE((SELECT identity FROM context_message_source WHERE kind=? AND identity<>'' ORDER BY seq DESC LIMIT 1),''),
		COALESCE((SELECT e.context_order IS NOT NULL FROM context_message_source m JOIN event e ON e.seq=m.seq
			WHERE m.kind=? AND m.baseline=1 ORDER BY m.seq DESC LIMIT 1),0)`,
		InstructionSourceKind, InstructionSourceKind).Scan(&state.BaselineIdentity, &state.BaselineVisible); err != nil {
		return state, err
	}
	rows, err := s.index.db.QueryContext(ctx, "SELECT scope,action,path,digest,active FROM context_instruction_scope ORDER BY first_seq,first_position")
	if err != nil {
		return state, err
	}
	defer rows.Close()
	state.Files = make(map[string]InstructionChange)
	budget := s.MaterializeLimit()
	for rows.Next() {
		var change InstructionChange
		var active bool
		if err := rows.Scan(&change.Scope, &change.Action, &change.Path, &change.Digest, &active); err != nil {
			return InstructionContext{}, err
		}
		budget -= 128 + len(change.Scope) + len(change.Action) + len(change.Path) + len(change.Digest)
		if budget < 0 {
			return InstructionContext{}, fmt.Errorf("session: instruction context: %w", ErrReadBudget)
		}
		state.ScopeOrder = append(state.ScopeOrder, change.Scope)
		if active {
			state.Files[change.Scope] = change
		}
	}
	return state, rows.Err()
}

// LatestContextSource returns the sequence and timestamp of the latest message of kind.
// An absent message has sequence -1.
func (s *Session) LatestContextSource(ctx context.Context, kind string) (int64, int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncContextInjectionLocked(ctx); err != nil {
		return -1, 0, err
	}
	var seq, timestamp int64
	err := s.index.db.QueryRowContext(ctx, `SELECT m.seq,e.time FROM context_message_source m
		JOIN event e ON e.seq=m.seq WHERE m.kind=? ORDER BY m.seq DESC LIMIT 1`, kind).Scan(&seq, &timestamp)
	if err == sql.ErrNoRows {
		return -1, 0, nil
	}
	return seq, timestamp, err
}

// ContextTurnZones returns the current turn's start sequence and distinct client zones in input order.
func (s *Session) ContextTurnZones(ctx context.Context) (int64, []string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncContextInjectionLocked(ctx); err != nil {
		return -1, nil, err
	}
	var turn int64
	if err := s.index.db.QueryRowContext(ctx, "SELECT COALESCE(MAX(seq),-1) FROM event WHERE type=?", EventTurnStart).Scan(&turn); err != nil || turn < 0 {
		return turn, nil, err
	}
	rows, err := s.index.db.QueryContext(ctx, `SELECT zone FROM context_message_source
		WHERE kind='user' AND seq>? AND zone<>'' GROUP BY zone ORDER BY MIN(seq)`, turn)
	if err != nil {
		return turn, nil, err
	}
	defer rows.Close()
	var zones []string
	budget := s.MaterializeLimit()
	for rows.Next() {
		var zone string
		if err := rows.Scan(&zone); err != nil {
			return turn, nil, err
		}
		budget -= len(zone) + 16
		if budget < 0 {
			return turn, nil, fmt.Errorf("session: context time zones: %w", ErrReadBudget)
		}
		zones = append(zones, zone)
	}
	return turn, zones, rows.Err()
}
