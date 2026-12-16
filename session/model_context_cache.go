package session

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

const modelContextVersion = 2

const modelContextSchema = `
CREATE TABLE IF NOT EXISTS model_context_ready (version INTEGER PRIMARY KEY, cursor BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS model_context_item (seq INTEGER PRIMARY KEY, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS model_context_signed_replay (seq INTEGER PRIMARY KEY);
CREATE TRIGGER IF NOT EXISTS drop_model_context_signed_replay AFTER DELETE ON model_context_item
BEGIN
	DELETE FROM model_context_signed_replay WHERE seq=old.seq;
END;
CREATE TABLE IF NOT EXISTS model_context_attachment (seq INTEGER PRIMARY KEY, ids TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS model_context_attachment_ready (version INTEGER PRIMARY KEY, cursor BLOB NOT NULL);
CREATE TRIGGER IF NOT EXISTS drop_model_context_attachments AFTER DELETE ON model_context_item
BEGIN
	DELETE FROM model_context_attachment WHERE seq=old.seq;
END;
CREATE TABLE IF NOT EXISTS model_context_edit (seq INTEGER PRIMARY KEY, text TEXT NOT NULL, deleted INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS model_request_checkpoint (
	context_order INTEGER PRIMARY KEY, seed TEXT NOT NULL, open_tool_order INTEGER NOT NULL,
	digest TEXT NOT NULL, tokens INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS model_request_checkpoint_seed ON model_request_checkpoint(seed,context_order);
CREATE TABLE IF NOT EXISTS model_request_signed_decision (
	context_order INTEGER PRIMARY KEY, decision INTEGER NOT NULL CHECK(decision IN (1,2))
);
CREATE TABLE IF NOT EXISTS model_context_offload (
	seq INTEGER NOT NULL, image_index INTEGER NOT NULL, PRIMARY KEY(seq,image_index)
);
`

const modelContextReady = `SELECT EXISTS(SELECT 1 FROM model_context_ready r
	JOIN checkpoint c ON c.id=1 AND c.value=r.cursor WHERE r.version=?)`

const clearModelContext = `DELETE FROM model_context_ready; DELETE FROM model_context_signed_replay; DELETE FROM model_context_item; DELETE FROM model_context_edit; DELETE FROM model_context_offload; DELETE FROM model_request_checkpoint; DELETE FROM model_request_signed_decision; DELETE FROM model_context_attachment; DELETE FROM model_context_attachment_ready;`

func modelContextPayload(kind string) bool {
	return SurfaceType(kind) || kind == EventCompactionSummary
}

func modelContextInput(kind string) bool {
	return modelContextPayload(kind) || kind == EventMessageEdit || kind == EventImageOffload
}

type cachedModelMessage struct {
	Content    json.RawMessage `json:"content,omitempty"`
	ToolCallID string          `json:"toolCallId,omitempty"`
	IsError    bool            `json:"isError,omitempty"`
	Source     struct {
		CallID      string          `json:"callId,omitempty"`
		ReplayState json.RawMessage `json:"replayState,omitempty"`
	} `json:"source"`
}

func cacheModelContextEvent(tx *sql.Tx, event Event) error {
	switch event.Type {
	case EventMessageEdit:
		var body struct {
			Edits []struct {
				Seq     int64  `json:"seq"`
				Text    string `json:"text"`
				Deleted bool   `json:"deleted"`
			} `json:"edits"`
		}
		if json.Unmarshal(event.Data, &body) != nil {
			return nil
		}
		for _, edit := range body.Edits {
			if err := invalidateRequestCheckpointsAtSeq(tx, edit.Seq); err != nil {
				return err
			}
			if _, err := tx.Exec(`INSERT INTO model_context_edit(seq,text,deleted) VALUES(?,?,?)
				ON CONFLICT(seq) DO UPDATE SET text=excluded.text,deleted=deleted OR excluded.deleted`,
				edit.Seq, edit.Text, edit.Deleted); err != nil {
				return err
			}
		}
	case EventImageOffload:
		var body struct {
			Targets []struct {
				Seq     int64 `json:"seq"`
				Indexes []int `json:"imageIndexes"`
			} `json:"targets"`
		}
		if json.Unmarshal(event.Data, &body) != nil {
			return nil
		}
		for _, target := range body.Targets {
			if len(target.Indexes) == 0 {
				continue
			}
			if err := invalidateRequestCheckpointsAtSeq(tx, target.Seq); err != nil {
				return err
			}
			for _, index := range target.Indexes {
				if _, err := tx.Exec("INSERT OR IGNORE INTO model_context_offload(seq,image_index) VALUES(?,?)", target.Seq, index); err != nil {
					return err
				}
			}
		}
	default:
		payload := event.Data
		var signed bool
		if event.Type == EventAssistantMessage || event.Type == EventToolResult || event.Type == EventSystemMessage {
			var body struct {
				Turn    int64              `json:"turn,omitempty"`
				Step    int64              `json:"step,omitempty"`
				Message cachedModelMessage `json:"message"`
			}
			if json.Unmarshal(payload, &body) == nil {
				body.Message.Source.ReplayState, signed = cacheRequestReplay(body.Message.Source.ReplayState)
				payload, _ = json.Marshal(body)
			} else {
				// The model reader may still understand a payload whose envelope
				// metadata the cache couldn't decode.
				signed = true
			}
		}
		if _, err := tx.Exec("INSERT INTO model_context_item(seq,data) VALUES(?,?)", event.Seq, payload); err != nil {
			return err
		}
		if event.Type == EventAssistantMessage && signed {
			if _, err := tx.Exec("INSERT INTO model_context_signed_replay(seq) VALUES(?)", event.Seq); err != nil {
				return err
			}
		}
		return cacheModelContextAttachments(tx, event.Seq, event.Type, payload)
	}
	return nil
}

func cacheRequestReplay(raw json.RawMessage) (json.RawMessage, bool) {
	if len(raw) == 0 {
		return nil, false
	}
	var body struct {
		Response struct {
			Output       json.RawMessage `json:"output,omitempty"`
			PrefixDigest string          `json:"prefixDigest,omitempty"`
		} `json:"response"`
		Blocks []struct {
			Type      string `json:"type"`
			Signature string `json:"signature,omitempty"`
		} `json:"blocks,omitempty"`
	}
	if json.Unmarshal(raw, &body) != nil {
		return nil, false
	}
	encoded, _ := json.Marshal(body)
	for _, block := range body.Blocks {
		if block.Type == "reasoning" && block.Signature != "" {
			return encoded, true
		}
	}
	return encoded, false
}

// ensureModelContext upgrades an index whose log cursor predates the cache.
// Only active context rows and their edit and offload records need backfilling.
func (i *logIndex) ensureModelContext(ctx context.Context) error {
	var ready bool
	if err := i.db.QueryRowContext(ctx, modelContextReady, modelContextVersion).Scan(&ready); err != nil || ready {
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
	if err := tx.QueryRowContext(ctx, modelContextReady, modelContextVersion).Scan(&ready); err != nil || ready {
		return err
	}
	if _, err := tx.ExecContext(ctx, clearModelContext); err != nil {
		return err
	}
	file, err := os.Open(i.reader.artifact.path)
	if err != nil {
		return err
	}
	payload := payloadReader{artifactReader: i.reader, file: file}
	defer payload.close()
	rows, err := tx.QueryContext(ctx, eventLocations+` WHERE context_order IS NOT NULL OR type IN (?,?) ORDER BY seq`, EventMessageEdit, EventImageOffload)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var row indexedRow
		if err := rows.Scan(&row.seq, &row.offset, &row.frameEnd, &row.line, &row.length); err != nil {
			return err
		}
		event, err := payload.read(row)
		if err != nil {
			return err
		}
		if err := cacheModelContextEvent(tx, event); err != nil {
			return err
		}
	}
	if err := rows.Err(); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `INSERT INTO model_context_ready(version,cursor) SELECT ?,value FROM checkpoint WHERE id=1
		ON CONFLICT(version) DO UPDATE SET cursor=excluded.cursor`, modelContextVersion); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, markModelContextAttachmentsReady); err != nil {
		return err
	}
	return tx.Commit()
}

// ModelContextSnapshot is a stable, repeatable view of the reduced context.
// Close it when its last request attempt completes. The writer can advance
// while the reader serves an earlier version.
type ModelContextSnapshot struct {
	db     *sql.DB
	writer *sql.DB
	cursor []byte
	tx     *sql.Tx
	reader artifactReader
}

// ModelContextItem is one projected event and its current message overrides.
type ModelContextItem struct {
	Event           Event
	Order           int64
	Edit            *string
	Offloads        map[int]bool
	SignedCandidate bool
	SignedDecision  SignedReplayDecision
}

// OpenModelContext catches the index up to the committed log and pins the
// resulting SQLite version without holding the session lock during iteration.
func (s *Session) OpenModelContext(ctx context.Context) (*ModelContextSnapshot, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.syncIndexLocked(ctx); err != nil {
		return nil, err
	}
	if err := s.index.ensureModelContext(ctx); err != nil {
		return nil, err
	}
	if err := s.index.ensureModelContextAttachments(ctx); err != nil {
		return nil, err
	}
	s.lastAccess = time.Now()
	dsn := &url.URL{Scheme: "file", Path: s.index.path, RawQuery: "mode=ro&_pragma=busy_timeout(5000)&_pragma=cache_size(-1024)&_pragma=temp_store(FILE)"}
	db, err := sql.Open("sqlite", dsn.String())
	if err != nil {
		return nil, err
	}
	tx, err := db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true})
	if err != nil {
		db.Close()
		return nil, err
	}
	snapshot := &ModelContextSnapshot{db: db, writer: s.index.db, tx: tx, reader: s.index.reader}
	// The first read pins the WAL snapshot before the session lock is released.
	if err := tx.QueryRowContext(ctx, `SELECT c.value FROM checkpoint c
		JOIN model_context_ready r ON r.cursor=c.value WHERE c.id=1 AND r.version=?`, modelContextVersion).Scan(&snapshot.cursor); err != nil {
		snapshot.Close()
		if err == sql.ErrNoRows {
			return nil, fmt.Errorf("session: model context cache fell behind while opening a request")
		}
		return nil, err
	}
	return snapshot, nil
}

// Close releases the read transaction and its connection.
func (s *ModelContextSnapshot) Close() {
	s.tx.Rollback()
	s.db.Close()
}

// Follow the order index first so SQLite does not collect and sort message blobs.
const orderedModelContext = ` FROM event e INDEXED BY context_events
	CROSS JOIN model_context_item m ON m.seq=e.seq`

const modelContextEdits = `
	LEFT JOIN model_context_edit edit ON edit.seq=m.seq
	WHERE e.context_order IS NOT NULL AND COALESCE(edit.deleted,0)=0`

const activeModelContext = orderedModelContext + modelContextEdits

// Walk visits effective context items in model order. A zero span includes all
// items. It leaves event bodies on disk until their item is visited.
func (s *ModelContextSnapshot) Walk(ctx context.Context, span SeqRange, visit func(ModelContextItem) error) error {
	if span == (SeqRange{}) {
		return s.walk(ctx, activeModelContext, nil, visit)
	}
	return s.walk(ctx, activeModelContext+` AND e.context_order BETWEEN (SELECT context_order FROM event WHERE seq=?)
		AND (SELECT context_order FROM event WHERE seq=?)`, []any{span.Start, span.End}, visit)
}

// WalkAfter visits effective context items strictly after a checkpoint's model order.
func (s *ModelContextSnapshot) WalkAfter(ctx context.Context, order int64, visit func(ModelContextItem) error) error {
	return s.walk(ctx, activeModelContext+" AND e.context_order>?", []any{order}, visit)
}

// WalkSummaries visits effective compaction summaries in model order.
func (s *ModelContextSnapshot) WalkSummaries(ctx context.Context, visit func(ModelContextItem) error) error {
	const summaries = ` FROM event e INDEXED BY event_by_type
		CROSS JOIN model_context_item m ON m.seq=e.seq` + modelContextEdits + ` AND e.type=?`
	return s.walk(ctx, summaries, []any{EventCompactionSummary}, visit)
}

func (s *ModelContextSnapshot) walk(ctx context.Context, from string, args []any, visit func(ModelContextItem) error) error {
	query := `SELECT e.seq,e.type,e.context_order,m.data,edit.text,
		COALESCE((SELECT group_concat(image_index) FROM model_context_offload WHERE seq=m.seq),''),
		EXISTS(SELECT 1 FROM model_context_signed_replay r WHERE r.seq=m.seq),
		COALESCE((SELECT decision FROM model_request_signed_decision d WHERE d.context_order=e.context_order),0)` + from
	rows, err := s.tx.QueryContext(ctx, query+" ORDER BY e.context_order", args...)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var item ModelContextItem
		var edit sql.NullString
		var offloads string
		if err := rows.Scan(&item.Event.Seq, &item.Event.Type, &item.Order, &item.Event.Data, &edit, &offloads, &item.SignedCandidate, &item.SignedDecision); err != nil {
			return err
		}
		if edit.Valid {
			item.Edit = &edit.String
		}
		if offloads != "" {
			item.Offloads = make(map[int]bool)
			for index := range strings.SplitSeq(offloads, ",") {
				i, err := strconv.Atoi(index)
				if err != nil {
					return fmt.Errorf("session: read image offload: %w", err)
				}
				item.Offloads[i] = true
			}
		}
		if err := visit(item); err != nil {
			return err
		}
	}
	return rows.Err()
}

// WalkNodes visits the reduced context nodes, including edited nodes that
// still own a position in a replacement range.
func (s *ModelContextSnapshot) WalkNodes(ctx context.Context, visit func(Event) error) error {
	rows, err := s.tx.QueryContext(ctx, "SELECT e.seq,e.type,m.data"+orderedModelContext+
		" WHERE e.context_order IS NOT NULL ORDER BY e.context_order")
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var event Event
		if err := rows.Scan(&event.Seq, &event.Type, &event.Data); err != nil {
			return err
		}
		if err := visit(event); err != nil {
			return err
		}
	}
	return rows.Err()
}

// WalkToolResults visits the original tool result envelopes at the snapshot
// cursor so compaction can preserve every field when replacing a result.
func (s *ModelContextSnapshot) WalkToolResults(ctx context.Context, visit func(Event) error) error {
	rows, err := s.tx.QueryContext(ctx, eventLocations+
		" WHERE context_order IS NOT NULL AND type=? ORDER BY context_order", EventToolResult)
	if err != nil {
		return err
	}
	defer rows.Close()
	file, err := os.Open(s.reader.artifact.path)
	if err != nil {
		return err
	}
	payload := payloadReader{artifactReader: s.reader, file: file}
	defer payload.close()
	for rows.Next() {
		var row indexedRow
		if err := rows.Scan(&row.seq, &row.offset, &row.frameEnd, &row.line, &row.length); err != nil {
			return err
		}
		event, err := payload.read(row)
		if err != nil {
			return err
		}
		if err := visit(event); err != nil {
			return err
		}
	}
	return rows.Err()
}

// LastSignedReplayOrder returns the last position that may need prefix
// validation in span, excluding the assistant of an open tool round.
func (s *ModelContextSnapshot) LastSignedReplayOrder(ctx context.Context, span SeqRange, openToolOrder int64) (int64, error) {
	query := `SELECT COALESCE(MAX(e.context_order),-1) FROM model_context_signed_replay r
		JOIN event e ON e.seq=r.seq LEFT JOIN model_context_edit edit ON edit.seq=r.seq
		WHERE e.context_order<>? AND edit.seq IS NULL`
	args := []any{openToolOrder}
	if span != (SeqRange{}) {
		query += ` AND e.context_order BETWEEN (SELECT context_order FROM event WHERE seq=?)
			AND (SELECT context_order FROM event WHERE seq=?)`
		args = append(args, span.Start, span.End)
	}
	var order int64
	err := s.tx.QueryRowContext(ctx, query, args...).Scan(&order)
	return order, err
}

// OpenToolAssistant reports the sequence preceding a trailing tool round, or -1.
func (s *ModelContextSnapshot) OpenToolAssistant(ctx context.Context) (int64, error) {
	seq, _, err := s.openToolAssistant(ctx)
	return seq, err
}

// OpenToolAssistantOrder reports the model order preceding a trailing tool round, or -1.
func (s *ModelContextSnapshot) OpenToolAssistantOrder(ctx context.Context) (int64, error) {
	_, order, err := s.openToolAssistant(ctx)
	return order, err
}

func (s *ModelContextSnapshot) openToolAssistant(ctx context.Context) (seq, order int64, err error) {
	var kind string
	err = s.tx.QueryRowContext(ctx, "SELECT e.type"+activeModelContext+
		" AND e.type NOT IN (?,?) ORDER BY e.context_order DESC LIMIT 1", EventSystemMessage, "developer/message").Scan(&kind)
	if err == sql.ErrNoRows || (err == nil && kind != EventToolResult) {
		return -1, -1, nil
	}
	if err != nil {
		return -1, -1, err
	}
	err = s.tx.QueryRowContext(ctx, "SELECT e.seq,e.type,e.context_order"+activeModelContext+
		" AND e.type NOT IN (?,?,?) ORDER BY e.context_order DESC LIMIT 1", EventSystemMessage, "developer/message", EventToolResult).Scan(&seq, &kind, &order)
	if err == sql.ErrNoRows || (err == nil && kind != EventAssistantMessage) {
		return -1, -1, nil
	}
	return seq, order, err
}
