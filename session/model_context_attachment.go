package session

import (
	"context"
	"database/sql"
	"encoding/json"
)

const modelContextAttachmentsReady = `SELECT EXISTS(SELECT 1 FROM model_context_attachment_ready r
	JOIN checkpoint c ON c.id=1 AND c.value=r.cursor WHERE r.version=1)`

// modelContextAttachmentIDs projects only the external image references, using
// the same content containers as the model message reader.
func modelContextAttachmentIDs(kind string, payload []byte) []string {
	type imageReference struct {
		Type       string `json:"type"`
		Attachment struct {
			ID string `json:"attachmentId"`
		} `json:"attachment"`
	}
	var body struct {
		Content []imageReference `json:"content"`
		Message struct {
			Content []imageReference `json:"content"`
		} `json:"message"`
	}
	if kind != EventUserMessage && kind != EventToolResult {
		return nil
	}
	if json.Unmarshal(payload, &body) != nil {
		return nil
	}
	content := body.Content
	if kind == EventToolResult {
		content = body.Message.Content
	}
	var ids []string
	for _, block := range content {
		if block.Type == "image" && block.Attachment.ID != "" {
			ids = append(ids, block.Attachment.ID)
		}
	}
	return ids
}

func cacheModelContextAttachments(tx *sql.Tx, seq int64, kind string, payload []byte) error {
	ids := modelContextAttachmentIDs(kind, payload)
	if len(ids) == 0 {
		return nil
	}
	raw, err := json.Marshal(ids)
	if err != nil {
		return err
	}
	_, err = tx.Exec("INSERT INTO model_context_attachment(seq,ids) VALUES(?,?)", seq, string(raw))
	return err
}

// ensureModelContextAttachments upgrades an existing model context directly
// from its reduced payloads at the current log cursor.
const markModelContextAttachmentsReady = `INSERT INTO model_context_attachment_ready(version,cursor)
	SELECT 1,value FROM checkpoint WHERE id=1 ON CONFLICT(version) DO UPDATE SET cursor=excluded.cursor`

func (i *logIndex) ensureModelContextAttachments(ctx context.Context) error {
	var ready bool
	if err := i.db.QueryRowContext(ctx, modelContextAttachmentsReady).Scan(&ready); err != nil || ready {
		return err
	}
	tx, err := i.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if err := tx.QueryRowContext(ctx, modelContextAttachmentsReady).Scan(&ready); err != nil || ready {
		return err
	}
	if _, err := tx.ExecContext(ctx, "DELETE FROM model_context_attachment"); err != nil {
		return err
	}
	rows, err := tx.QueryContext(ctx, `SELECT e.seq,e.type,m.data FROM model_context_item m
		JOIN event e ON e.seq=m.seq WHERE e.type IN (?,?)`, EventUserMessage, EventToolResult)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var seq int64
		var kind string
		var payload []byte
		if err := rows.Scan(&seq, &kind, &payload); err != nil {
			return err
		}
		if err := cacheModelContextAttachments(tx, seq, kind, payload); err != nil {
			return err
		}
	}
	if err := rows.Err(); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, markModelContextAttachmentsReady); err != nil {
		return err
	}
	return tx.Commit()
}

// WalkAttachments reports each external attachment at its earliest effective
// model order. Edited messages have no image content.
func (s *ModelContextSnapshot) WalkAttachments(ctx context.Context, visit func(int64, string) error) error {
	rows, err := s.tx.QueryContext(ctx, `SELECT MIN(e.context_order),ids.value
		FROM model_context_attachment a JOIN event e ON e.seq=a.seq
		LEFT JOIN model_context_edit edit ON edit.seq=a.seq JOIN json_each(a.ids) ids
		WHERE e.context_order IS NOT NULL AND edit.seq IS NULL
		GROUP BY ids.value ORDER BY MIN(e.context_order),ids.value`)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var order int64
		var id string
		if err := rows.Scan(&order, &id); err != nil {
			return err
		}
		if err := visit(order, id); err != nil {
			return err
		}
	}
	return rows.Err()
}
