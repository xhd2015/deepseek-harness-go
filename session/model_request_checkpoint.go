package session

import (
	"context"
	"database/sql"
	"math"
)

// ModelRequestCheckpoint holds the results of measuring a prefix in model order.
// Order and OpenToolOrder use -1 for an empty prefix or no tool exception,
// respectively.
type ModelRequestCheckpoint struct {
	Order         int64
	OpenToolOrder int64
	Digest        string
	Tokens        int64
	AttachmentKey string
}

func invalidateRequestCheckpointsAtSeq(tx *sql.Tx, seq int64) error {
	_, err := tx.Exec(`DELETE FROM model_request_checkpoint
		WHERE context_order >= (SELECT context_order FROM event WHERE seq=?)`, seq)
	return err
}

// RequestCheckpoint returns the latest prefix measured with the supplied seed
// and the same signed-thinking exception within that prefix.
func (s *ModelContextSnapshot) RequestCheckpoint(ctx context.Context, seed string, openToolOrder int64) (ModelRequestCheckpoint, error) {
	return s.RequestCheckpointBefore(ctx, seed, openToolOrder, math.MaxInt64)
}

// RequestCheckpointBefore returns the latest matching checkpoint strictly
// before an attachment dependency changes the checkpoint seed.
func (s *ModelContextSnapshot) RequestCheckpointBefore(ctx context.Context, seed string, openToolOrder, beforeOrder int64) (ModelRequestCheckpoint, error) {
	var checkpoint ModelRequestCheckpoint
	err := s.tx.QueryRowContext(ctx, `SELECT context_order,open_tool_order,digest,tokens
		FROM model_request_checkpoint WHERE seed=? AND context_order<?
		  AND open_tool_order=CASE WHEN context_order>=? THEN ? ELSE -1 END
		ORDER BY context_order DESC LIMIT 1`, seed, beforeOrder, openToolOrder, openToolOrder).
		Scan(&checkpoint.Order, &checkpoint.OpenToolOrder, &checkpoint.Digest, &checkpoint.Tokens)
	if err == sql.ErrNoRows {
		return ModelRequestCheckpoint{Order: -1, OpenToolOrder: -1}, nil
	}
	return checkpoint, err
}

// SaveRequestCheckpoints publishes measurements only while the indexed cursor
// still matches the snapshot that produced them.
func (s *ModelContextSnapshot) SaveRequestCheckpoints(ctx context.Context, seed string, checkpoints ...ModelRequestCheckpoint) error {
	tx, err := s.writer.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	for _, checkpoint := range checkpoints {
		if _, err := tx.ExecContext(ctx, `INSERT INTO model_request_checkpoint(context_order,seed,open_tool_order,digest,tokens)
			SELECT ?,?,?,?,? WHERE EXISTS (
				SELECT 1 FROM checkpoint c JOIN model_context_ready r ON r.cursor=c.value WHERE c.id=1 AND r.version=? AND c.value=?
			) ON CONFLICT(context_order) DO UPDATE SET seed=excluded.seed,open_tool_order=excluded.open_tool_order,
				digest=excluded.digest,tokens=excluded.tokens`,
			checkpoint.Order, seed+checkpoint.AttachmentKey, checkpoint.OpenToolOrder, checkpoint.Digest, checkpoint.Tokens, modelContextVersion, s.cursor); err != nil {
			return err
		}
	}
	return tx.Commit()
}
