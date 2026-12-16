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

// SignedReplayDecision describes how a measured message replays signed reasoning.
type SignedReplayDecision uint8

const (
	SignedReplayUnknown SignedReplayDecision = iota
	SignedReplayDrop
	SignedReplayKeep
)

func invalidateRequestCheckpointsAtSeq(tx *sql.Tx, seq int64) error {
	return deleteRequestProjectionFrom(tx, "(SELECT context_order FROM event WHERE seq=?)", seq)
}

func deleteRequestProjectionFrom(tx *sql.Tx, firstOrder string, arg int64) error {
	if _, err := tx.Exec("DELETE FROM model_request_checkpoint WHERE context_order >= "+firstOrder, arg); err != nil {
		return err
	}
	_, err := tx.Exec("DELETE FROM model_request_signed_decision WHERE context_order >= "+firstOrder, arg)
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
		return emptyRequestCheckpoint(), nil
	}
	if err != nil {
		return ModelRequestCheckpoint{}, err
	}
	var complete bool
	err = s.tx.QueryRowContext(ctx, `SELECT NOT EXISTS(
		SELECT 1 FROM model_context_signed_replay r JOIN event e ON e.seq=r.seq
		LEFT JOIN model_request_signed_decision d ON d.context_order=e.context_order
		WHERE e.context_order<=? AND d.context_order IS NULL
	)`, checkpoint.Order).Scan(&complete)
	if err != nil {
		return ModelRequestCheckpoint{}, err
	}
	if !complete {
		return emptyRequestCheckpoint(), nil
	}
	return checkpoint, nil
}

func emptyRequestCheckpoint() ModelRequestCheckpoint {
	return ModelRequestCheckpoint{Order: -1, OpenToolOrder: -1}
}

// SaveRequestCheckpoints appends one measured suffix and its signed replay
// decisions while the indexed cursor and base checkpoint still match the read.
// kept specifies model orders whose signed reasoning is retained in this suffix.
func (s *ModelContextSnapshot) SaveRequestCheckpoints(ctx context.Context, seed string, base ModelRequestCheckpoint, checkpoints []ModelRequestCheckpoint, kept []int64) error {
	if len(checkpoints) == 0 {
		return nil
	}
	tx, err := s.writer.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	var compatible bool
	if err := tx.QueryRowContext(ctx, `SELECT EXISTS (
		SELECT 1 FROM checkpoint c JOIN model_context_ready r ON r.cursor=c.value
		WHERE c.id=1 AND r.version=? AND c.value=? AND (?<0 OR EXISTS (
			SELECT 1 FROM model_request_checkpoint p
			WHERE p.context_order=? AND p.seed=? AND p.open_tool_order=? AND p.digest=? AND p.tokens=?
		))
	)`, modelContextVersion, s.cursor, base.Order, base.Order, seed+base.AttachmentKey,
		base.OpenToolOrder, base.Digest, base.Tokens).Scan(&compatible); err != nil || !compatible {
		return err
	}

	// Checkpoints and decisions describe one consistent history. Branching from
	// an earlier checkpoint replaces its suffix, even if the log cursor is the same.
	if err := deleteRequestProjectionFrom(tx, "?", base.Order+1); err != nil {
		return err
	}
	var through int64 = base.Order
	for _, checkpoint := range checkpoints {
		through = max(through, checkpoint.Order)
		if _, err := tx.ExecContext(ctx, `INSERT INTO model_request_checkpoint(context_order,seed,open_tool_order,digest,tokens)
			VALUES (?,?,?,?,?)
			ON CONFLICT(context_order) DO UPDATE SET seed=excluded.seed,open_tool_order=excluded.open_tool_order,
				digest=excluded.digest,tokens=excluded.tokens`,
			checkpoint.Order, seed+checkpoint.AttachmentKey, checkpoint.OpenToolOrder, checkpoint.Digest, checkpoint.Tokens); err != nil {
			return err
		}
	}
	if _, err := tx.ExecContext(ctx, `INSERT INTO model_request_signed_decision(context_order,decision)
		SELECT e.context_order,? FROM model_context_signed_replay r JOIN event e ON e.seq=r.seq
		WHERE e.context_order>? AND e.context_order<=?`, SignedReplayDrop, base.Order, through); err != nil {
		return err
	}
	for _, order := range kept {
		if _, err := tx.ExecContext(ctx, `UPDATE model_request_signed_decision SET decision=?
			WHERE context_order=? AND context_order>? AND context_order<=?`, SignedReplayKeep, order, base.Order, through); err != nil {
			return err
		}
	}
	return tx.Commit()
}
