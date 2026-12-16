package session

import (
	"bufio"
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"strings"

	"github.com/xhd2015/agent-pro/agent/dsh/consumers"
	logreader "github.com/xhd2015/agent-pro/agent/dsh/sessions"
	_ "modernc.org/sqlite"
)

const indexSchema = `
CREATE TABLE IF NOT EXISTS checkpoint (id INTEGER PRIMARY KEY CHECK(id = 1), value BLOB NOT NULL, baseline BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS event (
	seq INTEGER PRIMARY KEY, type TEXT NOT NULL, time INTEGER NOT NULL, offset INTEGER NOT NULL,
	frame_end INTEGER NOT NULL, line INTEGER NOT NULL, length INTEGER NOT NULL,
	message INTEGER NOT NULL, context_order INTEGER
);
CREATE INDEX IF NOT EXISTS event_by_type ON event(type, seq);
CREATE INDEX IF NOT EXISTS context_events ON event(context_order) WHERE context_order IS NOT NULL;
CREATE INDEX IF NOT EXISTS message_events ON event(seq) WHERE message = 1;
`

type logIndex struct {
	db        *sql.DB
	path      string
	identity  os.FileInfo
	reader    artifactReader
	bus       *consumers.Bus
	readSlots chan struct{}
}

func openLogIndex(path string, compression Compression, budget int, readSlots chan struct{}) (*logIndex, error) {
	version, _, _ := ParseGenerationName(filepath.Base(path))
	reader := artifactReader{artifact: artifact{path: path, version: version, compression: compression}, budget: budget}
	dir := filepath.Join(filepath.Dir(path), "sink")
	if err := os.MkdirAll(dir, 0700); err != nil {
		return nil, err
	}
	indexPath := filepath.Join(dir, "session-index-v3.sqlite")
	file, err := os.OpenFile(indexPath, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return nil, err
	}
	if err := file.Close(); err != nil {
		return nil, err
	}
	db, err := sql.Open("sqlite", (&url.URL{Scheme: "file", Path: indexPath, RawQuery: "_txlock=immediate"}).String())
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	if _, err := db.Exec("PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000; PRAGMA cache_size=-1024; PRAGMA temp_store=FILE;" + indexSchema + modelContextSchema + toolResultSchema + inboxSchema + contextInjectionSchema); err != nil {
		db.Close()
		return nil, err
	}
	identity, err := os.Stat(indexPath)
	if err != nil {
		db.Close()
		return nil, err
	}
	idx := &logIndex{db: db, path: indexPath, identity: identity, reader: reader, readSlots: readSlots}
	idx.bus, err = consumers.New(reader, consumers.Options{
		SessionDir: func(ref logreader.LogRef) (string, error) {
			return filepath.Join(filepath.Dir(ref.Path), "sink"), nil
		},
		Projection: idx,
		Window:     4 << 20,
	})
	if err != nil {
		db.Close()
		return nil, err
	}
	return idx, nil
}

func (i *logIndex) Load(string) ([]byte, error) {
	var record []byte
	err := i.db.QueryRow("SELECT value FROM checkpoint WHERE id = 1").Scan(&record)
	if err == sql.ErrNoRows {
		return nil, nil
	}
	return record, err
}

// Commit atomically advances both the event locations and agent-pro's persisted cursor.
func (i *logIndex) Commit(_ string, batch logreader.LogBatch, checkpoint []byte, reset bool) error {
	tx, err := i.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if reset {
		if _, err := tx.Exec("DELETE FROM event; DELETE FROM tool_result_source; DELETE FROM inbox_projection;" + clearContextInjection + clearModelContext); err != nil {
			return err
		}
	}
	var cacheReady bool
	if err := tx.QueryRow(modelContextReady, modelContextVersion).Scan(&cacheReady); err != nil {
		return err
	}
	var contextReady bool
	if err := tx.QueryRow(contextInjectionReady, contextInjectionVersion).Scan(&contextReady); err != nil {
		return err
	}
	toolResultReady := reset
	if !reset {
		if err := tx.QueryRow(toolResultsReady).Scan(&toolResultReady); err != nil {
			return err
		}
	}
	baseline := newBaselineFold(Header{})
	if !reset {
		var raw []byte
		err := tx.QueryRow("SELECT baseline FROM checkpoint WHERE id=1").Scan(&raw)
		if err != nil && err != sql.ErrNoRows {
			return err
		}
		if err == nil {
			baseline, err = decodeBaseline(raw)
			if err != nil {
				return err
			}
		}
	}
	var payload *payloadReader
	defer func() {
		if payload != nil {
			payload.close()
		}
	}()
	if len(batch.Events) > 0 {
		var previous int64
		if err := tx.QueryRow("SELECT COALESCE(MAX(seq), -1) FROM event").Scan(&previous); err != nil {
			return err
		}
		if batch.Events[0].Seq != previous+1 {
			return fmt.Errorf("session: index expected seq %d, got %d", previous+1, batch.Events[0].Seq)
		}
	}
	insert, err := tx.Prepare(`INSERT INTO event(seq,type,time,offset,frame_end,line,length,message,context_order) VALUES(?,?,?,?,?,?,?,?,?)`)
	if err != nil {
		return err
	}
	defer insert.Close()
	var inboxChanged bool
	for _, event := range batch.Events {
		inboxChanged = inboxChanged || isInboxEvent(event.Type)
		var op *SurfaceOp
		if len(event.SurfaceOp) > 0 {
			if err := json.Unmarshal(event.SurfaceOp, &op); err != nil {
				return err
			}
		}
		var order any
		if SurfaceType(event.Type) {
			if op == nil || !op.IsReplace() {
				order = event.Seq
			} else {
				var first, last sql.NullInt64
				if err := tx.QueryRow(`SELECT
				    (SELECT context_order FROM event WHERE seq=?),
				    (SELECT context_order FROM event WHERE seq=?)`, op.StartSeq, op.EndSeq).Scan(&first, &last); err != nil {
					return err
				}
				if first.Valid && last.Valid && first.Int64 <= last.Int64 {
					if cacheReady {
						if _, err := tx.Exec("DELETE FROM model_request_checkpoint WHERE context_order>=?", first.Int64); err != nil {
							return err
						}
						if _, err := tx.Exec(`DELETE FROM model_context_item WHERE seq IN
							(SELECT seq FROM event WHERE context_order BETWEEN ? AND ?)`, first.Int64, last.Int64); err != nil {
							return err
						}
					}
					if _, err := tx.Exec("UPDATE event SET context_order=NULL WHERE context_order BETWEEN ? AND ?", first.Int64, last.Int64); err != nil {
						return err
					}
					order = first.Int64
				}
			}
		}
		updateContext := cacheReady && modelContextInput(event.Type) &&
			(!modelContextPayload(event.Type) || order != nil)
		needsBaseline := baseline.needsData(event.Type)
		updateTools := toolResultReady && event.Type == EventToolResult
		updateInjection := contextReady && event.Type == EventUserMessage
		if needsBaseline || updateContext || updateTools || updateInjection {
			if payload == nil {
				file, err := os.Open(i.reader.artifact.path)
				if err != nil {
					return err
				}
				payload = &payloadReader{artifactReader: i.reader, file: file}
			}
			row := indexedRow{event.Seq, event.Offset, event.FrameEnd, event.Line, event.Length}
			if needsBaseline || updateContext || updateInjection {
				current, err := payload.read(row)
				if err != nil {
					return err
				}
				if updateContext {
					if err := cacheModelContextEvent(tx, current); err != nil {
						return err
					}
				}
				if updateInjection {
					if err := cacheContextMessageSource(tx, current); err != nil {
						return err
					}
				}
				if needsBaseline {
					baseline.apply(current)
				}
				if updateTools {
					if err := indexToolResult(tx, current.Seq, current.SourceEventSeqs); err != nil {
						return err
					}
				}
			} else {
				sources, err := payload.toolResultSources(row)
				if err != nil {
					return err
				}
				if err := indexToolResult(tx, event.Seq, sources); err != nil {
					return err
				}
			}
		}
		if !needsBaseline {
			baseline.entry.applySummary(Event{Seq: event.Seq, Type: event.Type, Time: event.Time, SurfaceOp: op})
		}
		if _, err := insert.Exec(event.Seq, event.Type, event.Time, event.Offset, event.FrameEnd, event.Line, event.Length,
			isMessageEvent(Event{Type: event.Type, SurfaceOp: op}), order); err != nil {
			return err
		}
	}
	rawBaseline, err := baseline.encode()
	if err != nil {
		return err
	}
	if len(rawBaseline) > i.reader.budget/8 {
		return fmt.Errorf("session: projection state: %w", ErrReadBudget)
	}
	if cacheReady {
		if _, err := tx.Exec("UPDATE model_context_ready SET cursor=? WHERE version=?", checkpoint, modelContextVersion); err != nil {
			return err
		}
		if _, err := tx.Exec(`UPDATE model_context_attachment_ready SET cursor=?
			WHERE version=1 AND cursor=(SELECT value FROM checkpoint WHERE id=1)`, checkpoint); err != nil {
			return err
		}
	}
	if contextReady {
		if _, err := tx.Exec(markContextInjection, contextInjectionVersion, checkpoint); err != nil {
			return err
		}
	}
	if toolResultReady {
		if _, err := tx.Exec(markToolResultsReady, checkpoint); err != nil {
			return err
		}
	}
	if !reset {
		var firstSeq int64
		if inboxChanged {
			firstSeq = batch.Events[0].Seq
		}
		if err := i.advanceInbox(tx, checkpoint, firstSeq, inboxChanged); err != nil {
			return err
		}
	}
	if _, err := tx.Exec("INSERT INTO checkpoint(id,value,baseline) VALUES(1,?,?) ON CONFLICT(id) DO UPDATE SET value=excluded.value,baseline=excluded.baseline", checkpoint, rawBaseline); err != nil {
		return err
	}
	return tx.Commit()
}

func (i *logIndex) sync(ctx context.Context, id string) (consumers.Snapshot, error) {
	if err := i.reserveReader(ctx); err != nil {
		return consumers.Snapshot{}, err
	}
	defer func() { <-i.readSlots }()
	for {
		if err := ctx.Err(); err != nil {
			return consumers.Snapshot{}, err
		}
		snapshot, err := i.bus.Sync(id)
		if err != nil || snapshot.Fresh {
			return snapshot, err
		}
		if snapshot.ReadBytes == 0 && !snapshot.CaughtUp {
			// A partial tail has no indexed rows. A later read can observe
			// its completed version, but this pass must not spin.
			return snapshot, nil
		}
	}
}

type indexedRow struct {
	seq      int64
	offset   int64
	frameEnd int64
	line     int
	length   int64
}

const eventLocations = "SELECT seq,offset,frame_end,line,length FROM event"

type payloadReader struct {
	artifactReader
	file        *os.File
	frame       *bufio.Reader
	closeFrame  func()
	frameOffset int64
	nextLine    int
}

func (r *payloadReader) close() {
	if r.closeFrame != nil {
		r.closeFrame()
	}
	r.file.Close()
}

func (r *payloadReader) read(row indexedRow) (Event, error) {
	raw, err := r.readRaw(row)
	if err != nil {
		return Event{}, err
	}
	return DecodeEvent(raw, row.seq)
}

func (r *payloadReader) readRaw(row indexedRow) ([]byte, error) {
	if row.length <= 0 || row.length > int64(r.budget/4) {
		return nil, ErrReadBudget
	}
	if row.frameEnd == 0 {
		raw := make([]byte, row.length)
		if _, err := r.file.ReadAt(raw, row.offset); err != nil {
			return nil, err
		}
		return raw, nil
	}
	if r.frame == nil || r.frameOffset != row.offset || r.nextLine > row.line {
		if r.closeFrame != nil {
			r.closeFrame()
			r.closeFrame, r.frame = nil, nil
		}
		decoder, err := r.frameReader(r.file, row.offset, row.frameEnd)
		if err != nil {
			return nil, err
		}
		r.frame, r.closeFrame = bufio.NewReaderSize(decoder, 32<<10), decoder.Close
		r.frameOffset, r.nextLine = row.offset, 0
	}
	for r.nextLine <= row.line {
		raw, err := readLogLine(r.frame, r.budget/4)
		if err != nil {
			return nil, err
		}
		r.nextLine++
		if r.nextLine-1 == row.line {
			return raw, nil
		}
	}
	return nil, io.ErrUnexpectedEOF
}

func (i *logIndex) walk(ctx context.Context, query string, args []any, visit func(Event, int64) error) error {
	if err := i.reserveReader(ctx); err != nil {
		return err
	}
	defer func() { <-i.readSlots }()
	file, err := os.Open(i.reader.artifact.path)
	if err != nil {
		return err
	}
	reader := payloadReader{artifactReader: i.reader, file: file}
	defer reader.close()
	rows, err := i.db.QueryContext(ctx, query, args...)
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
			return fmt.Errorf("session: read event %d: %w", row.seq, err)
		}
		if err := visit(event, row.length); err != nil {
			return err
		}
	}
	return rows.Err()
}

func eventQuery(through int64, surface bool, types []string) (string, []any) {
	query, args := eventLocations+" WHERE seq<=?", []any{through}
	if len(types) != 0 {
		query += " AND type IN (?" + strings.Repeat(",?", len(types)-1) + ")"
		for _, kind := range types {
			args = append(args, kind)
		}
	}
	if surface {
		return query + " AND context_order IS NOT NULL ORDER BY context_order", args
	}
	return query + " ORDER BY seq", args
}

// reserveReader shares the replay and payload I/O budget across a Store.
func (i *logIndex) reserveReader(ctx context.Context) error {
	select {
	case i.readSlots <- struct{}{}:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}
