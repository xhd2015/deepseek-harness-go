package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"time"
)

// Lifecycle observation: one JSONL file per phase, streamed as SSE.
//
// A graceful shutdown and a boot that restores suspended sessions are both
// multi-second sequences, and the person who asked for the restart is entitled
// to see them happen. Both are written to a file as they occur and read back over
// HTTP, so the story is identical for a caller watching live, a caller that
// connects late, and an auditor reading the file tomorrow.
//
// The file is the queue. Nothing is held in memory between the writer and the
// readers, no reader can slow the writer, and a client that arrives after the
// phase finished still receives the whole sequence before its stream ends.

const (
	// ShutdownPath asks this server to shut down gracefully and streams the
	// sequence. There is no "now" variant: the request is the promise.
	ShutdownPath = "/api/shutdown"
	// StartupEventsPath streams this process's boot: what it opened, what it
	// restored, and when it was ready to serve.
	StartupEventsPath = "/api/startup/events"

	// lifecycleEventStartup and lifecycleEventShutdown name the SSE event type.
	lifecycleEventStartup  = "startup"
	lifecycleEventShutdown = "shutdown"

	// LifecycleKindFinished is the record that ends a stream. It is written by
	// the producer, so a reader stops for the same reason the phase is over
	// rather than on a timeout.
	LifecycleKindFinished = "finished"

	// lifecyclePoll is how often a reader that reached the end of the file looks
	// again: short enough that a person watching sees the next step immediately.
	lifecyclePoll = 100 * time.Millisecond
	// lifecyclePing keeps an idle connection alive through a proxy that would
	// otherwise call half a minute of silence a dead socket.
	lifecyclePing = 15 * time.Second
)

// serveShutdown begins a graceful shutdown and streams it. It returns once the
// sequence has been started, not when it finishes: the caller reads the rest off
// the same response. A host without the hook answers so rather than pretending.
func (s *Server) serveShutdown(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(r) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	if s.cfg.Shutdown == nil || s.cfg.ShutdownEvents == nil {
		http.Error(w, "this server does not support graceful shutdown", http.StatusNotImplemented)
		return
	}
	path := s.cfg.ShutdownEvents()
	if path == "" {
		http.Error(w, "this server does not support graceful shutdown", http.StatusNotImplemented)
		return
	}
	s.cfg.Shutdown("api")
	s.streamLifecycle(w, r, path, lifecycleEventShutdown)
}

// serveStartupEvents streams this process's boot. It observes and only observes:
// the restore it reports ran because the process started, whether or not anybody
// asked for it.
func (s *Server) serveStartupEvents(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(r) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	if s.cfg.StartupEvents == nil {
		http.Error(w, "this server does not record startup events", http.StatusNotImplemented)
		return
	}
	path := s.cfg.StartupEvents()
	if path == "" {
		http.Error(w, "this server does not record startup events", http.StatusNotImplemented)
		return
	}
	s.streamLifecycle(w, r, path, lifecycleEventStartup)
}

// streamLifecycle replays a lifecycle file and follows it until the producer's
// finished record, then returns. Each reader keeps its own cursor, so several may
// watch the same phase without touching one another.
func (s *Server) streamLifecycle(w http.ResponseWriter, r *http.Request, path, event string) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming is unavailable on this connection", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	flusher.Flush()

	var cursor int64
	var partial []byte
	poll := time.NewTicker(lifecyclePoll)
	defer poll.Stop()
	ping := time.NewTicker(lifecyclePing)
	defer ping.Stop()
	for {
		finished, err := followLifecycle(w, flusher, path, &cursor, &partial, event)
		if err != nil && !os.IsNotExist(err) {
			fmt.Fprintf(w, "event: error\ndata: %q\n\n", err.Error())
			flusher.Flush()
			return
		}
		if finished {
			return
		}
		// A missing file is the ordinary first tick of a shutdown that has only
		// just been asked for: the producer creates it a moment later.
		select {
		case <-r.Context().Done():
			return
		case <-poll.C:
		case <-ping.C:
			fmt.Fprint(w, ": ping\n\n")
			flusher.Flush()
		}
	}
}

// followLifecycle reads whatever the file gained since the last call and reports
// whether the finished record has now been sent. A half-written last line stays
// in partial: an event stream must never surface half an object.
func followLifecycle(w http.ResponseWriter, flusher http.Flusher, path string, cursor *int64, partial *[]byte, event string) (bool, error) {
	file, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer file.Close()
	if _, err := file.Seek(*cursor, io.SeekStart); err != nil {
		return false, err
	}
	gained, err := io.ReadAll(file)
	if err != nil {
		return false, err
	}
	*cursor += int64(len(gained))
	*partial = append(*partial, gained...)
	for {
		index := bytes.IndexByte(*partial, '\n')
		if index < 0 {
			return false, nil
		}
		line := (*partial)[:index]
		*partial = (*partial)[index+1:]
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, line)
		flusher.Flush()
		if recordKind(line) == LifecycleKindFinished {
			return true, nil
		}
	}
}

// recordKind reads the kind of one lifecycle record, which is how a reader knows
// the phase is over without knowing what the phase was about.
func recordKind(line []byte) string {
	var record struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(line, &record); err != nil {
		return ""
	}
	return record.Kind
}
