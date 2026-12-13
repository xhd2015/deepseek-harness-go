package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// lifecycleServer builds just enough server to exercise the routes: the handler
// is the real one, so the routing decisions are under test too.
func lifecycleServer(cfg Config) *Server {
	s := &Server{cfg: cfg, done: make(chan struct{})}
	s.handler = http.HandlerFunc(s.serve)
	return s
}

// writeRecords writes a lifecycle file.
func writeRecords(t *testing.T, path string, lines ...string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	body := strings.Join(lines, "\n")
	if body != "" {
		body += "\n"
	}
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
}

// sseData returns the data payloads of one event type, in order.
func sseData(t *testing.T, body, event string) []map[string]any {
	t.Helper()
	var records []map[string]any
	for _, frame := range strings.Split(body, "\n\n") {
		if !strings.HasPrefix(frame, "event: "+event+"\n") {
			continue
		}
		for _, line := range strings.Split(frame, "\n") {
			if !strings.HasPrefix(line, "data: ") {
				continue
			}
			var record map[string]any
			if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &record); err != nil {
				t.Fatalf("frame data is not one object: %q (%v)", line, err)
			}
			records = append(records, record)
		}
	}
	return records
}

// TestStartupEventsReplayAndFinish: a reader receives the whole boot and its
// stream ends at the producer's finished record, not on a timeout.
func TestStartupEventsReplayAndFinish(t *testing.T) {
	path := filepath.Join(t.TempDir(), "startup-events.jsonl")
	writeRecords(t, path,
		`{"seq":1,"kind":"boot","pid":1}`,
		`{"seq":2,"kind":"listening","addr":"127.0.0.1:8300"}`,
		`{"seq":3,"kind":"finished","restored":0,"failed":0}`,
	)
	server := lifecycleServer(Config{StartupEvents: func() string { return path }})
	recorder := httptest.NewRecorder()
	request := httptest.NewRequest(http.MethodGet, StartupEventsPath, nil)
	server.serve(recorder, request)

	if recorder.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", recorder.Code)
	}
	if ct := recorder.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("content type = %q", ct)
	}
	records := sseData(t, recorder.Body.String(), lifecycleEventStartup)
	if len(records) != 3 {
		t.Fatalf("records = %v, want three", records)
	}
	if records[len(records)-1]["kind"] != LifecycleKindFinished {
		t.Fatalf("last record = %v", records[len(records)-1])
	}
}

// TestStartupEventsFollowUntilFinished: a reader that arrives mid-boot keeps
// reading and ends when the producer says it is over.
func TestStartupEventsFollowUntilFinished(t *testing.T) {
	path := filepath.Join(t.TempDir(), "startup-events.jsonl")
	writeRecords(t, path, `{"seq":1,"kind":"boot","pid":1}`)
	server := lifecycleServer(Config{StartupEvents: func() string { return path }})
	recorder := httptest.NewRecorder()
	request := httptest.NewRequest(http.MethodGet, StartupEventsPath, nil)

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		server.serve(recorder, request)
	}()
	time.Sleep(150 * time.Millisecond)
	// A half-written record must not be surfaced: write the head, wait, then the
	// rest. The reader should only ever see whole objects.
	file, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := file.WriteString(`{"seq":2,"kind":"listening","ad`); err != nil {
		t.Fatal(err)
	}
	file.Sync()
	time.Sleep(150 * time.Millisecond)
	if _, err := file.WriteString("dr\":\"127.0.0.1:8300\"}\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := file.WriteString(`{"seq":3,"kind":"finished","restored":0}` + "\n"); err != nil {
		t.Fatal(err)
	}
	file.Close()
	wg.Wait()

	records := sseData(t, recorder.Body.String(), lifecycleEventStartup)
	if len(records) != 3 {
		t.Fatalf("records = %v, want three whole ones", records)
	}
	if records[1]["addr"] != "127.0.0.1:8300" {
		t.Fatalf("the split record arrived wrong: %v", records[1])
	}
	if records[2]["kind"] != LifecycleKindFinished {
		t.Fatalf("stream did not end at finished: %v", records)
	}
}

// TestShutdownRouteStreamsAndRefusesMethods covers the write side's shape.
func TestShutdownRouteStreamsAndRefusesMethods(t *testing.T) {
	path := filepath.Join(t.TempDir(), "shutdown-events.jsonl")
	writeRecords(t, path, `{"seq":1,"kind":"draining","running":1}`, `{"seq":2,"kind":"finished"}`)
	begun := 0
	server := lifecycleServer(Config{
		Shutdown:       func(string) { begun++ },
		ShutdownEvents: func() string { return path },
	})

	recorder := httptest.NewRecorder()
	server.serve(recorder, httptest.NewRequest(http.MethodPost, ShutdownPath, nil))
	if recorder.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", recorder.Code)
	}
	if begun != 1 {
		t.Fatalf("shutdown hook calls = %d, want 1", begun)
	}
	records := sseData(t, recorder.Body.String(), lifecycleEventShutdown)
	if len(records) != 2 || records[1]["kind"] != LifecycleKindFinished {
		t.Fatalf("records = %v", records)
	}

	// GET is not the request: the route takes a POST and nothing else.
	recorder = httptest.NewRecorder()
	server.serve(recorder, httptest.NewRequest(http.MethodGet, ShutdownPath, nil))
	if recorder.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET status = %d, want 405", recorder.Code)
	}
	// The observation route takes a GET and nothing else.
	recorder = httptest.NewRecorder()
	server.serve(recorder, httptest.NewRequest(http.MethodPost, StartupEventsPath, nil))
	if recorder.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST startup status = %d, want 405", recorder.Code)
	}
}

// TestLifecycleRoutesNeedAuthAndAHost keeps an unauthenticated caller out and an
// unsupported host honest.
func TestLifecycleRoutesNeedAuthAndAHost(t *testing.T) {
	server := lifecycleServer(Config{Token: "secret"})
	recorder := httptest.NewRecorder()
	server.serve(recorder, httptest.NewRequest(http.MethodPost, ShutdownPath, nil))
	if recorder.Code != http.StatusUnauthorized {
		t.Fatalf("status = %d, want 401", recorder.Code)
	}

	bare := lifecycleServer(Config{})
	recorder = httptest.NewRecorder()
	bare.serve(recorder, httptest.NewRequest(http.MethodPost, ShutdownPath, nil))
	if recorder.Code != http.StatusNotImplemented {
		t.Fatalf("status = %d, want 501 without a shutdown hook", recorder.Code)
	}
	recorder = httptest.NewRecorder()
	bare.serve(recorder, httptest.NewRequest(http.MethodGet, StartupEventsPath, nil))
	if recorder.Code != http.StatusNotImplemented {
		t.Fatalf("status = %d, want 501 without a startup log", recorder.Code)
	}
}
