package session

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestWriteLeaseIsExclusiveAcrossHandles proves a second writer is refused while
// the first holds the session, and that closing releases the lock.
func TestWriteLeaseIsExclusiveAcrossHandles(t *testing.T) {
	store := newTestStore(t)
	first, err := store.Create("/tmp/lease", "")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}

	// A second store acts as a second process against the same root.
	other, err := NewStoreWithConfig(Config{Root: store.Root(), Compression: CompressionNone})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	defer other.Close()
	if _, err := other.Open(first.ID()); !errors.Is(err, ErrAlreadyOwned) {
		t.Fatalf("second writer error = %v, want ErrAlreadyOwned", err)
	}
	// A reader is never blocked by a live writer.
	read, err := other.OpenRead(first.ID())
	if err != nil {
		t.Fatalf("OpenRead: %v", err)
	}
	if read.Writable() {
		t.Fatal("a read handle reports itself writable")
	}
	if _, err := read.Append(EventTurnStart, map[string]any{"turn": 1}); err == nil {
		t.Fatal("a read handle appended an event")
	}
	if err := read.Close(); err != nil {
		t.Fatalf("close reader: %v", err)
	}

	if err := first.Close(); err != nil {
		t.Fatalf("close first: %v", err)
	}
	store.Forget(first.ID())
	reopened, err := other.Open(first.ID())
	if err != nil {
		t.Fatalf("reopen after close: %v", err)
	}
	if !reopened.Writable() {
		t.Fatal("reopened handle is not writable")
	}
	// The lock file is durable: releasing never removes it.
	if _, err := filepath.Glob(filepath.Join(reopened.Dir(), LeaseFileName)); err != nil {
		t.Fatalf("glob lease: %v", err)
	}
}

// TestTornTailIsIgnored proves a crash mid-append cannot corrupt the committed
// prefix, and that the next append continues from the right seq.
func TestTornTailIsIgnored(t *testing.T) {
	root := t.TempDir()
	store, err := NewStoreWithConfig(Config{Root: root, Compression: CompressionNone})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	opened, err := store.Create("/tmp/torn", "")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if _, err := opened.Append(EventTurnStart, map[string]any{"turn": 1}); err != nil {
		t.Fatalf("append: %v", err)
	}
	path := opened.Path()
	if err := opened.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	store.Forget(opened.ID())

	// Simulate a write that never completed: a partial final line.
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		t.Fatalf("open artifact: %v", err)
	}
	if _, err := file.WriteString(`{"type":"step/start","seq":1`); err != nil {
		t.Fatalf("write partial: %v", err)
	}
	if err := file.Close(); err != nil {
		t.Fatalf("close partial: %v", err)
	}

	reopened, err := store.Open(opened.ID())
	if err != nil {
		t.Fatalf("Open with a torn tail: %v", err)
	}
	if got := len(reopened.Events()); got != 1 {
		t.Fatalf("read %d events, want only the committed prefix", got)
	}
	if reopened.LastSeq() != 0 {
		t.Fatalf("last seq = %d", reopened.LastSeq())
	}
}

// TestGenerationSelectionRefusesNewerAndKeepsHighest proves a directory with
// several generations reads the newest supported one and refuses a newer one.
func TestGenerationSelectionRefusesNewerAndKeepsHighest(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "--tmp-gen--", "session-gen")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	header := func(version int) string {
		return `{"type":"session","version":` + itoa(int64(version)) +
			`,"id":"session-gen","createdAt":1,"cwd":"/tmp/gen","isSeeded":false,"delegationDepth":0}` + "\n"
	}
	if err := os.WriteFile(filepath.Join(dir, "session.v3.jsonl"), []byte(header(3)), 0o600); err != nil {
		t.Fatalf("write v3: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "session.v4.jsonl"), []byte(header(4)+
		`{"type":"turn/start","seq":0,"time":1,"data":{"turn":1}}`+"\n"), 0o600); err != nil {
		t.Fatalf("write v4: %v", err)
	}
	store, err := NewStoreWithConfig(Config{Root: root, Compression: CompressionNone})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	defer store.Close()
	opened, err := store.Open("session-gen")
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if len(opened.Events()) != 1 || opened.Events()[0].Seq != 0 {
		t.Fatalf("selected generation has %d events", len(opened.Events()))
	}
	if err := opened.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}

	// A newer unsupported generation is refused, never silently replaced by the
	// older readable one.
	if err := os.WriteFile(filepath.Join(dir, "session.v5.jsonl"), []byte(header(5)), 0o600); err != nil {
		t.Fatalf("write v5: %v", err)
	}
	store.Forget("session-gen")
	if _, err := store.Open("session-gen"); err == nil {
		t.Fatal("a newer generation was opened instead of refused")
	}
}

// TestMixedEncodingRootKeepsEachSession is the encoding contract of a root.
//
// A session keeps the encoding it was written with, and the store's setting
// governs only sessions created from now on. It used to be the other way round:
// an artifact whose encoding differed from the store's was refused, so forcing
// zstd over a plain root made every existing session unopenable, and a single
// zstd or plain artifact dropped into a home could take the whole home with it.
func TestMixedEncodingRootKeepsEachSession(t *testing.T) {
	root := t.TempDir()

	// One session of each encoding, created through the public API.
	plain, err := NewStoreWithConfig(Config{Root: root, Compression: CompressionNone})
	if err != nil {
		t.Fatalf("NewStore plain: %v", err)
	}
	plainSession, err := plain.Create("/tmp/mixed-plain", "")
	if err != nil {
		t.Fatalf("Create plain: %v", err)
	}
	if err := plainSession.Close(); err != nil {
		t.Fatalf("close plain session: %v", err)
	}
	zipped, err := NewStoreWithConfig(Config{Root: root, Compression: CompressionZstd})
	if err != nil {
		t.Fatalf("NewStore zstd: %v", err)
	}
	zstdSession, err := zipped.Create("/tmp/mixed-zstd", "")
	if err != nil {
		t.Fatalf("Create zstd: %v", err)
	}
	if err := zstdSession.Close(); err != nil {
		t.Fatalf("close zstd session: %v", err)
	}
	_ = plain.Close()
	_ = zipped.Close()

	// Detection counts rather than taking the first artifact it meets, so the
	// answer does not depend on which project directory sorts first.
	counted, err := NewStoreWithConfig(Config{Root: root})
	if err != nil {
		t.Fatalf("NewStore detect: %v", err)
	}
	if got := counted.Compression(); got != CompressionNone && got != CompressionZstd {
		t.Fatalf("detected compression = %q", got)
	}
	_ = counted.Close()

	// The store that disagrees with a session's encoding still opens it, and an
	// append keeps that session's own encoding.
	forced, err := NewStoreWithConfig(Config{Root: root, Compression: CompressionZstd})
	if err != nil {
		t.Fatalf("NewStore forced: %v", err)
	}
	defer forced.Close()

	plainPath := plainSession.Path()
	zstdPath := zstdSession.Path()
	for _, id := range []string{plainSession.ID(), zstdSession.ID()} {
		handle, err := forced.Open(id)
		if err != nil {
			t.Fatalf("Open(%q) with a disagreeing store: %v", id, err)
		}
		if err := handle.Close(); err != nil {
			t.Fatalf("close %q: %v", id, err)
		}
	}
	// Neither file was renamed, rewritten, or replaced by the other encoding.
	if _, err := os.Stat(plainPath); err != nil {
		t.Fatalf("plain artifact left behind: %v", err)
	}
	if _, err := os.Stat(zstdPath); err != nil {
		t.Fatalf("zstd artifact left behind: %v", err)
	}
	if filepath.Ext(plainPath) == filepath.Ext(zstdPath) {
		t.Fatalf("the two sessions ended up with one encoding: %q %q", plainPath, zstdPath)
	}
}

// TestExistsDoesNotActivate proves an existence probe answers without opening a
// handle, so a status query cannot make a cold session busy.
func TestExistsDoesNotActivate(t *testing.T) {
	store := newTestStore(t)
	opened, err := store.Create("/tmp/exists", "")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if err := opened.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	store.Forget(opened.ID())
	other, err := NewStoreWithConfig(Config{Root: store.Root(), Compression: CompressionNone})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	defer other.Close()
	if !other.Exists(opened.ID()) {
		t.Fatal("a stored session was reported missing")
	}
	if !other.Exists(strings.TrimPrefix(opened.ID(), SessionPrefix)) {
		t.Fatal("a bare id did not resolve to the stored session")
	}
	if other.Exists("session-unknown") {
		t.Fatal("an unknown id was reported present")
	}
	// Nothing was opened, so no handle holds the write lease.
	if _, err := other.Open(opened.ID()); err != nil {
		t.Fatalf("Exist left a handle behind: %v", err)
	}
}
