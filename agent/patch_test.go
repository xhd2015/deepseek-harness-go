package agent

import (
	"strings"
	"testing"
)

// TestParsePatchOperations pins the Codex grammar: add, update (with hunks and a
// move), delete, and the wrapper.
func TestParsePatchOperations(t *testing.T) {
	patch := "*** Begin Patch\n" +
		"*** Add File: a.txt\n" +
		"+one\n" +
		"+two\n" +
		"*** Update File: b.txt\n" +
		"*** Move to: c.txt\n" +
		"@@ func x\n" +
		" context\n" +
		"-old\n" +
		"+new\n" +
		"*** Delete File: d.txt\n" +
		"*** End Patch"
	operations, err := parsePatch(patch)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if len(operations) != 3 {
		t.Fatalf("operations = %d, want 3", len(operations))
	}
	if operations[0].Kind != "add" || operations[0].Path != "a.txt" || operations[0].Content != "one\ntwo\n" {
		t.Fatalf("add = %+v", operations[0])
	}
	update := operations[1]
	if update.Kind != "update" || update.Path != "b.txt" || update.MoveTo != "c.txt" {
		t.Fatalf("update = %+v", update)
	}
	if len(update.Hunks) != 1 || update.Hunks[0].Context != "func x" {
		t.Fatalf("hunks = %+v", update.Hunks)
	}
	if got := strings.Join(update.Hunks[0].OldLines, "|"); got != "context|old" {
		t.Fatalf("old lines = %q", got)
	}
	if got := strings.Join(update.Hunks[0].NewLines, "|"); got != "context|new" {
		t.Fatalf("new lines = %q", got)
	}
	if operations[2].Kind != "delete" || operations[2].Path != "d.txt" {
		t.Fatalf("delete = %+v", operations[2])
	}
}

// TestParsePatchRejects pins the syntax failures, including the line number.
func TestParsePatchRejects(t *testing.T) {
	cases := map[string]string{
		"no begin":       "hello\n*** End Patch",
		"no end":         "*** Begin Patch\n*** Add File: a.txt\n+x",
		"empty update":   "*** Begin Patch\n*** Update File: a.txt\n*** End Patch",
		"bad body":       "*** Begin Patch\n*** Add File: a.txt\nx\n*** End Patch",
	}
	for name, patch := range cases {
		if _, err := parsePatch(patch); err == nil {
			t.Fatalf("%s: accepted", name)
		}
	}
	if _, err := parsePatch("*** Begin Patch\n*** Update File: a.txt\n*** End Patch"); !strings.Contains(err.Error(), "line 2") {
		t.Fatalf("error = %v, want a line number", err)
	}
}

// TestApplyHunksMatchesLikeCodex: exact match first, then trailing whitespace,
// then leading, then punctuation normalization; repeated context takes the first.
func TestApplyHunksMatchesLikeCodex(t *testing.T) {
	before := "alpha\nbeta\ngamma\ndelta\n"
	hunks := []PatchHunk{{LineNumber: 1, OldLines: []string{"beta\t", "gamma"}, NewLines: []string{"BETA", "GAMMA"}}}
	after, failed, err := applyHunks(before, hunks)
	if err != nil {
		t.Fatalf("apply: %v (hunk %+v)", err, failed)
	}
	if after != "alpha\nBETA\nGAMMA\ndelta\n" {
		t.Fatalf("after = %q", after)
	}
	// Punctuation normalization: a curly quote in the file matches a straight one.
	before = "say \u201Chi\u201D\n"
	hunks = []PatchHunk{{LineNumber: 1, OldLines: []string{`say "hi"`}, NewLines: []string{`say "bye"`}}}
	after, _, err = applyHunks(before, hunks)
	if err != nil || after != "say \"bye\"\n" {
		t.Fatalf("after = %q err = %v", after, err)
	}
	// An unmatched hunk reports the hunk line and leaves the text alone.
	if _, failed, err := applyHunks(before, []PatchHunk{{LineNumber: 7, OldLines: []string{"nope"}, NewLines: []string{"x"}}}); err == nil || failed.LineNumber != 7 {
		t.Fatalf("err = %v hunk = %+v", err, failed)
	}
}

// TestApplyHunksEndOfFile: `*** End of File` anchors the match to the last lines.
func TestApplyHunksEndOfFile(t *testing.T) {
	before := "one\ntwo\nthree\n"
	hunks := []PatchHunk{{LineNumber: 1, OldLines: []string{"three"}, NewLines: []string{"THREE"}, IsEndOfFile: true}}
	after, _, err := applyHunks(before, hunks)
	if err != nil || after != "one\ntwo\nTHREE\n" {
		t.Fatalf("after = %q err = %v", after, err)
	}
}
