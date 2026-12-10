package parity

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/xhd2015/deepseek-harness-go/agent"
)

// corpusPath is the shared corpus. It lives in the CONSUMER checkout, one level above
// this module, so the reference-side runner and this one read the same file rather than
// two copies that can drift.
const corpusPath = "../../../tests/windows/parity-corpus.json"

// oracleRef is the commit whose behavior the corpus records.
const oracleRef = "08ba4181da9f44ad40a9778ca3f9ebb7dbc0b1cd"

// TestEscalationCorpusMatchesTheReference is the parity gate: every case this build
// decides must equal the answer the PINNED reference produced.
func TestEscalationCorpusMatchesTheReference(t *testing.T) {
	// The corpus lives in the CONSUMER checkout, which is not present when this module is tested on
	// its own (a release check, or `go test ./...` in the dependency's own clone). Skipping there is
	// correct: the test's subject is the consumer's case list, and a module-only run has none.
	if _, statErr := os.Stat(corpusPath); statErr != nil {
		t.Skipf("no consumer case list at %s; this module is being tested on its own", corpusPath)
	}
	corpus, err := LoadCorpus(corpusPath, oracleRef)
	if err != nil {
		t.Fatalf("load corpus: %v", err)
	}
	// The corpus must cover the whole widening ladder, not just the interesting corners: a
	// missing pair is a pair nobody checked.
	if len(corpus.Cases) < 19 {
		t.Fatalf("the corpus has only %d cases; the ladder matrix alone is 9", len(corpus.Cases))
	}
	ladder := 0
	for _, item := range corpus.Cases {
		if len(item.Name) > 7 && item.Name[:7] == "ladder-" {
			ladder++
		}
	}
	if ladder != 9 {
		t.Fatalf("the corpus carries %d ladder cases, want the full 3x3 matrix", ladder)
	}
	mismatches := RunEscalationCorpus(corpus, func(test CorpusCase) (string, error) {
		return agent.PwshEscalationVerdict(test.Requested, test.Justification,
			test.HasRequest, test.HasJustification, test.EffectiveMode)
	})
	for _, mismatch := range mismatches {
		t.Errorf("diverges from the reference: %s", mismatch.String())
	}
}

// TestLoadCorpusRefusesAProvenanceItCannotTrust keeps the corpus from becoming its own
// oracle: a corpus with no ref, or one recording a different ref, is refused.
func TestLoadCorpusRefusesAProvenanceItCannotTrust(t *testing.T) {
	dir := t.TempDir()
	cases := []struct {
		name    string
		content string
		wantRef string
		wantErr string
	}{
		{
			"a corpus with no ref is refused",
			`{"cases":[{"name":"x","expected":"ok"}]}`,
			oracleRef,
			"records no oracleRef",
		},
		{
			"a corpus recording another ref is refused",
			`{"oracleRef":"deadbeef","cases":[{"name":"x","expected":"ok"}]}`,
			oracleRef,
			"want the pinned",
		},
		{
			"a corpus with no cases is refused",
			`{"oracleRef":"` + oracleRef + `","cases":[]}`,
			oracleRef,
			"no cases",
		},
		{
			"a case with no expectation is refused",
			`{"oracleRef":"` + oracleRef + `","cases":[{"name":"x"}]}`,
			oracleRef,
			"no expected answer",
		},
		{
			"a case with no name is refused",
			`{"oracleRef":"` + oracleRef + `","cases":[{"expected":"ok"}]}`,
			oracleRef,
			"unnamed case",
		},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			path := filepath.Join(dir, "corpus.json")
			if err := os.WriteFile(path, []byte(test.content), 0o644); err != nil {
				t.Fatal(err)
			}
			_, err := LoadCorpus(path, test.wantRef)
			if err == nil {
				t.Fatalf("an untrustworthy corpus was accepted")
			}
			if !contains(err.Error(), test.wantErr) {
				t.Fatalf("error = %q, want it to mention %q", err.Error(), test.wantErr)
			}
		})
	}
}

// TestCorpusDetectsARealDivergence proves the comparison can fail: a case whose expected
// answer is wrong must be reported, or the gate would pass on anything.
func TestCorpusDetectsARealDivergence(t *testing.T) {
	corpus := Corpus{OracleRef: oracleRef, Cases: []CorpusCase{
		{Name: "planted", Requested: "read-only", EffectiveMode: "workspace-write",
			HasRequest: true, Expected: "this-is-not-what-the-reference-says"},
	}}
	mismatches := RunEscalationCorpus(corpus, func(test CorpusCase) (string, error) {
		return agent.PwshEscalationVerdict(test.Requested, test.Justification,
			test.HasRequest, test.HasJustification, test.EffectiveMode)
	})
	if len(mismatches) != 1 {
		t.Fatalf("a planted divergence produced %d mismatches", len(mismatches))
	}
	if mismatches[0].Actual != "ignored" {
		t.Fatalf("actual = %q, want the narrower-ask answer", mismatches[0].Actual)
	}
}

// contains is a substring test.
func contains(text, substring string) bool {
	for index := 0; index+len(substring) <= len(text); index++ {
		if text[index:index+len(substring)] == substring {
			return true
		}
	}
	return false
}
