package parity

// The shared corpus: one set of cases, driven through this build's decision layer and
// compared against the pinned reference's own answers.
//
// The point of a corpus rather than a pile of asserts is that the SAME file can be
// handed to the reference implementation. A case this build passes by construction — a
// test asserting what the test just computed — proves nothing about parity, so every
// case carries the expectation the PINNED reference produced, tagged with the commit
// that produced it. A corpus whose provenance is not the pinned ref is refused.

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

// CorpusCase is one escalation case.
type CorpusCase struct {
	Name             string `json:"name"`
	Requested        string `json:"requested"`
	Justification    string `json:"justification"`
	HasRequest       bool   `json:"hasRequest"`
	HasJustification bool   `json:"hasJustification"`
	EffectiveMode    string `json:"effectiveMode"`
	// Expected is the reference's answer: "ok", "ignored", or an error sentence.
	Expected string `json:"expected"`
}

// Corpus is the shared case list.
type Corpus struct {
	// OracleRef is the commit whose behavior these expectations record.
	OracleRef string `json:"oracleRef"`
	// Source names the oracle file the expectations were read from.
	Source string       `json:"source"`
	Cases  []CorpusCase `json:"cases"`
}

// LoadCorpus reads a corpus and verifies its provenance.
//
// The provenance check is the whole value of the file: a corpus with no ref, or one
// recording a different ref, would let this build's own behavior become its own
// oracle.
func LoadCorpus(path, wantRef string) (Corpus, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Corpus{}, err
	}
	var corpus Corpus
	if err := json.Unmarshal(data, &corpus); err != nil {
		return Corpus{}, fmt.Errorf("parse corpus %s: %w", path, err)
	}
	if strings.TrimSpace(corpus.OracleRef) == "" {
		return Corpus{}, fmt.Errorf("corpus %s records no oracleRef, so it cannot be an oracle", path)
	}
	if wantRef != "" && corpus.OracleRef != wantRef {
		return Corpus{}, fmt.Errorf("corpus %s records ref %s, want the pinned %s",
			path, corpus.OracleRef, wantRef)
	}
	if len(corpus.Cases) == 0 {
		return Corpus{}, fmt.Errorf("corpus %s has no cases", path)
	}
	for _, item := range corpus.Cases {
		if item.Name == "" {
			return Corpus{}, fmt.Errorf("corpus %s has an unnamed case", path)
		}
		if item.Expected == "" {
			return Corpus{}, fmt.Errorf("corpus case %q has no expected answer", item.Name)
		}
	}
	return corpus, nil
}

// RunEscalationCorpus drives every case through the decision function and reports the
// cases whose answer differs from the reference's.
//
// The reporter is injected so the same check can run in a test and in the CLI without
// the test importing the CLI or the CLI reimplementing the loop.
func RunEscalationCorpus(corpus Corpus, decide func(CorpusCase) (string, error)) []CorpusMismatch {
	mismatches := make([]CorpusMismatch, 0)
	for _, test := range corpus.Cases {
		verdict, err := decide(test)
		// Three answer shapes, and the reference's vocabulary for them: "ok" for a call
		// that proceeds, "ignored" for an ask that cannot widen, and the error sentence for
		// a malformed pairing. A Go empty string means "no objection", which IS "ok" — the
		// two vocabularies must be reconciled here or every success reads as a divergence.
		actual := "ok"
		if err != nil {
			// An error is compared by its sentence, which is what the model reads.
			actual = err.Error()
		} else if verdict != "" {
			actual = verdict
		}
		if actual != test.Expected {
			mismatches = append(mismatches, CorpusMismatch{
				Name:     test.Name,
				Expected: test.Expected,
				Actual:   actual,
			})
		}
	}
	return mismatches
}

// CorpusMismatch is one behavioural divergence from the reference.
type CorpusMismatch struct {
	Name     string
	Expected string
	Actual   string
}

// String renders a mismatch for a report.
func (m CorpusMismatch) String() string {
	return fmt.Sprintf("%s: reference %q, this build %q", m.Name, m.Expected, m.Actual)
}

// CorpusReportCase is one case's answer, for the cross-implementation comparison.
type CorpusReportCase struct {
	Name     string `json:"name"`
	Actual   string `json:"actual"`
	Expected string `json:"expected"`
}

// CorpusReport is one side's result, in the shape the comparison consumes.
type CorpusReport struct {
	Side       string             `json:"side"`
	OracleRef  string             `json:"oracleRef"`
	Runner     string             `json:"runner"`
	Cases      []CorpusReportCase `json:"cases"`
	Mismatches int                `json:"mismatches"`
}

// Encode renders the report as JSON.
func (r CorpusReport) Encode() ([]byte, error) {
	encoded, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(encoded, '\n'), nil
}

// CompareReports compares two sides case by case.
//
// A per-case comparison is the only one that can fail meaningfully: two reports that each
// say "all cases match" would agree even if they had been run against different corpora, and
// would agree with a report that was never written.
func CompareReports(left, right CorpusReport) []string {
	problems := make([]string, 0)
	if left.OracleRef != right.OracleRef {
		problems = append(problems, fmt.Sprintf("the two sides used different oracles: %s vs %s",
			left.OracleRef, right.OracleRef))
	}
	leftByName := make(map[string]CorpusReportCase, len(left.Cases))
	for _, item := range left.Cases {
		leftByName[item.Name] = item
	}
	rightByName := make(map[string]CorpusReportCase, len(right.Cases))
	for _, item := range right.Cases {
		rightByName[item.Name] = item
	}
	// A case only one side ran is a divergence: the corpora were not the same file.
	for name := range leftByName {
		if _, ok := rightByName[name]; !ok {
			problems = append(problems, fmt.Sprintf("case %q is missing from the %s side", name, right.Side))
		}
	}
	for name := range rightByName {
		if _, ok := leftByName[name]; !ok {
			problems = append(problems, fmt.Sprintf("case %q is missing from the %s side", name, left.Side))
		}
	}
	for name, leftCase := range leftByName {
		rightCase, ok := rightByName[name]
		if !ok {
			continue
		}
		if leftCase.Actual != rightCase.Actual {
			problems = append(problems, fmt.Sprintf("%s: %s answered %q, %s answered %q",
				name, left.Side, leftCase.Actual, right.Side, rightCase.Actual))
		}
		// Both sides must also agree with what the oracle recorded.
		if rightCase.Actual != rightCase.Expected {
			problems = append(problems, fmt.Sprintf("%s: %s diverges from the recorded oracle answer %q",
				name, right.Side, rightCase.Expected))
		}
	}
	return problems
}

// LoadReport reads one side's report.
func LoadReport(path string) (CorpusReport, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return CorpusReport{}, err
	}
	var report CorpusReport
	if err := json.Unmarshal(data, &report); err != nil {
		return CorpusReport{}, fmt.Errorf("parse report %s: %w", path, err)
	}
	if len(report.Cases) == 0 {
		return CorpusReport{}, fmt.Errorf("report %s has no cases", path)
	}
	return report, nil
}
