// Command corpus drives the shared escalation corpus through this build and reports
// every divergence from the pinned reference.
//
// It is the runnable entry point the parity stage calls, so the comparison can be made
// on a host with no test harness — and so the SAME corpus can be handed to the
// reference, which is what keeps this from being a self-comparison.
package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/xhd2015/deepseek-harness-go/agent"
	"github.com/xhd2015/deepseek-harness-go/parity"
)

func main() {
	// `corpus compare -go <report> -ts <report>` is the agreement gate.
	if len(os.Args) > 1 && os.Args[1] == "compare" {
		os.Exit(compareCommand(os.Args[2:]))
	}
	corpusPath := flag.String("corpus", "../../tests/windows/parity-corpus.json", "the shared corpus")
	wantRef := flag.String("ref", "", "the pinned reference commit the corpus must record")
	flag.Parse()

	corpus, err := parity.LoadCorpus(*corpusPath, *wantRef)
	if err != nil {
		fmt.Fprintf(os.Stderr, "corpus: %v\n", err)
		os.Exit(1)
	}
	decide := func(test parity.CorpusCase) (string, error) {
		return agent.PwshEscalationVerdict(test.Requested, test.Justification,
			test.HasRequest, test.HasJustification, test.EffectiveMode)
	}
	mismatches := parity.RunEscalationCorpus(corpus, decide)
	// A per-case report, so the agreement step compares case by case. Looking for a success
	// word in two logs would pass on a report that was never written.
	if reportPath := os.Getenv("PARITY_GO_REPORT"); reportPath != "" {
		cases := make([]parity.CorpusReportCase, 0, len(corpus.Cases))
		for _, test := range corpus.Cases {
			verdict, err := decide(test)
			actual := "ok"
			if err != nil {
				actual = err.Error()
			} else if verdict != "" {
				actual = verdict
			}
			cases = append(cases, parity.CorpusReportCase{Name: test.Name, Actual: actual, Expected: test.Expected})
		}
		report := parity.CorpusReport{
			Side: "go", OracleRef: corpus.OracleRef,
			Runner: "parity/cmd/corpus (production decision function)",
			Cases:  cases, Mismatches: len(mismatches),
		}
		encoded, encodeErr := report.Encode()
		if encodeErr != nil {
			fmt.Fprintf(os.Stderr, "write report: %v\n", encodeErr)
			os.Exit(1)
		}
		if writeErr := os.WriteFile(reportPath, encoded, 0o644); writeErr != nil {
			fmt.Fprintf(os.Stderr, "write report: %v\n", writeErr)
			os.Exit(1)
		}
	}
	// The report format matches the TS runner's, so the two logs can be compared mechanically
	// rather than by eye.
	fmt.Printf("corpus %s: %d cases against ref %s\n", *corpusPath, len(corpus.Cases), corpus.OracleRef)
	fmt.Printf("runner: %s\n", "parity/cmd/corpus (Go production decision function)")
	if len(mismatches) == 0 {
		fmt.Printf("all %d cases match the reference\n", len(corpus.Cases))
		return
	}
	for _, mismatch := range mismatches {
		fmt.Fprintf(os.Stderr, "MISMATCH %s\n", mismatch.String())
	}
	fmt.Fprintf(os.Stderr, "%d of %d cases diverge\n", len(mismatches), len(corpus.Cases))
	os.Exit(1)
}
