package main

// The comparison entry point, so the agreement step is a real program rather than a regex over
// two logs.

import (
	"flag"
	"fmt"
	"os"

	"github.com/xhd2015/deepseek-harness-go/parity"
)

// compareCommand reports whether two per-case reports agree.
func compareCommand(args []string) int {
	flags := flag.NewFlagSet("compare", flag.ExitOnError)
	goReport := flags.String("go", "", "the Go side's report")
	tsReport := flags.String("ts", "", "the TypeScript side's report")
	_ = flags.Parse(args)
	if *goReport == "" || *tsReport == "" {
		fmt.Fprintln(os.Stderr, "compare needs -go <report> and -ts <report>")
		return 2
	}
	left, err := parity.LoadReport(*goReport)
	if err != nil {
		fmt.Fprintf(os.Stderr, "go report: %v\n", err)
		return 1
	}
	right, err := parity.LoadReport(*tsReport)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ts report: %v\n", err)
		return 1
	}
	problems := parity.CompareReports(left, right)
	fmt.Printf("comparing %d %s cases against %d %s cases, oracle %s\n",
		len(left.Cases), left.Side, len(right.Cases), right.Side, left.OracleRef)
	if len(problems) == 0 {
		fmt.Printf("both sides agree on all %d cases\n", len(left.Cases))
		return 0
	}
	for _, problem := range problems {
		fmt.Fprintf(os.Stderr, "DIVERGENCE %s\n", problem)
	}
	fmt.Fprintf(os.Stderr, "%d divergence(s)\n", len(problems))
	return 1
}
