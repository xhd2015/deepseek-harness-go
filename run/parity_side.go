package run

// The packed binary's parity-side subcommand.
//
// The native parity driver treats each side as a COMMAND that writes a JSON report of observed facts.
// This is the Go side's command, exposed from the packed binary itself so the driver exercises the
// product that ships rather than a harness built for the test.

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"runtime"

	"github.com/xhd2015/deepseek-harness-go/agent"
)

// runParitySide answers the driver's contract.
//
// It reads the shared case list's NAMES (the driver validated the file; this side only needs to know
// which scenarios to drive), runs each through the real tool executor, and writes the facts.
func runParitySide(args []string) {
	flags := flag.NewFlagSet("parity-side", flag.ExitOnError)
	casesPath := flags.String("cases", "", "the shared case list")
	reportPath := flags.String("report", "", "where to write the facts")
	side := flags.String("side", "go", "the side name")
	_ = flags.Parse(args)
	if *casesPath == "" || *reportPath == "" {
		fmt.Fprintln(os.Stderr, "dsh-go parity-side: -cases and -report are required")
		os.Exit(2)
	}
	specs, err := readParityCaseNames(*casesPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "dsh-go parity-side: %v\n", err)
		os.Exit(1)
	}
	report := agent.RunNativeParitySide(specs, *side, "08ba4181da9f44ad40a9778ca3f9ebb7dbc0b1cd",
		runtime.GOOS, runtime.GOARCH)
	encoded, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "dsh-go parity-side: encode: %v\n", err)
		os.Exit(1)
	}
	if err := os.WriteFile(*reportPath, append(encoded, '\n'), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "dsh-go parity-side: write: %v\n", err)
		os.Exit(1)
	}
}

// readParityCaseNames extracts each case's name, mode and approval from the shared list.
//
// The parsing is intentionally shallow: the DRIVER validated the file's structure, so this side only
// needs the three fields that decide a scenario.
func readParityCaseNames(path string) ([]agent.ParityCaseSpec, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	specs := make([]agent.ParityCaseSpec, 0)
	var current *agent.ParityCaseSpec
	for _, raw := range splitLines(string(data)) {
		text := trimSpace(raw)
		if text == "" || text[0] == '#' {
			continue
		}
		if name, ok := afterPrefix(text, "- name:"); ok {
			specs = append(specs, agent.ParityCaseSpec{Name: unquoteValue(name)})
			current = &specs[len(specs)-1]
			continue
		}
		if current == nil {
			continue
		}
		if value, ok := afterPrefix(text, "mode:"); ok {
			current.Mode = unquoteValue(value)
		}
		if value, ok := afterPrefix(text, "approval:"); ok {
			current.Approval = unquoteValue(value)
		}
	}
	if len(specs) == 0 {
		return nil, fmt.Errorf("%s names no cases", path)
	}
	return specs, nil
}

// splitLines splits on newlines, tolerating CRLF.
func splitLines(text string) []string {
	lines := make([]string, 0, 64)
	current := ""
	for _, char := range text {
		if char == '\n' {
			lines = append(lines, current)
			current = ""
			continue
		}
		if char != '\r' {
			current += string(char)
		}
	}
	if current != "" {
		lines = append(lines, current)
	}
	return lines
}

// trimSpace trims leading and trailing spaces and tabs.
func trimSpace(text string) string {
	return trimCut(text, " \t")
}

// trimCut trims any byte in cut from both ends.
func trimCut(text, cut string) string {
	start := 0
	for start < len(text) && indexByte(cut, text[start]) >= 0 {
		start++
	}
	end := len(text)
	for end > start && indexByte(cut, text[end-1]) >= 0 {
		end--
	}
	return text[start:end]
}

// indexByte is the first index of a byte in a string, or -1.
func indexByte(text string, target byte) int {
	for index := 0; index < len(text); index++ {
		if text[index] == target {
			return index
		}
	}
	return -1
}

// afterPrefix returns the value after a key prefix, when the trimmed text starts with it.
func afterPrefix(text, prefix string) (string, bool) {
	if len(text) < len(prefix) || text[:len(prefix)] != prefix {
		return "", false
	}
	return trimSpace(text[len(prefix):]), true
}

// unquoteValue strips a surrounding pair of quotes.
func unquoteValue(value string) string {
	value = trimSpace(value)
	if len(value) >= 2 && value[0] == '"' && value[len(value)-1] == '"' {
		return value[1 : len(value)-1]
	}
	return value
}
