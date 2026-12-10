// Command snapshot takes one read-only copy of a source tree and prints its
// identity, so a parity run can prove which bytes it measured.
//
//	go run ./parity/cmd/snapshot -tree . -out /tmp/run/go
//	go run ./parity/cmd/snapshot -verify /tmp/run/go -id <sourceId>
//
// It writes nothing into the tree it reads, and it refuses an output path that
// already exists so a run never verifies a previous run's leftovers.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/parity"
)

const help = `Usage: go run ./parity/cmd/snapshot [options]

Take one read-only copy of a source tree and record its identity, or verify a
copy that was taken earlier. The copy is the single source both a standalone
build and a packed embed build read, so one snapshot identifies both.

Options:
  -tree DIR           the source tree to copy (never written to)
  -out DIR            the snapshot directory; must not exist yet
  -exclude LIST       comma-separated path prefixes to leave out
  -verify DIR         verify a snapshot directory instead of taking one
  -id SOURCEID        with -verify: the source id the snapshot must carry
  -json               print the result as one JSON object
  -h, --help          show this help

Exit status is 0 only when the copy was taken or verified. A changed byte, a
wrong source id, or an existing output directory is a failure.
`

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	var tree, out, exclude, verify, wantID string
	jsonOut := false
	for index := 0; index < len(args); index++ {
		arg := args[index]
		value := func() (string, error) {
			if index+1 >= len(args) {
				return "", fmt.Errorf("%s needs a value", arg)
			}
			index++
			return args[index], nil
		}
		switch arg {
		case "-h", "--help":
			fmt.Print(help)
			return nil
		case "-tree":
			var err error
			if tree, err = value(); err != nil {
				return err
			}
		case "-out":
			var err error
			if out, err = value(); err != nil {
				return err
			}
		case "-exclude":
			var err error
			if exclude, err = value(); err != nil {
				return err
			}
		case "-verify":
			var err error
			if verify, err = value(); err != nil {
				return err
			}
		case "-id":
			var err error
			if wantID, err = value(); err != nil {
				return err
			}
		case "-json":
			jsonOut = true
		default:
			return fmt.Errorf("unknown option %q; -h for help", arg)
		}
	}
	var prefixes []string
	for _, prefix := range strings.Split(exclude, ",") {
		if trimmed := strings.TrimSpace(prefix); trimmed != "" {
			prefixes = append(prefixes, trimmed)
		}
	}

	var snapshot parity.Snapshot
	var err error
	if verify != "" {
		snapshot, err = parity.VerifySnapshot(verify, wantID)
		if err != nil {
			return err
		}
	} else {
		if tree == "" || out == "" {
			return fmt.Errorf("-tree and -out are required unless -verify is given")
		}
		snapshot, err = parity.CreateSnapshot(parity.SnapshotOptions{
			Tree: tree, Out: out, Exclude: prefixes,
		})
		if err != nil {
			return err
		}
	}
	if jsonOut {
		encoded, err := json.Marshal(snapshot)
		if err != nil {
			return err
		}
		fmt.Println(string(encoded))
		return nil
	}
	absolute, _ := filepath.Abs(snapshot.Dir)
	fmt.Printf("dir:       %s\n", absolute)
	fmt.Printf("sourceId:  %s\n", snapshot.SourceID)
	fmt.Printf("commit:    %s\n", snapshot.Commit)
	fmt.Printf("dirty:     %v\n", snapshot.Dirty)
	fmt.Printf("manifest:  %s\n", snapshot.ManifestHash)
	fmt.Printf("files:     %d named, %d copied\n", snapshot.Files, snapshot.Copied)
	return nil
}
