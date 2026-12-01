package main

// Command models-report prints how many recorded selections a patch can still resolve.
// It exists because the migration's whole risk is a selection that silently
// falls back to the default model, and a claim about how many of those there are
// has to be a command someone else can run.

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
)

func main() {
	patch := ""
	sessionsRoot := ""
	// A probe session this tool did not create still counts as a conversation,
	// so a run that produced one must be able to say so rather than inflate the
	// denominator.
	var exclude []string
	for index := 1; index < len(os.Args); index++ {
		switch os.Args[index] {
		case "--patch":
			index++
			patch = os.Args[index]
		case "--sessions":
			index++
			sessionsRoot = os.Args[index]
		case "--exclude":
			index++
			exclude = append(exclude, os.Args[index])
		}
	}
	if patch == "" {
		home, _ := os.UserHomeDir()
		patch = filepath.Join(home, ".dsh-go", "profiles", "web", "cordis.patch.yml")
	}
	if sessionsRoot == "" {
		home, _ := os.UserHomeDir()
		sessionsRoot = filepath.Join(home, ".dsh-go", "sessions")
	}
	catalog, err := modelconfig.LoadPatch(patch)
	if err != nil {
		fmt.Fprintf(os.Stderr, "models-report: %v\n", err)
		os.Exit(1)
	}
	last, events := lastSelections(sessionsRoot, exclude)
	fmt.Printf("patch    %s\n", patch)
	fmt.Printf("sessions %d with a recorded selection (%d selection events)\n", len(last), events)
	fmt.Println()
	fmt.Printf("%-30s %8s %10s\n", "provider", "sessions", "resolves")
	fmt.Printf("%-30s %8s %10s\n", strings.Repeat("-", 30), "--------", "----------")
	byProvider := map[string][2]int{}
	names := map[string]bool{}
	for _, selection := range last {
		names[selection.Provider] = true
	}
	for name := range names {
		byProvider[name] = [2]int{}
	}
	var lastNames []string
	for name := range last {
		lastNames = append(lastNames, name)
	}
	sort.Strings(lastNames)
	for _, name := range lastNames {
		selection := last[name]
		counts := byProvider[selection.Provider]
		counts[0]++
		if _, err := catalog.Resolve(selection); err == nil {
			counts[1]++
		}
		byProvider[selection.Provider] = counts
	}
	sorted := make([]string, 0, len(names))
	for name := range names {
		sorted = append(sorted, name)
	}
	sort.Slice(sorted, func(i, j int) bool {
		left, right := byProvider[sorted[i]], byProvider[sorted[j]]
		if left[0] != right[0] {
			return left[0] > right[0]
		}
		return sorted[i] < sorted[j]
	})
	total, resolved := 0, 0
	for _, name := range sorted {
		counts := byProvider[name]
		total += counts[0]
		resolved += counts[1]
		fmt.Printf("%-30s %8d %10d\n", name, counts[0], counts[1])
	}
	fmt.Printf("%-30s %8d %10d\n", "TOTAL", total, resolved)
	if total > 0 {
		fmt.Printf("resolvable %d/%d (%.0f%%)\n", resolved, total, 100*float64(resolved)/float64(total))
	}
}

// lastSelections reads the last model/selection of every session.
//
// Per session, not per event: a session that changed models three times is one
// conversation on the route it ended with, and counting every change would
// weight a session by how often its reader switched.
func lastSelections(root string, exclude []string) (map[string]modelconfig.Selection, int) {
	plain, _ := filepath.Glob(filepath.Join(root, "*", "*", "session.v4.jsonl"))
	zstd, _ := filepath.Glob(filepath.Join(root, "*", "*", "session.v4.jsonl.zstd"))
	paths := append(plain, zstd...)
	sort.Strings(paths)
	last := map[string]modelconfig.Selection{}
	events := 0
	for _, path := range paths {
		var raw []byte
		if strings.HasSuffix(path, ".zstd") {
			raw, _ = exec.Command("zstd", "-dc", path).Output()
		} else {
			raw, _ = os.ReadFile(path)
		}
		name := filepath.Base(filepath.Dir(path))
		if matchesAny(name, exclude) {
			continue
		}
		for _, line := range strings.Split(string(raw), "\n") {
			var event struct {
				Type string                     `json:"type"`
				Data map[string]json.RawMessage `json:"data"`
			}
			if json.Unmarshal([]byte(line), &event) != nil || event.Type != "model/selection" {
				continue
			}
			var provider, model string
			_ = json.Unmarshal(event.Data["provider"], &provider)
			_ = json.Unmarshal(event.Data["model"], &model)
			if strings.TrimSpace(provider) == "" {
				continue
			}
			events++
			last[name] = modelconfig.Selection{Provider: provider, Model: model}
		}
	}
	return last, events
}

// matchesAny reports whether a session directory name contains one of the
// substrings, so a probe can be named by whatever distinguishes it.
func matchesAny(name string, needles []string) bool {
	for _, needle := range needles {
		if needle != "" && strings.Contains(name, needle) {
			return true
		}
	}
	return false
}
