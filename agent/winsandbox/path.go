package winsandbox

import (
	"sort"
	"strings"
)

// canonicalSlashes normalizes a Windows path spelling for comparison: forward
// slashes, no trailing separator, and no leading "./".
func canonicalSlashes(path string) string {
	trimmed := strings.TrimSpace(path)
	if trimmed == "" {
		return ""
	}
	trimmed = strings.ReplaceAll(trimmed, `\`, "/")
	for strings.Contains(trimmed, "//") {
		trimmed = strings.ReplaceAll(trimmed, "//", "/")
	}
	// A drive root keeps its separator: "C:/" must not become "C:".
	if len(trimmed) > 1 {
		trimmed = strings.TrimSuffix(trimmed, "/")
	}
	return trimmed
}

// toLower lowercases ASCII, which is what a Windows path comparison needs and
// is deliberately independent of the host's locale.
func toLower(text string) string {
	out := []byte(text)
	for index, char := range out {
		if char >= 'A' && char <= 'Z' {
			out[index] = char + ('a' - 'A')
		}
	}
	return string(out)
}

// sortStringsFold sorts "NAME=value" entries by name, case-insensitively, which is
// the order Windows expects inside an environment block.
func sortStringsFold(entries []string) {
	sort.SliceStable(entries, func(i, j int) bool {
		left := entries[i]
		right := entries[j]
		if name, _, ok := strings.Cut(left, "="); ok {
			left = name
		}
		if name, _, ok := strings.Cut(right, "="); ok {
			right = name
		}
		return toLower(left) < toLower(right)
	})
}
