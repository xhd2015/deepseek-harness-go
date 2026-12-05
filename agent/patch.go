package agent

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

// A Codex-compatible patch: parse, match, and apply without touching the disk.
//
// The parser and matcher follow OpenAI Codex rust-v0.158.0 (parser.rs,
// seek_sequence.rs, file_update.rs) the way DSH's fs-patch package does, so the
// same patch text produces the same result here and in DSH. Only the syntax is
// shared: reading and writing stay in this package and go through the same path
// guards as edit/write.

// PatchParseError is a syntax failure with a one-based line in the input.
type PatchParseError struct {
	Line   int
	Reason string
}

func (e *PatchParseError) Error() string {
	return fmt.Sprintf("Invalid patch at line %d: %s", e.Line, e.Reason)
}

// PatchHunk is one contiguous change inside an update operation.
type PatchHunk struct {
	LineNumber  int
	Context     string
	OldLines    []string
	NewLines    []string
	IsEndOfFile bool
}

// PatchOperation is one file effect in patch order.
type PatchOperation struct {
	Index      int
	Kind       string // add | update | delete | move
	Path       string
	Content    string
	Hunks      []PatchHunk
	MoveTo     string
	LineNumber int
}

const (
	patchBegin  = "*** Begin Patch"
	patchEnd    = "*** End Patch"
	patchEOF    = "*** End of File"
	patchMove   = "*** Move to: "
	patchAdd    = "*** Add File: "
	patchDelete = "*** Delete File: "
	patchUpdate = "*** Update File: "
)

func trimPatchSpace(value string) string {
	return strings.TrimSpace(value)
}

func trimPatchEnd(value string) string {
	return strings.TrimRightFunc(value, unicode.IsSpace)
}

type patchInputLine struct {
	Text   string
	Number int
}

func patchLines(patch string) ([]patchInputLine, error) {
	leading := patch[:len(patch)-len(strings.TrimLeftFunc(patch, unicode.IsSpace))]
	offset := strings.Count(leading, "\n")
	trimmed := strings.TrimSpace(patch)
	raw := strings.Split(trimmed, "\n")
	lines := make([]patchInputLine, 0, len(raw))
	for index, text := range raw {
		lines = append(lines, patchInputLine{Text: strings.TrimSuffix(text, "\r"), Number: offset + index + 1})
	}
	if len(lines) >= 4 {
		first := lines[0].Text
		last := lines[len(lines)-1].Text
		if (first == "<<EOF" || first == "<<'EOF'" || first == `<<"EOF"`) && strings.HasSuffix(last, "EOF") {
			lines = lines[1 : len(lines)-1]
		}
	}
	if len(lines) < 2 {
		number := 1
		if len(lines) > 0 {
			number = lines[0].Number
		}
		return nil, &PatchParseError{Line: number, Reason: fmt.Sprintf("Expected '%s'", patchBegin)}
	}
	if trimPatchSpace(lines[0].Text) != patchBegin {
		return nil, &PatchParseError{Line: lines[0].Number, Reason: fmt.Sprintf("Expected '%s'", patchBegin)}
	}
	if trimPatchSpace(lines[len(lines)-1].Text) != patchEnd {
		return nil, &PatchParseError{Line: lines[len(lines)-1].Number, Reason: fmt.Sprintf("Expected '%s'", patchEnd)}
	}
	return lines, nil
}

func patchEmptyHunk(hunk PatchHunk) bool {
	return len(hunk.OldLines) == 0 && len(hunk.NewLines) == 0
}

func ensureUpdateComplete(operations []PatchOperation, lineNumber int) error {
	if len(operations) == 0 || operations[len(operations)-1].Kind != "update" {
		return nil
	}
	operation := operations[len(operations)-1]
	if len(operation.Hunks) == 0 {
		return &PatchParseError{Line: operation.LineNumber, Reason: fmt.Sprintf("Update for '%s' requires at least one hunk", operation.Path)}
	}
	if patchEmptyHunk(operation.Hunks[len(operation.Hunks)-1]) {
		return &PatchParseError{Line: lineNumber, Reason: "Update hunk must contain context, added, or removed lines"}
	}
	return nil
}

func newPatchHunk(lineNumber int) PatchHunk {
	return PatchHunk{LineNumber: lineNumber}
}

func readUpdateLine(operation *PatchOperation, line patchInputLine) error {
	text := trimPatchEnd(line.Text)
	previousIndex := len(operation.Hunks) - 1
	var previous *PatchHunk
	if previousIndex >= 0 {
		previous = &operation.Hunks[previousIndex]
	}
	marker := text == "@@" || strings.HasPrefix(text, "@@ ")
	if previous != nil && previous.IsEndOfFile {
		if text == "" {
			return nil
		}
		if !marker {
			return &PatchParseError{Line: line.Number, Reason: "Expected '@@' after '*** End of File'"}
		}
	}
	if previous == nil && operation.MoveTo == "" && strings.HasPrefix(text, patchMove) {
		operation.MoveTo = text[len(patchMove):]
		return nil
	}
	if marker {
		if previous != nil && patchEmptyHunk(*previous) {
			return &PatchParseError{Line: line.Number, Reason: "Update hunk must contain context, added, or removed lines"}
		}
		hunk := newPatchHunk(line.Number)
		if strings.HasPrefix(text, "@@ ") {
			hunk.Context = text[3:]
		}
		operation.Hunks = append(operation.Hunks, hunk)
		return nil
	}
	if text == patchEOF {
		if previous != nil {
			if patchEmptyHunk(*previous) {
				return &PatchParseError{Line: line.Number, Reason: "Update hunk must contain context, added, or removed lines"}
			}
			operation.Hunks[previousIndex].IsEndOfFile = true
		}
		return nil
	}
	prefix := byte(' ')
	if line.Text != "" {
		prefix = line.Text[0]
	}
	if line.Text != "" && prefix != ' ' && prefix != '+' && prefix != '-' {
		return &PatchParseError{Line: line.Number, Reason: "Expected a context (' '), added ('+'), removed ('-') line, or '@@'"}
	}
	if previous == nil {
		operation.Hunks = append(operation.Hunks, newPatchHunk(line.Number))
		previousIndex = len(operation.Hunks) - 1
	}
	hunk := &operation.Hunks[previousIndex]
	content := ""
	if line.Text != "" {
		content = line.Text[1:]
	}
	switch prefix {
	case '+':
		hunk.NewLines = append(hunk.NewLines, content)
	case '-':
		hunk.OldLines = append(hunk.OldLines, content)
	default:
		hunk.OldLines = append(hunk.OldLines, content)
		hunk.NewLines = append(hunk.NewLines, content)
	}
	return nil
}

// parsePatch parses one Codex-style patch without reading or writing files.
func parsePatch(patch string) ([]PatchOperation, error) {
	lines, err := patchLines(patch)
	if err != nil {
		return nil, err
	}
	operations := make([]PatchOperation, 0)
	ended := false
	for index := 1; index < len(lines); index++ {
		line := lines[index]
		header := trimPatchSpace(line.Text)
		last := index == len(lines)-1
		if len(operations) > 0 && operations[len(operations)-1].Kind == "update" && !last {
			header = trimPatchEnd(line.Text)
		}
		if ended && !last {
			if trimPatchSpace(line.Text) != "" {
				return nil, &PatchParseError{Line: line.Number, Reason: fmt.Sprintf("Unexpected content after '%s'", patchEnd)}
			}
			continue
		}
		switch {
		case header == patchEnd:
			if err := ensureUpdateComplete(operations, line.Number); err != nil {
				return nil, err
			}
			ended = true
		case strings.HasPrefix(header, patchAdd):
			if err := ensureUpdateComplete(operations, line.Number); err != nil {
				return nil, err
			}
			operations = append(operations, PatchOperation{Index: len(operations), Kind: "add", Path: header[len(patchAdd):], LineNumber: line.Number})
		case strings.HasPrefix(header, patchDelete):
			if err := ensureUpdateComplete(operations, line.Number); err != nil {
				return nil, err
			}
			operations = append(operations, PatchOperation{Index: len(operations), Kind: "delete", Path: header[len(patchDelete):], LineNumber: line.Number})
		case strings.HasPrefix(header, patchUpdate):
			if err := ensureUpdateComplete(operations, line.Number); err != nil {
				return nil, err
			}
			operations = append(operations, PatchOperation{Index: len(operations), Kind: "update", Path: header[len(patchUpdate):], LineNumber: line.Number})
		case len(operations) == 0 && strings.HasPrefix(header, "*** Environment ID:"):
			return nil, &PatchParseError{Line: line.Number, Reason: "Environment ID headers are unsupported; the caller selects the filesystem provider"}
		case len(operations) > 0 && operations[len(operations)-1].Kind == "add" && strings.HasPrefix(line.Text, "+"):
			operation := &operations[len(operations)-1]
			operation.Content += line.Text[1:] + "\n"
		case len(operations) > 0 && operations[len(operations)-1].Kind == "update":
			if err := readUpdateLine(&operations[len(operations)-1], line); err != nil {
				return nil, err
			}
		default:
			return nil, &PatchParseError{Line: line.Number, Reason: "Expected an Add File, Delete File, or Update File header; added content must start with +"}
		}
	}
	return operations, nil
}

func trimWhitespace(value string, leading bool) string {
	start, end := 0, len(value)
	if leading {
		for start < end {
			r, size := utf8.DecodeRuneInString(value[start:])
			if !unicode.IsSpace(r) {
				break
			}
			start += size
		}
	}
	for end > start {
		r, size := utf8.DecodeLastRuneInString(value[:end])
		if !unicode.IsSpace(r) {
			break
		}
		end -= size
	}
	return value[start:end]
}

var (
	patchDashPunct   = regexp.MustCompile("[\u2010-\u2015\u2212]")
	patchQuotePunct  = regexp.MustCompile("[\u2018-\u201B]")
	patchDQoutePunct = regexp.MustCompile("[\u201C-\u201F]")
	patchSpacePunct  = regexp.MustCompile("[\u00A0\u2002-\u200A\u202F\u205F\u3000]")
)

func normalizePunctuation(value string) string {
	value = trimWhitespace(value, true)
	value = patchDashPunct.ReplaceAllString(value, "-")
	value = patchQuotePunct.ReplaceAllString(value, "'")
	value = patchDQoutePunct.ReplaceAllString(value, `"`)
	return patchSpacePunct.ReplaceAllString(value, " ")
}

type patchNormalize func(string) string

var patchMatchPasses = []patchNormalize{
	func(value string) string { return value },
	func(value string) string { return trimWhitespace(value, false) },
	func(value string) string { return trimWhitespace(value, true) },
	normalizePunctuation,
}

// seekPatchSequence finds the first position where pattern matches, trying each
// normalization pass in order.
func seekPatchSequence(lines, pattern []string, start int, eof bool) (int, bool) {
	if len(pattern) == 0 {
		return start, true
	}
	if len(pattern) > len(lines) {
		return 0, false
	}
	last := len(lines) - len(pattern)
	first := start
	if eof {
		first = last
	}
	for _, normalize := range patchMatchPasses {
		expected := make([]string, len(pattern))
		for index, line := range pattern {
			expected[index] = normalize(line)
		}
		for index := first; index <= last; index++ {
			matched := true
			for offset := range expected {
				if normalize(lines[index+offset]) != expected[offset] {
					matched = false
					break
				}
			}
			if matched {
				return index, true
			}
		}
	}
	return 0, false
}

// applyHunks applies parsed hunks to LF text, returning the new text or the
// first hunk that could not be matched.
func applyHunks(before string, hunks []PatchHunk) (string, *PatchHunk, error) {
	original := strings.Split(before, "\n")
	if len(original) > 0 && original[len(original)-1] == "" {
		original = original[:len(original)-1]
	}
	type replacement struct {
		start     int
		oldLength int
		newLines  []string
	}
	replacements := make([]replacement, 0, len(hunks))
	lineIndex := 0
	for _, hunk := range hunks {
		if hunk.Context != "" {
			found, ok := seekPatchSequence(original, []string{hunk.Context}, lineIndex, false)
			if !ok {
				failed := hunk
				return "", &failed, fmt.Errorf("context not found")
			}
			lineIndex = found + 1
		}
		if len(hunk.OldLines) == 0 {
			start := len(original)
			if len(original) > 0 && original[len(original)-1] == "" {
				start = len(original) - 1
			}
			replacements = append(replacements, replacement{start: start, newLines: hunk.NewLines})
			continue
		}
		pattern := hunk.OldLines
		newLines := hunk.NewLines
		found, ok := seekPatchSequence(original, pattern, lineIndex, hunk.IsEndOfFile)
		if !ok && len(pattern) > 0 && pattern[len(pattern)-1] == "" {
			pattern = pattern[:len(pattern)-1]
			if len(newLines) > 0 && newLines[len(newLines)-1] == "" {
				newLines = newLines[:len(newLines)-1]
			}
			found, ok = seekPatchSequence(original, pattern, lineIndex, hunk.IsEndOfFile)
		}
		if !ok {
			failed := hunk
			return "", &failed, fmt.Errorf("old lines not found")
		}
		replacements = append(replacements, replacement{start: found, oldLength: len(pattern), newLines: newLines})
		lineIndex = found + len(pattern)
	}
	sort.SliceStable(replacements, func(i, j int) bool { return replacements[i].start < replacements[j].start })
	lines := original
	for index := len(replacements) - 1; index >= 0; index-- {
		replacement := replacements[index]
		merged := make([]string, 0, len(lines)-replacement.oldLength+len(replacement.newLines))
		merged = append(merged, lines[:replacement.start]...)
		merged = append(merged, replacement.newLines...)
		merged = append(merged, lines[replacement.start+replacement.oldLength:]...)
		lines = merged
	}
	if len(lines) == 0 || lines[len(lines)-1] != "" {
		lines = append(lines, "")
	}
	return strings.Join(lines, "\n"), nil, nil
}
