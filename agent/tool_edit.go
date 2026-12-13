package agent

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"
)

// editGuidance is DSH's sentence, verbatim. It carries the read-first habit this
// backend no longer enforces; the digest itself is taught once, in the read
// section, and then offered in the result it belongs to (`hint="pass to edit"`).
// Repeating it in all three sections cost 499 characters and taught the same
// thing three times.
const editGuidance = "Read a file before editing it unless you just created or edited it in this session."

func (e *ToolExecutor) edit(ctx context.Context, inv ToolInvocation, args map[string]any) ToolOutcome {
	filePath, ok := stringArg(args, "file_path")
	if !ok || strings.TrimSpace(filePath) == "" {
		return ToolOutcome{Text: "file_path must be a non-empty string", IsError: true}
	}
	oldString, ok := stringArg(args, "old_string")
	if !ok || oldString == "" {
		return ToolOutcome{Text: "old_string must be a non-empty string", IsError: true}
	}
	newString, ok := stringArg(args, "new_string")
	if !ok {
		return ToolOutcome{Text: "new_string must be a string", IsError: true}
	}
	if oldString == newString {
		return ToolOutcome{Text: "old_string and new_string must differ", IsError: true}
	}
	if err := ctx.Err(); err != nil {
		return ToolOutcome{Text: err.Error(), IsError: true}
	}
	target, display, err := e.resolvePath(inv, filePath, false)
	if err != nil {
		return ToolOutcome{Text: fmt.Sprintf("cannot edit %q: %s", display, pathErrorText(err)), IsError: true}
	}
	if err := e.allowMutation(inv, target, display); err != nil {
		return ToolOutcome{Text: err.Error(), IsError: true}
	}
	info, err := os.Stat(target)
	if err != nil {
		return ToolOutcome{Text: fmt.Sprintf("cannot edit %q: %s", display, pathErrorText(err)), IsError: true}
	}
	if !info.Mode().IsRegular() {
		return ToolOutcome{Text: fmt.Sprintf("cannot edit %q: not a regular file", display), IsError: true}
	}
	raw, err := os.ReadFile(target)
	if err != nil {
		return ToolOutcome{Text: fmt.Sprintf("cannot edit %q: %v", display, err), IsError: true}
	}
	if bytes.IndexByte(raw, 0) >= 0 {
		return ToolOutcome{Text: fmt.Sprintf("cannot edit %q: binary file", display), IsError: true}
	}
	if !utf8.Valid(raw) {
		return ToolOutcome{Text: fmt.Sprintf("cannot edit %q: invalid UTF-8 text", display), IsError: true}
	}
	lineEndings := detectLineEndings(string(raw))
	content := normalizeLineEndings(string(raw))
	// The digest is taken over the bytes on disk, before normalization: a CRLF
	// file must compare equal to the digest a read of it reported.
	preDigest := fileDigestOfBytes(raw)
	suppliedDigest, _ := stringArg(args, "file_digest")
	warning, digestStatus := digestVerdict(suppliedDigest, preDigest, info.Size())
	oldNorm := normalizeLineEndings(oldString)
	replacements := strings.Count(content, oldNorm)
	if replacements == 0 {
		return ToolOutcome{
			Text:    failureDocument(fmt.Sprintf("old_string was not found in %q", display), warning),
			IsError: true,
			Meta:    digestMeta("", digestStatus, false),
		}
	}
	replaceAll := boolArg(args, "replace_all")
	if !replaceAll && replacements > 1 {
		return ToolOutcome{
			Text:    failureDocument(fmt.Sprintf("old_string matched %d times in %q; provide a more specific old_string or set replace_all to true", replacements, display), warning),
			IsError: true,
			Meta:    digestMeta("", digestStatus, false),
		}
	}
	updated := strings.Replace(content, oldNorm, normalizeLineEndings(newString), 1)
	if replaceAll {
		updated = strings.ReplaceAll(content, oldNorm, normalizeLineEndings(newString))
	}
	written := []byte(restoreLineEndings(updated, lineEndings))
	if err := writeFileAtomic(target, written, info.Mode().Perm()); err != nil {
		return ToolOutcome{Text: fmt.Sprintf("cannot edit %q: %v", display, err), IsError: true}
	}
	// The digest returned is the file as it now stands, so an edit may follow
	// this one without a fresh read.
	postDigest := fileDigestOfBytes(written)
	summary := fmt.Sprintf("The file %s has been updated successfully.", filepath.ToSlash(target))
	if replaceAll {
		summary = fmt.Sprintf("The file %s has been updated. All occurrences were successfully replaced.", filepath.ToSlash(target))
	}
	return ToolOutcome{
		Text: mutationDocument(filepath.ToSlash(target), summary, postDigest, warning),
		Meta: digestMeta(postDigest, digestStatus, true),
	}
}

func normalizeLineEndings(text string) string {
	return strings.ReplaceAll(text, "\r\n", "\n")
}

func detectLineEndings(text string) string {
	sample := text
	if len(sample) > 4096 {
		sample = sample[:4096]
	}
	crlf := strings.Count(sample, "\r\n")
	lf := strings.Count(sample, "\n") - crlf
	if crlf > lf {
		return "CRLF"
	}
	return "LF"
}

func restoreLineEndings(text, style string) string {
	if style != "CRLF" {
		return text
	}
	return strings.ReplaceAll(normalizeLineEndings(text), "\n", "\r\n")
}
