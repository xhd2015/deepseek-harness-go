package agent

import (
	"context"
	"fmt"
	"os"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/llm"
)

// apply_patch: one Codex-style patch for add, update, delete, and move.
//
// DSH's tool (packages/fs/tool-fs/src/apply-patch.ts) parses the whole patch,
// preflights every operation without writing, then commits in order and stops at
// the first failure without rollback. The description, guidance and argument text
// below are DSH's, so a model sees the same tool in both implementations.

const applyPatchToolName = "apply_patch"

const applyPatchDescription = "Create, update, delete, or move UTF-8 text files with one patch; " +
	"prefer it over multiple edit calls when a change spans several files or separated regions."

const applyPatchGuidance = "Prefer apply_patch over separate edit calls for changes across files or separated regions. " +
	"Give every hunk enough surrounding context lines to match one place in the current file. " +
	"The whole patch is checked first (syntax, hunk matching, missing files) and a rejected patch changes nothing; " +
	"once applying starts, operations run in order, stop at the first failure, and are not rolled back, so re-read affected files before retrying when needed."

const applyPatchInputDescription = "Patch text: start with *** Begin Patch and end with *** End Patch. " +
	"Use *** Add File: path with + lines; *** Update File: path, optionally followed by *** Move to: path, " +
	"with @@ or @@ context and space-prefixed context, + added, or - removed lines; " +
	"*** End of File anchors the last hunk to the file end. Use *** Delete File: path to delete. " +
	"Paths are relative to the Session working directory."

// patchChange is one file's before/after text; a nil pointer marks absence.
type patchChange struct {
	Path   string
	Before *string
	After  *string
}

// patchOutcome is one operation's committed result.
type patchOutcome struct {
	Index       int
	Kind        string
	Path        string
	Destination string
	PatchLine   int
	Status      string
	Code        string
	Message     string
	HunkLine    int
	Changes     []patchChange
}

// patchReport is the tool's structured value (DSH's PatchToolValue).
type patchReport struct {
	Phase         string
	Cancelled     bool
	Operations    []patchOutcome
	AffectedPaths []string
}

// applyPatchDefinition is the tool schema. Only `input` is registered: DSH adds
// sandbox escalation fields when its sandbox declares modes, which this backend
// has no approval model for.
func applyPatchDefinition() llm.ToolDef {
	return llm.ToolDef{
		Name:        applyPatchToolName,
		Description: applyPatchDescription,
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"input": map[string]any{"type": "string", "description": applyPatchInputDescription},
			},
			"required":             []any{"input"},
			"additionalProperties": false,
		},
	}
}

func (e *ToolExecutor) applyPatch(ctx context.Context, inv ToolInvocation, args map[string]any) (string, ToolOutcome) {
	input, ok := stringArg(args, "input")
	if !ok || strings.TrimSpace(input) == "" {
		return "input must be a non-empty string", ToolOutcome{IsError: true}
	}
	if err := ctx.Err(); err != nil {
		return err.Error(), ToolOutcome{IsError: true}
	}
	operations, err := parsePatch(input)
	if err != nil {
		return err.Error(), ToolOutcome{IsError: true}
	}
	if len(operations) == 0 {
		return "Success. No operations in patch.", ToolOutcome{}
	}
	report, refusal := e.commitPatch(ctx, inv, operations)
	if refusal != "" {
		return refusal, ToolOutcome{IsError: true}
	}
	return renderPatchReport(report), ToolOutcome{Meta: patchReportMeta(report)}
}

type plannedPatch struct {
	operation   PatchOperation
	target      string
	display     string
	destination string
	dstDisplay  string
	content     string
	before      *string
}

// commitPatch preflights every operation, then commits in order.
func (e *ToolExecutor) commitPatch(ctx context.Context, inv ToolInvocation, operations []PatchOperation) (patchReport, string) {
	planned := make([]plannedPatch, 0, len(operations))
	simulated := map[string]string{}
	refusals := make([]string, 0)
	for _, operation := range operations {
		item := plannedPatch{operation: operation}
		target, display, err := e.resolvePath(inv, operation.Path, true)
		if err != nil {
			refusals = append(refusals, fmt.Sprintf("- operation %d (%s %s, patch line %d): %v",
				operation.Index+1, operation.Kind, operation.Path, operation.LineNumber, pathErrorText(err)))
			continue
		}
		item.target, item.display = target, display
		if operation.MoveTo != "" {
			item.operation.Kind = "move"
			dst, dstDisplay, err := e.resolvePath(inv, operation.MoveTo, true)
			if err != nil {
				refusals = append(refusals, fmt.Sprintf("- operation %d (move %s -> %s, patch line %d): %v",
					operation.Index+1, operation.Path, operation.MoveTo, operation.LineNumber, pathErrorText(err)))
				continue
			}
			item.destination, item.dstDisplay = dst, dstDisplay
		}
		content, known := simulated[target]
		if !known {
			info, statErr := os.Lstat(target)
			switch {
			case statErr == nil && info.Mode()&os.ModeSymlink != 0:
				refusals = append(refusals, fmt.Sprintf("- operation %d (%s %s, patch line %d): PATCH_SYMLINK_SOURCE: refusing to rewrite a symbolic link",
					operation.Index+1, operation.Kind, display, operation.LineNumber))
				continue
			case statErr == nil && operation.Kind != "delete" && !info.Mode().IsRegular():
				refusals = append(refusals, patchRefusal(operation, display,
					fmt.Sprintf("cannot modify %q: not a regular file", display)))
				continue
			case statErr == nil:
				raw, readErr := os.ReadFile(target)
				if readErr != nil {
					refusals = append(refusals, fmt.Sprintf("- operation %d (%s %s, patch line %d): %v",
						operation.Index+1, operation.Kind, display, operation.LineNumber, readErr))
					continue
				}
				content = normalizeLineEndings(string(raw))
			case os.IsNotExist(statErr):
				// Absence is only legal for add.
			default:
				refusals = append(refusals, fmt.Sprintf("- operation %d (%s %s, patch line %d): %v",
					operation.Index+1, operation.Kind, display, operation.LineNumber, statErr))
				continue
			}
		}
		exists := known || statOnDisk(target)
		switch operation.Kind {
		case "add":
			// DSH's add writes the path whether or not it existed: without an
			// observation policy there is no create-if-absent guard.
			item.content = operation.Content
			simulated[target] = operation.Content
		case "delete":
			if !exists {
				refusals = append(refusals, patchRefusal(operation, display,
					fmt.Sprintf("cannot delete %q: not found", display)))
				continue
			}
			before := content
			item.before = &before
			delete(simulated, target)
		case "update", "move":
			verb := "edit"
			if operation.Kind == "move" {
				verb = "move"
			}
			if !exists {
				refusals = append(refusals, patchRefusal(operation, display,
					fmt.Sprintf("cannot %s %q: not found", verb, display)))
				continue
			}
			if item.destination != "" && item.destination == target {
				refusals = append(refusals, patchRefusal(operation, display,
					fmt.Sprintf("cannot move %q to itself", display)))
				continue
			}
			if strings.IndexByte(content, 0) >= 0 {
				refusals = append(refusals, patchRefusal(operation, display,
					fmt.Sprintf("cannot patch %q: binary file", display)))
				continue
			}
			updated, failedHunk, err := applyHunks(content, operation.Hunks)
			if err != nil {
				preview := ""
				if failedHunk != nil && len(failedHunk.OldLines) > 0 {
					preview = failedHunk.OldLines[0]
				}
				refusals = append(refusals, patchRefusal(operation, display,
					fmt.Sprintf("cannot patch %q: hunk at patch line %d (oldLines) does not match — %s",
						display, failedHunk.LineNumber, preview)))
				continue
			}
			item.content = updated
			before := content
			item.before = &before
			if item.destination != "" {
				delete(simulated, target)
				simulated[item.destination] = updated
			} else {
				simulated[target] = updated
			}
		}
		planned = append(planned, item)
	}
	if len(refusals) > 0 {
		return patchReport{}, fmt.Sprintf("Patch rejected before any change (%d problems):\n%s",
			len(refusals), strings.Join(refusals, "\n"))
	}
	report := patchReport{Phase: "commit"}
	for index, item := range planned {
		if err := ctx.Err(); err != nil {
			report.Cancelled = true
			report.Operations = append(report.Operations, skippedPatchOutcomes(planned[index:])...)
			break
		}
		outcome := e.commitPatchOperation(item)
		report.Operations = append(report.Operations, outcome)
		if outcome.Status == "completed" {
			for _, change := range outcome.Changes {
				report.AffectedPaths = append(report.AffectedPaths, change.Path)
			}
			continue
		}
		report.Operations = append(report.Operations, skippedPatchOutcomes(planned[index+1:])...)
		break
	}
	return report, ""
}

// patchRefusal renders one preflight refusal the way DSH's refusalError does.
func patchRefusal(operation PatchOperation, path, message string) string {
	return fmt.Sprintf("- operation %d (%s %s, patch line %d): %s",
		operation.Index+1, operation.Kind, path, operation.LineNumber, message)
}

func statOnDisk(path string) bool {
	_, err := os.Lstat(path)
	return err == nil
}

// commitPatchOperation performs one planned operation and reports the change.
func (e *ToolExecutor) commitPatchOperation(item plannedPatch) patchOutcome {
	outcome := patchOutcome{
		Index: item.operation.Index, Kind: item.operation.Kind,
		Path: item.display, Destination: item.dstDisplay,
		PatchLine: item.operation.LineNumber,
	}
	fail := func(message string) patchOutcome {
		outcome.Status = "failed"
		outcome.Message = message
		return outcome
	}
	switch item.operation.Kind {
	case "add":
		if err := writeFileAtomic(item.target, []byte(item.content), 0o644); err != nil {
			return fail(err.Error())
		}
		after := item.content
		outcome.Status = "completed"
		outcome.Changes = []patchChange{{Path: item.display, After: &after}}
	case "delete":
		before := ""
		if item.before != nil {
			before = *item.before
		}
		if err := os.Remove(item.target); err != nil {
			return fail(err.Error())
		}
		outcome.Status = "completed"
		outcome.Changes = []patchChange{{Path: item.display, Before: &before}}
	case "update":
		before := ""
		if item.before != nil {
			before = *item.before
		}
		if err := writeFileAtomic(item.target, []byte(item.content), 0o644); err != nil {
			return fail(err.Error())
		}
		after := item.content
		outcome.Status = "completed"
		outcome.Changes = []patchChange{{Path: item.display, Before: &before, After: &after}}
	case "move":
		before := ""
		if item.before != nil {
			before = *item.before
		}
		if err := writeFileAtomic(item.destination, []byte(item.content), 0o644); err != nil {
			return fail(err.Error())
		}
		if err := os.Remove(item.target); err != nil {
			failed := fail(fmt.Sprintf("destination %s was written; source %s remains: %v", item.dstDisplay, item.display, err))
			after := item.content
			failed.Changes = []patchChange{{Path: item.display, Before: &before}, {Path: item.dstDisplay, After: &after}}
			return failed
		}
		after := item.content
		outcome.Status = "completed"
		outcome.Changes = []patchChange{{Path: item.display, Before: &before}, {Path: item.dstDisplay, After: &after}}
	}
	return outcome
}

func skippedPatchOutcomes(items []plannedPatch) []patchOutcome {
	outcomes := make([]patchOutcome, 0, len(items))
	for _, item := range items {
		outcomes = append(outcomes, patchOutcome{
			Index: item.operation.Index, Kind: item.operation.Kind, Path: item.display,
			Destination: item.dstDisplay, PatchLine: item.operation.LineNumber, Status: "skipped",
		})
	}
	return outcomes
}

// renderPatchReport is DSH's model-facing text for a commit report.
func renderPatchReport(report patchReport) string {
	completed := make([]patchOutcome, 0, len(report.Operations))
	stopped := false
	for _, outcome := range report.Operations {
		if outcome.Status == "completed" {
			completed = append(completed, outcome)
		} else {
			stopped = true
		}
	}
	if !stopped {
		lines := make([]string, 0, len(completed)+1)
		lines = append(lines, "Success. Updated the following files:")
		for _, outcome := range completed {
			lines = append(lines, patchSummaryLine(outcome))
		}
		return strings.Join(lines, "\n")
	}
	lines := []string{fmt.Sprintf("Patch stopped after %d of %d operations.", len(completed), len(report.Operations))}
	if len(completed) > 0 {
		lines = append(lines, "Completed:")
		for _, outcome := range completed {
			lines = append(lines, patchSummaryLine(outcome))
		}
	}
	for _, group := range []struct{ status, title string }{
		{"failed", "Failed:"}, {"unknown", "Outcome unknown:"}, {"skipped", "Not executed:"},
	} {
		first := true
		for _, outcome := range report.Operations {
			if outcome.Status != group.status {
				continue
			}
			if first {
				lines = append(lines, group.title)
				first = false
			}
			label := fmt.Sprintf("- operation %d (%s %s", outcome.Index+1, outcome.Kind, outcome.Path)
			if group.status == "skipped" {
				lines = append(lines, label+")")
				continue
			}
			destination := ""
			if outcome.Destination != "" {
				destination = " -> " + outcome.Destination
			}
			lines = append(lines, fmt.Sprintf("%s%s, patch line %d): %s", label, destination, outcome.PatchLine, outcome.Message))
		}
	}
	return strings.Join(lines, "\n")
}

// patchSummaryLine names one completed effect the way DSH does.
func patchSummaryLine(outcome patchOutcome) string {
	switch outcome.Kind {
	case "add":
		return "A " + outcome.Path
	case "delete":
		return "D " + outcome.Path
	case "move":
		return "M " + outcome.Destination
	default:
		return "M " + outcome.Path
	}
}

// patchReportMeta is the canonical value stored on the tool result:
// phase/cancelled/operations[].changes[{path,before,after}]/affectedPaths.
// A move records both endpoints, so its destination is never lost.
func patchReportMeta(report patchReport) map[string]any {
	operations := make([]any, 0, len(report.Operations))
	for _, outcome := range report.Operations {
		entry := map[string]any{
			"index": outcome.Index, "kind": outcome.Kind, "path": outcome.Path,
			"patchLine": outcome.PatchLine, "status": outcome.Status,
		}
		if outcome.Destination != "" {
			entry["destination"] = outcome.Destination
		}
		if outcome.Code != "" {
			entry["code"] = outcome.Code
		}
		if outcome.Message != "" {
			entry["message"] = outcome.Message
		}
		changes := make([]any, 0, len(outcome.Changes))
		for _, change := range outcome.Changes {
			item := map[string]any{"path": change.Path}
			if change.Before == nil {
				item["before"] = nil
			} else {
				item["before"] = *change.Before
			}
			if change.After == nil {
				item["after"] = nil
			} else {
				item["after"] = *change.After
			}
			changes = append(changes, item)
		}
		if len(changes) > 0 {
			entry["changes"] = changes
		}
		operations = append(operations, entry)
	}
	return map[string]any{
		"phase":         report.Phase,
		"cancelled":     report.Cancelled,
		"operations":    operations,
		"affectedPaths": report.AffectedPaths,
	}
}
