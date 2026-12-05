package agent

import (
	"strings"
)

// Line diffs for tool_result meta, DSH's computeHunkDiffs.
//
// DSH derives one FileDiff per structuredPatch hunk with three context lines
// (packages/fs/tool-fs/src/diff.ts). This is the same shape on a Myers line diff:
// each hunk reports the old and new text it covers, a pure insertion has no old
// text, and identical texts produce no hunk at all.

// diffContext is the number of unchanged lines kept on each side of a hunk.
const diffContext = 3

type diffOpKind int

const (
	diffKeep diffOpKind = iota
	diffDelete
	diffInsert
)

type diffOp struct {
	kind diffOpKind
	text string
}

// diffLines computes a shortest edit script between two line slices (Myers).
func diffLines(oldLines, newLines []string) []diffOp {
	n, m := len(oldLines), len(newLines)
	max := n + m
	offset := max
	v := make([]int, 2*max+1)
	trace := make([][]int, 0, max+1)
	for d := 0; d <= max; d++ {
		snapshot := make([]int, len(v))
		copy(snapshot, v)
		trace = append(trace, snapshot)
		for k := -d; k <= d; k += 2 {
			var x int
			if k == -d || (k != d && v[offset+k-1] < v[offset+k+1]) {
				x = v[offset+k+1]
			} else {
				x = v[offset+k-1] + 1
			}
			y := x - k
			for x < n && y < m && oldLines[x] == newLines[y] {
				x++
				y++
			}
			v[offset+k] = x
			if x >= n && y >= m {
				return backtrack(trace, oldLines, newLines, offset)
			}
		}
	}
	return nil
}

func backtrack(trace [][]int, oldLines, newLines []string, offset int) []diffOp {
	x, y := len(oldLines), len(newLines)
	ops := make([]diffOp, 0, x+y)
	for d := len(trace) - 1; d >= 0; d-- {
		v := trace[d]
		k := x - y
		var prevK int
		if k == -d || (k != d && v[offset+k-1] < v[offset+k+1]) {
			prevK = k + 1
		} else {
			prevK = k - 1
		}
		prevX := v[offset+prevK]
		prevY := prevX - prevK
		for x > prevX && y > prevY {
			ops = append(ops, diffOp{kind: diffKeep, text: oldLines[x-1]})
			x--
			y--
		}
		if d == 0 {
			break
		}
		if x == prevX {
			ops = append(ops, diffOp{kind: diffInsert, text: newLines[y-1]})
			y--
		} else {
			ops = append(ops, diffOp{kind: diffDelete, text: oldLines[x-1]})
			x--
		}
	}
	for left, right := 0, len(ops)-1; left < right; left, right = left+1, right-1 {
		ops[left], ops[right] = ops[right], ops[left]
	}
	return ops
}

// computeHunkDiffs returns one hunk per changed region with diffContext lines of
// context, matching the shape stored on write/edit/apply_patch results.
func computeHunkDiffs(path, before, after string) []map[string]any {
	oldLines := splitDiffLines(before)
	newLines := splitDiffLines(after)
	ops := diffLines(oldLines, newLines)
	type hunk struct {
		old []string
		new []string
	}
	hunks := make([]hunk, 0)
	var current *hunk
	pendingContext := make([]string, 0, diffContext)
	flush := func() {
		if current != nil && (len(current.old) > 0 || len(current.new) > 0) {
			hunks = append(hunks, *current)
		}
		current = nil
	}
	for _, op := range ops {
		switch op.kind {
		case diffKeep:
			if current == nil {
				pendingContext = append(pendingContext, op.text)
				if len(pendingContext) > diffContext {
					pendingContext = pendingContext[1:]
				}
				continue
			}
			current.old = append(current.old, op.text)
			current.new = append(current.new, op.text)
			pendingContext = append(pendingContext, op.text)
			if len(pendingContext) > diffContext*2 {
				// Enough distance from the next change to close this hunk.
				flush()
				pendingContext = pendingContext[len(pendingContext)-diffContext:]
			}
		case diffDelete, diffInsert:
			if current == nil {
				current = &hunk{old: append([]string{}, pendingContext...), new: append([]string{}, pendingContext...)}
				pendingContext = nil
			}
			if op.kind == diffDelete {
				current.old = append(current.old, op.text)
			} else {
				current.new = append(current.new, op.text)
			}
		}
	}
	flush()
	if len(hunks) == 0 {
		return nil
	}
	diffs := make([]map[string]any, 0, len(hunks))
	for _, item := range hunks {
		oldText := any(nil)
		if len(item.old) > 0 {
			oldText = strings.Join(item.old, "\n")
		}
		diffs = append(diffs, map[string]any{
			"path":    path,
			"oldText": oldText,
			"newText": strings.Join(item.new, "\n"),
		})
	}
	return diffs
}

func splitDiffLines(text string) []string {
	if text == "" {
		return nil
	}
	lines := strings.Split(text, "\n")
	if len(lines) > 0 && lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	return lines
}
