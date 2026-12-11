package agent

// Shared pieces the two shell tools both need, so their argument handling cannot
// drift.

import (
	"fmt"
	"path/filepath"
	"strings"
)

// shellWorkdir resolves the `workdir` argument against the session's workspace,
// applying the same rules the bash path has always used.
func (e *ToolExecutor) shellWorkdir(inv ToolInvocation, args map[string]any) (string, error) {
	base, err := e.baseDir(inv)
	if err != nil {
		return "", err
	}
	workdir := base
	raw, present := args["workdir"]
	if !present {
		return workdir, nil
	}
	text, ok := raw.(string)
	if !ok || strings.TrimSpace(text) == "" {
		return "", fmt.Errorf("invalid workdir: expected a non-empty string")
	}
	workdir = text
	if !filepath.IsAbs(workdir) {
		workdir = filepath.Join(base, workdir)
	}
	resolved, err := canonicalDir(workdir)
	if err != nil {
		return "", fmt.Errorf("invalid workdir: %v", err)
	}
	return resolved, nil
}
