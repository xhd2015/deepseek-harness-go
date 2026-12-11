package parity

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// Module is the module a consumer replaces with the candidate snapshot.
const Module = "github.com/xhd2015/deepseek-harness-go"

// Resolution is what `go list -m` reports for that module in one module root.
type Resolution struct {
	// Path and Version are the require line's identity. Version legitimately
	// stays at whatever the consumer pinned (v0.1.89 included) even when the
	// candidate is a different tree, so it is recorded and never asserted on.
	Path    string
	Version string
	// ReplaceDir is the directory the build reads when a filesystem replace is
	// in effect, and empty when there is none.
	ReplaceDir string
	// Dir is the directory Go reports for the module itself.
	Dir string
}

// moduleJSON is the subset of `go list -m -json` this package reads.
type moduleJSON struct {
	Path    string `json:"Path"`
	Version string `json:"Version"`
	Dir     string `json:"Dir"`
	Replace *struct {
		Path    string `json:"Path"`
		Version string `json:"Version"`
		Dir     string `json:"Dir"`
	} `json:"Replace"`
}

// ResolveModule asks the go command which tree a module root's build reads.
//
// It runs in dir with goFlags applied, because the answer depends on the
// environment the build uses: a caller passing -modfile gets a different
// replace set from the same directory, and a check that ignored that would
// assert on a resolution the build never sees.
//
// The flags travel in GOFLAGS rather than before the subcommand: `-modfile` is
// a flag of `go list` and `go build`, not of the go driver itself, so
// `go -modfile=… list` is rejected outright.
func ResolveModule(dir, modulePath string, goBinary string, goFlags []string, env []string) (Resolution, error) {
	if goBinary == "" {
		goBinary = "go"
	}
	cmd := exec.Command(goBinary, "list", "-m", "-json", modulePath)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), env...)
	if len(goFlags) > 0 {
		combined := strings.TrimSpace(os.Getenv("GOFLAGS") + " " + strings.Join(goFlags, " "))
		cmd.Env = append(cmd.Env, "GOFLAGS="+combined)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return Resolution{}, fmt.Errorf("go list -m %s in %s: %w: %s", modulePath, dir, err, strings.TrimSpace(stderr.String()))
	}
	var parsed moduleJSON
	if err := json.Unmarshal(stdout.Bytes(), &parsed); err != nil {
		return Resolution{}, fmt.Errorf("decode go list -m output: %w", err)
	}
	resolution := Resolution{Path: parsed.Path, Version: parsed.Version, Dir: parsed.Dir}
	if parsed.Replace != nil {
		resolution.ReplaceDir = parsed.Replace.Dir
	}
	return resolution, nil
}

// AssertCandidate proves the build in dir reads exactly the snapshot at want.
//
// The comparison is on a canonicalized absolute path, because the same
// directory reached through a symlink or a relative spelling is the same tree
// and should not fail on spelling. Everything else about the resolution is
// recorded, not asserted: Version is allowed to remain the consumer's pinned
// version, which is precisely why an identity check on Version is a false gate.
func AssertCandidate(resolution Resolution, want string) error {
	if strings.TrimSpace(resolution.ReplaceDir) == "" {
		return fmt.Errorf("%s resolves to no filesystem replace (Version %q, Dir %q); "+
			"the build reads the module cache, not the candidate", Module, resolution.Version, resolution.Dir)
	}
	got, err := canonicalDir(resolution.ReplaceDir)
	if err != nil {
		return fmt.Errorf("canonicalize replace dir %q: %w", resolution.ReplaceDir, err)
	}
	expected, err := canonicalDir(want)
	if err != nil {
		return fmt.Errorf("canonicalize candidate %q: %w", want, err)
	}
	if got != expected {
		return fmt.Errorf("%s builds from %q, want %q", Module, got, expected)
	}
	return nil
}

// canonicalDir resolves a directory to an absolute path with symlinks
// resolved, so two spellings of one tree compare equal.
func canonicalDir(path string) (string, error) {
	absolute, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	resolved, err := filepath.EvalSymlinks(absolute)
	if err != nil {
		return "", err
	}
	return resolved, nil
}

// Isolation is the module-root copy a parity build uses, so the working
// checkout's own go.mod and go.sum are never edited.
type Isolation struct {
	// Dir is where the copied module files live.
	Dir string
	// ModFile and SumFile are the paths of the copies.
	ModFile string
	SumFile string
	// Flags is the goFlags slice a build must pass so it reads these copies.
	Flags []string
}

// IsolateModuleFiles copies go.mod and go.sum into scratch and returns the
// -modfile flags that point a build at them.
//
// Editing the checkout's own go.mod to add a replace would be a write to a
// tree this run must leave untouched, and reverting it with git checkout would
// destroy whatever the operator had uncommitted. A -modfile copy carries the
// replace instead, and Go writes its go.sum updates beside the copy.
//
// A module with no go.sum yet is not an error: the copy starts empty and Go
// fills it, which is the same thing a first build in that module would do.
func IsolateModuleFiles(moduleRoot, scratch string) (Isolation, error) {
	if err := os.MkdirAll(scratch, 0o755); err != nil {
		return Isolation{}, err
	}
	modFile := filepath.Join(scratch, "parity.mod")
	sumFile := filepath.Join(scratch, "parity.sum")
	if err := copyFile(filepath.Join(moduleRoot, "go.mod"), modFile, 0o644); err != nil {
		return Isolation{}, fmt.Errorf("copy go.mod: %w", err)
	}
	if err := copyFile(filepath.Join(moduleRoot, "go.sum"), sumFile, 0o644); err != nil {
		if !os.IsNotExist(err) {
			return Isolation{}, fmt.Errorf("copy go.sum: %w", err)
		}
		if err := os.WriteFile(sumFile, nil, 0o644); err != nil {
			return Isolation{}, err
		}
	}
	return Isolation{Dir: scratch, ModFile: modFile, SumFile: sumFile, Flags: []string{"-modfile=" + modFile}}, nil
}

// ReplaceWith points the isolated module file at candidate.
func (i Isolation) ReplaceWith(candidate, goBinary string) error {
	if goBinary == "" {
		goBinary = "go"
	}
	cmd := exec.Command(goBinary, "mod", "edit", "-modfile="+i.ModFile,
		"-replace="+Module+"="+candidate)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("go mod edit -replace: %w: %s", err, strings.TrimSpace(stderr.String()))
	}
	return nil
}
