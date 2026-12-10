package agent

// PowerShell executable resolution, mirroring dsh-pwsh-local's resolve.ts.
//
// The order is the contract, and it is deliberately not "look up pwsh on PATH":
//
//  1. an explicit pwshPath is trusted as-is, with no probe;
//  2. %ProgramFiles%\PowerShell\7\pwsh.exe;
//  3. each PATH entry plus \pwsh.exe (quotes stripped, empties skipped);
//  4. %SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe, the legacy
//     Windows PowerShell 5.1 last resort;
//  5. a bare "pwsh", left for the child's own PATH resolution.
//
// Existence is decided with lstat and accepts a regular file OR a symlink: a
// Microsoft Store install is an app execution alias, which Node reports as a
// symlink on current releases and as a plain file on older ones, and
// CreateProcess resolves either shape. A directory never matches.

import (
	"os"
	"path/filepath"
	"strings"
)

// pwshProgramName is the bare name both executors fall back to.
const pwshProgramName = "pwsh"

// pwshCandidatePaths returns the win32 candidates in resolution order. It is a
// pure function of its inputs so a test can pin the order on any host.
func pwshCandidatePaths(getenv func(string) string) []string {
	programFiles := strings.TrimSpace(getenv("ProgramFiles"))
	if programFiles == "" {
		programFiles = `C:\Program Files`
	}
	systemRoot := strings.TrimSpace(getenv("SystemRoot"))
	if systemRoot == "" {
		systemRoot = `C:\Windows`
	}
	candidates := []string{filepath.Join(programFiles, "PowerShell", "7", "pwsh.exe")}
	// Microsoft Store installs (and any user-added location) live on PATH;
	// entries may carry surrounding quotes from setx-style definitions.
	for _, entry := range strings.Split(getenv("PATH"), ";") {
		trimmed := strings.TrimSpace(strings.Trim(entry, `"`))
		if trimmed == "" {
			continue
		}
		candidates = append(candidates, filepath.Join(trimmed, "pwsh.exe"))
	}
	candidates = append(candidates, filepath.Join(systemRoot, "System32",
		"WindowsPowerShell", "v1.0", "powershell.exe"))
	return candidates
}

// pwshCandidateExists reports whether a candidate can be spawned. A stat error
// of any kind is a false answer: ENOENT means the candidate vanished between
// listing and probing, and every other error names an unspawnable path.
func pwshCandidateExists(candidate string) bool {
	info, err := os.Lstat(candidate)
	if err != nil {
		return false
	}
	return info.Mode().IsRegular() || info.Mode()&os.ModeSymlink != 0
}

// resolvePwshPath picks the executable the pwsh executor spawns.
//
// probe is injected so the resolution order can be tested without a Windows
// host; the real caller passes pwshCandidateExists.
func resolvePwshPath(configured string, getenv func(string) string, platform string, probe func(string) bool) string {
	if strings.TrimSpace(configured) != "" {
		return configured
	}
	if platform == "windows" {
		for _, candidate := range pwshCandidatePaths(getenv) {
			if probe(candidate) {
				return candidate
			}
		}
	}
	return pwshProgramName
}
