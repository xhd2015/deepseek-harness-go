package agent

import (
	"path/filepath"
	"testing"
)

// envFrom builds a getenv from a map, so a table case reads as the environment
// it names.
func envFrom(values map[string]string) func(string) string {
	return func(name string) string { return values[name] }
}

// TestPwshCandidateOrder pins the five-step order against resolve.ts. Getting
// this order wrong is observable: a machine with PowerShell 7 installed but not
// on PATH runs 5.1 instead, whose language mode and UTF-8 behaviour differ.
func TestPwshCandidateOrder(t *testing.T) {
	env := envFrom(map[string]string{
		"ProgramFiles": `C:\Program Files`,
		"SystemRoot":   `C:\Windows`,
		"PATH":         `C:\tools;"C:\Program Files\PowerShell\7";;C:\Windows\System32`,
	})
	got := pwshCandidatePaths(env)
	want := []string{
		filepath.Join(`C:\Program Files`, "PowerShell", "7", "pwsh.exe"),
		filepath.Join(`C:\tools`, "pwsh.exe"),
		// The quoted entry is unquoted, and it repeats the Program Files
		// location: the candidate list keeps the duplicate because resolution
		// stops at the first hit anyway.
		filepath.Join(`C:\Program Files\PowerShell\7`, "pwsh.exe"),
		// The empty entry from the doubled semicolon is skipped rather than
		// producing a bare "pwsh.exe" relative to the working directory.
		filepath.Join(`C:\Windows\System32`, "pwsh.exe"),
		filepath.Join(`C:\Windows`, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"),
	}
	if len(got) != len(want) {
		t.Fatalf("got %d candidates %v, want %d", len(got), got, len(want))
	}
	for index := range want {
		if got[index] != want[index] {
			t.Errorf("candidate %d = %q, want %q", index, got[index], want[index])
		}
	}
}

// TestPwshCandidateDefaults pins the fallback directories when the environment
// omits them, since a stripped environment is exactly what a service context
// looks like.
func TestPwshCandidateDefaults(t *testing.T) {
	got := pwshCandidatePaths(envFrom(map[string]string{}))
	if len(got) < 2 {
		t.Fatalf("got %d candidates, want at least the Program Files and 5.1 entries", len(got))
	}
	if got[0] != filepath.Join(`C:\Program Files`, "PowerShell", "7", "pwsh.exe") {
		t.Fatalf("first candidate = %q", got[0])
	}
	last := got[len(got)-1]
	if last != filepath.Join(`C:\Windows`, "System32", "WindowsPowerShell", "v1.0", "powershell.exe") {
		t.Fatalf("last candidate = %q, want the 5.1 fallback", last)
	}
}

// TestResolvePwshPathTable pins the resolution decisions themselves.
func TestResolvePwshPathTable(t *testing.T) {
	env := envFrom(map[string]string{
		"ProgramFiles": `C:\Program Files`,
		"SystemRoot":   `C:\Windows`,
		"PATH":         `C:\tools`,
	})
	programFiles := filepath.Join(`C:\Program Files`, "PowerShell", "7", "pwsh.exe")
	onPath := filepath.Join(`C:\tools`, "pwsh.exe")
	legacy := filepath.Join(`C:\Windows`, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")

	cases := []struct {
		name       string
		configured string
		platform   string
		exists     map[string]bool
		want       string
	}{
		{
			name:       "an explicit path is trusted with no probe",
			configured: `D:\custom\pwsh.exe`,
			platform:   "windows",
			exists:     map[string]bool{},
			want:       `D:\custom\pwsh.exe`,
		},
		{
			name:     "the PowerShell 7 install wins over PATH",
			platform: "windows",
			exists:   map[string]bool{programFiles: true, onPath: true},
			want:     programFiles,
		},
		{
			name:     "a PATH entry is used when PowerShell 7 is absent",
			platform: "windows",
			exists:   map[string]bool{onPath: true},
			want:     onPath,
		},
		{
			name:     "5.1 is the last resort",
			platform: "windows",
			exists:   map[string]bool{legacy: true},
			want:     legacy,
		},
		{
			// No candidate exists, so the bare name is returned and the child's
			// own PATH resolution gets the final word — the same answer
			// resolve.ts gives on a non-win32 platform.
			name:     "nothing probes true falls back to the bare name",
			platform: "windows",
			exists:   map[string]bool{},
			want:     "pwsh",
		},
		{
			name:     "a non-windows platform never probes win32 locations",
			platform: "linux",
			// Even with candidates marked present, the platform gate prevents
			// a win32 path from being spawned.
			exists: map[string]bool{programFiles: true, onPath: true, legacy: true},
			want:   "pwsh",
		},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			probe := func(candidate string) bool { return test.exists[candidate] }
			got := resolvePwshPath(test.configured, env, test.platform, probe)
			if got != test.want {
				t.Fatalf("resolvePwshPath = %q, want %q", got, test.want)
			}
		})
	}
}

// TestPwshCandidateExistsAcceptsSymlinkAndFile is the Store-alias case: the
// probe must accept a link, because that is how a Store install appears, and
// must reject a directory.
func TestPwshCandidateExistsAcceptsSymlinkAndFile(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "pwsh.exe")
	if err := writeExecutable(file); err != nil {
		t.Fatal(err)
	}
	if !pwshCandidateExists(file) {
		t.Fatalf("a regular file was rejected")
	}
	link := filepath.Join(dir, "alias.exe")
	if err := symlinkOrSkip(t, file, link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	if !pwshCandidateExists(link) {
		t.Fatalf("a symlink was rejected; a Store install would never resolve")
	}
	if pwshCandidateExists(filepath.Join(dir, "missing.exe")) {
		t.Fatalf("a missing path was accepted")
	}
	if pwshCandidateExists(dir) {
		t.Fatalf("a directory was accepted")
	}
}
