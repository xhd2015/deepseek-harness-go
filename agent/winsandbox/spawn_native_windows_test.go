//go:build windows

package winsandbox

// NATIVE tests. Unlike spawn_orchestration_windows_test.go, these run the real
// Win32 calls on a real Windows host: they create processes, assign jobs and kill
// trees. They are the only tests that may claim Win32 behavior, and they are
// skipped — not faked — when the host cannot confine.
//
// Nothing here edits the host's ACLs outside a temporary directory tree the test
// owns and removes.

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"golang.org/x/sys/windows"
)

// nativeReady reports whether this host can run a confined launch at all.
//
// A host where the ABI probe fails is skipped rather than failed: the failure is a
// property of the machine, and reporting it as a test failure would make the suite
// red on hosts that cannot possibly confine.
func nativeReady(t *testing.T) {
	t.Helper()
	probe := Probe()
	if !probe.OK() {
		t.Skipf("this host cannot confine: %v", probe.Failures)
	}
}

// nativeWorkspace creates a workspace and a disjoint private temp directory.
func nativeWorkspace(t *testing.T) (string, string) {
	t.Helper()
	base := t.TempDir()
	workspace := filepath.Join(base, "workspace")
	temp := filepath.Join(base, "temp")
	for _, dir := range []string{workspace, temp} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	return workspace, temp
}

// findPowerShell locates a PowerShell on this host, or skips.
func findPowerShell(t *testing.T) string {
	t.Helper()
	for _, candidate := range []string{"pwsh.exe", "powershell.exe"} {
		if path, err := exec.LookPath(candidate); err == nil {
			return path
		}
	}
	t.Skip("no PowerShell on this host")
	return ""
}

// TestNativeAbiProbeRuns is the ABI gate as a test: the probe must report every
// required call working on a host that intends to confine.
func TestNativeAbiProbeRuns(t *testing.T) {
	probe := Probe()
	if !probe.OK() {
		t.Fatalf("the Win32 surface this package needs is unavailable: %v", probe.Failures)
	}
}

// TestNativeSpawnRunsAndExits proves the whole launch works: a process is created
// suspended, owned by a job, resumed, observed to exit, and reaped.
func TestNativeSpawnRunsAndExits(t *testing.T) {
	nativeReady(t)
	workspace, temp := nativeWorkspace(t)
	pwsh := findPowerShell(t)

	out, err := os.CreateTemp(t.TempDir(), "stdout-*")
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()

	child, err := spawn(nativeSpawner(), SpawnOptions{
		Argv:          []string{pwsh, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", "Write-Output NATIVE-OK"},
		Dir:           workspace,
		Env:           os.Environ(),
		WorkspaceRoot: workspace,
		TempDir:       temp,
		Mode:          ModeWorkspaceWrite,
		Stdout:        out,
		Stderr:        out,
	})
	if err != nil {
		t.Fatalf("spawn: %v", err)
	}
	code, err := child.Wait()
	if err != nil {
		t.Fatalf("wait: %v", err)
	}
	if err := child.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	if code != 0 {
		t.Fatalf("exit code = %d, want 0", code)
	}
	written, err := os.ReadFile(out.Name())
	if err != nil {
		t.Fatal(err)
	}
	if len(written) == 0 {
		t.Fatalf("the child produced no output, so it may not have run")
	}
}

// TestNativeSpawnCreatesNoProcessWhenPreparationFails proves the fail-closed
// behavior with a real host: a private temp inside the workspace is refused BEFORE
// anything is created, so no residue exists afterwards.
func TestNativeSpawnCreatesNoProcessWhenPreparationFails(t *testing.T) {
	nativeReady(t)
	workspace := t.TempDir()
	// The temp root is deliberately inside the workspace.
	inside := filepath.Join(workspace, "tmp")
	if err := os.MkdirAll(inside, 0o755); err != nil {
		t.Fatal(err)
	}
	before := processCount(t)
	_, err := spawn(nativeSpawner(), SpawnOptions{
		Argv:          []string{"cmd.exe", "/c", "exit 0"},
		Dir:           workspace,
		Env:           os.Environ(),
		WorkspaceRoot: workspace,
		TempDir:       inside,
		Mode:          ModeWorkspaceWrite,
	})
	if err == nil {
		t.Fatalf("a temp directory inside the workspace was accepted")
	}
	if after := processCount(t); after > before+4 {
		// A tolerant bound: the probe itself may spawn nothing, but the host has
		// other processes. A launch would add at least one.
		t.Fatalf("process count grew from %d to %d after a refused launch", before, after)
	}
}

// TestNativeKillReapsTheTree proves job ownership: a child that starts a
// grandchild must not leave the grandchild alive after Kill.
func TestNativeKillReapsTheTree(t *testing.T) {
	nativeReady(t)
	workspace, temp := nativeWorkspace(t)
	pwsh := findPowerShell(t)
	marker := filepath.Join(t.TempDir(), "survivor.txt")

	// The grandchild writes a marker after a delay. If the tree is reaped, the
	// marker never appears.
	script := "Start-Process -FilePath '" + pwsh + "' -ArgumentList " +
		"'-NoLogo','-NoProfile','-Command','Start-Sleep -Seconds 3; Set-Content -Path " +
		quotePowerShell(marker) + " -Value survived' ; Start-Sleep -Seconds 30"
	child, err := spawn(nativeSpawner(), SpawnOptions{
		Argv:          []string{pwsh, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script},
		Dir:           workspace,
		Env:           os.Environ(),
		WorkspaceRoot: workspace,
		TempDir:       temp,
		Mode:          ModeWorkspaceWrite,
	})
	if err != nil {
		t.Fatalf("spawn: %v", err)
	}
	// Let the child start its grandchild, then kill the tree.
	time.Sleep(1500 * time.Millisecond)
	if err := child.Kill(); err != nil {
		t.Fatalf("kill: %v", err)
	}
	_, _ = child.Wait()
	if err := child.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	// Well past the grandchild's delay.
	time.Sleep(4 * time.Second)
	if _, err := os.Stat(marker); err == nil {
		t.Fatalf("the grandchild survived the job kill and wrote %s", marker)
	}
}

// TestNativeWorkspaceWriteIsConfined is the path matrix, run for real.
func TestNativeWorkspaceWriteIsConfined(t *testing.T) {
	nativeReady(t)
	workspace, temp := nativeWorkspace(t)
	pwsh := findPowerShell(t)
	// A file outside the workspace, which must stay untouched.
	outsideDir := t.TempDir()
	outside := filepath.Join(outsideDir, "outside.txt")
	if err := os.WriteFile(outside, []byte("original"), 0o644); err != nil {
		t.Fatal(err)
	}

	out, err := os.CreateTemp(t.TempDir(), "stdout-*")
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	inside := filepath.Join(workspace, "inside.txt")
	script := "" +
		"try { Set-Content -Path '" + inside + "' -Value ok -ErrorAction Stop; 'INSIDE-WRITE: OK' } catch { 'INSIDE-WRITE: DENIED' }; " +
		"try { Set-Content -Path '" + outside + "' -Value changed -ErrorAction Stop; 'OUTSIDE-WRITE: OK' } catch { 'OUTSIDE-WRITE: DENIED' }"
	child, err := spawn(nativeSpawner(), SpawnOptions{
		Argv:          []string{pwsh, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script},
		Dir:           workspace,
		Env:           os.Environ(),
		WorkspaceRoot: workspace,
		TempDir:       temp,
		Mode:          ModeWorkspaceWrite,
		Stdout:        out,
		Stderr:        out,
	})
	if err != nil {
		t.Fatalf("spawn: %v", err)
	}
	if _, err := child.Wait(); err != nil {
		t.Fatalf("wait: %v", err)
	}
	_ = child.Close()

	// The outside file's bytes must be unchanged, and no sibling may appear.
	after, err := os.ReadFile(outside)
	if err != nil {
		t.Fatal(err)
	}
	if string(after) != "original" {
		t.Fatalf("an outside file was modified: %q", after)
	}
	entries, err := os.ReadDir(outsideDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("a file appeared outside the workspace: %d entries", len(entries))
	}
}

// quotePowerShell wraps a path in single quotes for PowerShell.
func quotePowerShell(path string) string {
	return "'" + path + "'"
}

// processCount is a rough liveness signal, used only to detect a launch that was
// supposed to be refused.
func processCount(t *testing.T) int {
	t.Helper()
	out, err := exec.Command("cmd.exe", "/c", "tasklist /NH /FO CSV").Output()
	if err != nil {
		return 0
	}
	count := 0
	for _, line := range splitLines(string(out)) {
		if line != "" {
			count++
		}
	}
	return count
}

// splitLines splits on either newline style.
func splitLines(text string) []string {
	var lines []string
	current := ""
	for _, char := range text {
		if char == '\n' {
			lines = append(lines, current)
			current = ""
			continue
		}
		if char != '\r' {
			current += string(char)
		}
	}
	if current != "" {
		lines = append(lines, current)
	}
	return lines
}

// TestNativeGateRefusalLeavesNoRunningProcess is the NATIVE form of the leak.
//
// The plan test proves the cleanup INTENDS to terminate and wait; this proves the process is
// actually gone afterwards. The distinction matters because the leak was invisible: a suspended
// process never runs, so nothing observable failed while the process and its job handle stayed
// alive for the life of the harness.
func TestNativeGateRefusalLeavesNoRunningProcess(t *testing.T) {
	nativeReady(t)
	workspace, temp := nativeWorkspace(t)
	pwsh := findPowerShell(t)

	gateErr := errors.New("cancelled before resume")
	var pid int
	// The spawner records the pid it created, so the test can look for that exact process.
	step := nativeSpawner()
	recording := step
	recording.createProcess = func(options SpawnOptions, token windows.Token) (createdProcess, error) {
		created, err := step.createProcess(options, token)
		pid = created.pid
		return created, err
	}

	_, err := spawnWith(recording, SpawnOptions{
		Argv:          []string{pwsh, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", "Start-Sleep 30"},
		Dir:           workspace,
		Env:           os.Environ(),
		WorkspaceRoot: workspace,
		TempDir:       temp,
		Mode:          ModeWorkspaceWrite,
		BeforeResume:  func() error { return gateErr },
	})
	if err == nil {
		t.Fatalf("the gate refused but the launch succeeded")
	}
	// The gate's own error must survive the cleanup join: a caller distinguishes "cancelled" from
	// "cleanup also failed" by errors.Is, and losing the original would make the refusal
	// indistinguishable from a spawn failure.
	if !errors.Is(err, gateErr) {
		t.Fatalf("the returned error does not carry the gate's refusal: %v", err)
	}
	if pid == 0 {
		t.Fatalf("no process was created, so this test proves nothing")
	}
	// The process must be GONE, and that must be OBSERVED rather than inferred from an error.
	running, known := processStillRunning(t, pid)
	if !known {
		t.Fatalf("the test cannot tell whether process %d exited, so it cannot claim cleanup", pid)
	}
	if running {
		t.Fatalf("the gate refused but process %d is still running", pid)
	}
}

// spawnWith is spawn, exposed for a test that needs to inject one step.
func spawnWith(step spawner, options SpawnOptions) (*Child, error) {
	return spawn(step, options)
}

// processStillRunning reports whether a pid is alive, and whether the answer is KNOWABLE.
//
// A process handle opened for query is the honest test: the Windows scheduler reuses pids, so a
// name lookup alone can match a different process, while the handle to THIS process either
// signalled or did not.
//
// A failed query is reported as UNKNOWN, never as "gone". Treating an error as an exit is how a
// cleanup test passes while the process is still running: the query fails for reasons that have
// nothing to do with the process (a permissions change, a handle exhaustion), and the caller reads
// that as success.
func processStillRunning(t *testing.T, pid int) (running bool, known bool) {
	t.Helper()
	handle, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil {
		// A pid that cannot be opened MIGHT be gone, but that is not something this test is willing
		// to infer from an error code.
		t.Logf("OpenProcess(%d): %v — liveness unknown", pid, err)
		return false, false
	}
	defer windows.CloseHandle(handle)
	var code uint32
	if err := windows.GetExitCodeProcess(handle, &code); err != nil {
		t.Logf("GetExitCodeProcess(%d): %v — liveness unknown", pid, err)
		return false, false
	}
	// STILL_ACTIVE is the documented value for a running process.
	return code == 259, true
}
