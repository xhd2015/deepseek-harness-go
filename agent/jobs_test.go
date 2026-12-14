package agent

import (
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

// previewOutput keeps a failure readable: the fixtures print hundreds of KiB.
func previewOutput(text string) string {
	if len(text) <= 300 {
		return text
	}
	return text[:150] + "…[" + strconv.Itoa(len(text)) + " bytes]…" + text[len(text)-150:]
}

// startBackgroundJob starts one bash job and returns its id.
func startBackgroundJob(t *testing.T, executor *ToolExecutor, inv ToolInvocation, command string) string {
	t.Helper()
	out, isError := callTool(t, executor, inv, "bash", map[string]any{
		"description": "spill fixture", "command": command, "run_in_background": true,
	})
	if isError || !strings.HasPrefix(out, "started background job ") {
		t.Fatalf("background bash = %q, %v", out, isError)
	}
	return strings.TrimPrefix(out, "started background job ")
}

// awaitJobStatus polls job_list until the job reports the status, without reading
// its output: reading is what clears the dropped-output record.
func awaitJobStatus(t *testing.T, executor *ToolExecutor, inv ToolInvocation, jobID, status string) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		list, isError := callTool(t, executor, inv, "job_list", map[string]any{})
		if isError {
			t.Fatalf("job_list: %s", list)
		}
		if strings.Contains(list, jobID+" [bash] "+status) {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("job %s never reached %s", jobID, status)
}

// TestJobOutputSpillNamesTheFullStream is DSH's spill contract: a reader that fell
// behind is told where the whole stream went, instead of being told it is gone.
func TestJobOutputSpillNamesTheFullStream(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	executor.dshHome = t.TempDir()
	inv := ToolInvocation{SessionID: "spill", SessionDir: root, Cwd: root}

	// ~400 KiB of stdout: the ring keeps 256 KiB, so a reader that waits for
	// completion has necessarily lost the head.
	jobID := startBackgroundJob(t, executor, inv, "yes x | head -c 400000")
	awaitJobStatus(t, executor, inv, jobID, "completed")

	output, isError := callTool(t, executor, inv, "job_output", map[string]any{"job_id": jobID})
	if isError {
		t.Fatalf("job_output: %s", output)
	}
	if !strings.Contains(output, "[some output was dropped from memory; full output: ") {
		t.Fatalf("no lossy notice: %s", previewOutput(output))
	}
	if strings.Contains(output, "(unavailable)") {
		t.Fatalf("the notice still says the full output is unavailable: %s", previewOutput(output))
	}
	spillPath := filepath.Join(root, "spill", "job-"+jobID+"-stdout.log")
	if !strings.Contains(output, spillPath) {
		t.Fatalf("the notice does not name %s: %s", spillPath, previewOutput(output))
	}
	info, err := os.Stat(spillPath)
	if err != nil {
		t.Fatalf("spill file: %v", err)
	}
	if info.Size() != 400000 {
		t.Fatalf("spill file is %d bytes, want the whole 400000", info.Size())
	}
}

// TestJobOutputSpillTruncatesAtItsLimit keeps a runaway loop from filling the disk
// and still says so, rather than silently promising a complete file.
func TestJobOutputSpillTruncatesAtItsLimit(t *testing.T) {
	previous := jobSpillLimit
	jobSpillLimit = 1024
	t.Cleanup(func() { jobSpillLimit = previous })

	executor, root := newToolTestExecutor(t)
	executor.dshHome = t.TempDir()
	inv := ToolInvocation{SessionID: "spill-cap", SessionDir: root, Cwd: root}
	jobID := startBackgroundJob(t, executor, inv, "yes x | head -c 400000")
	awaitJobStatus(t, executor, inv, jobID, "completed")

	output, isError := callTool(t, executor, inv, "job_output", map[string]any{"job_id": jobID})
	if isError {
		t.Fatalf("job_output: %s", output)
	}
	if !strings.Contains(output, "(truncated at 1 KiB)") {
		t.Fatalf("the cap is not announced: %s", previewOutput(output))
	}
	info, err := os.Stat(filepath.Join(root, "spill", "job-"+jobID+"-stdout.log"))
	if err != nil {
		t.Fatalf("spill file: %v", err)
	}
	if info.Size() != 1024 {
		t.Fatalf("spill file is %d bytes, want the 1024-byte cap", info.Size())
	}
}

// TestJobSpillWithoutASessionDir keeps the honest fallback: a job that has nowhere
// to spill says so instead of naming a path that does not exist.
func TestJobSpillWithoutASessionDir(t *testing.T) {
	executor, _ := newToolTestExecutor(t)
	executor.dshHome = t.TempDir()
	inv := ToolInvocation{SessionID: "spill-none", Cwd: t.TempDir()}
	jobID := startBackgroundJob(t, executor, inv, "yes x | head -c 400000")
	awaitJobStatus(t, executor, inv, jobID, "completed")

	output, isError := callTool(t, executor, inv, "job_output", map[string]any{"job_id": jobID})
	if isError {
		t.Fatalf("job_output: %s", output)
	}
	if !strings.Contains(output, "full output: (unavailable)") {
		t.Fatalf("the fallback is not honest: %s", previewOutput(output))
	}
}

// TestJobSpillLeavesAWellBehavedReaderAlone: a reader that keeps up gets no
// notice, so the spill costs nothing when it is not needed.
func TestJobSpillLeavesAWellBehavedReaderAlone(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	executor.dshHome = t.TempDir()
	inv := ToolInvocation{SessionID: "spill-reader", SessionDir: root, Cwd: root}
	out, isError := callTool(t, executor, inv, "bash", map[string]any{
		"description": "small output", "command": "printf 'hello'", "run_in_background": true,
	})
	if isError {
		t.Fatalf("background bash = %q, %v", out, isError)
	}
	jobID := strings.TrimPrefix(out, "started background job ")
	deadline := time.Now().Add(5 * time.Second)
	for {
		output, _ := callTool(t, executor, inv, "job_output", map[string]any{"job_id": jobID, "wait": true, "timeout_ms": 5000})
		if strings.Contains(output, "[status: completed") {
			if strings.Contains(output, "dropped from memory") {
				t.Fatalf("a complete read reported a loss: %s", previewOutput(output))
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("job did not complete: %q", output)
		}
	}
}

// TestJobSpillNoticeSurvivesTheResultLimit is the path the model actually reads:
// job_output fills the 256 KiB result limit, and the harness truncation that
// follows keeps the head. The notice, the spill path and the status sit at the
// tail, so the tool has to keep its own result from there -- otherwise the model
// receives 256 KiB of the stream and is told nothing about what it lost.
func TestJobSpillNoticeSurvivesTheResultLimit(t *testing.T) {
	executor, root := newToolTestExecutor(t)
	executor.dshHome = t.TempDir()
	inv := ToolInvocation{SessionID: "spill-limit", SessionDir: root, Cwd: root}
	jobID := startBackgroundJob(t, executor, inv, "yes x | head -c 500000")
	awaitJobStatus(t, executor, inv, jobID, "completed")

	outcome := executor.ExecuteOutcome(context.Background(), ToolInvocation{
		SessionID: "spill-limit", SessionDir: root, Cwd: root, Name: "job_output",
		Arguments: `{"job_id":"` + jobID + `"}`,
	})
	if outcome.IsError {
		t.Fatalf("job_output: %s", outcome.Text)
	}
	// What the model sees is the content blocks after the durable truncation.
	visible := ""
	for _, raw := range toolResultContent(outcome, "call-1") {
		block, ok := raw.(map[string]any)
		if !ok || block["type"] != "text" {
			continue
		}
		visible += block["text"].(string)
	}
	if len(visible) > toolOutputLimit {
		t.Fatalf("the visible result is %d bytes, over the %d limit", len(visible), toolOutputLimit)
	}
	spillPath := filepath.Join(root, "spill", "job-"+jobID+"-stdout.log")
	for _, want := range []string{
		"full output: " + spillPath,
		"[status: completed",
		"[output truncated: the earlier ",
	} {
		if !strings.Contains(visible, want) {
			t.Fatalf("the visible result lost %q:\nhead: %q\ntail: %q", want, visible[:120], visible[len(visible)-200:])
		}
	}
}
