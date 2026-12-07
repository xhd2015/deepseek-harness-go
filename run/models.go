package run

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/xhd2015/less-flags"

	"github.com/xhd2015/deepseek-harness-go/modelconfig"
)

const modelsHelp = `
Usage: dsh-go models sync [OPTIONS]

Regenerate the cordis patch that defines every model route, from the listing
llm-proxy serves at /v1/models.

Options:
      --url URL          proxy base url (default http://127.0.0.1:8890)
      --out FILE         patch to write (default <data-dir>/profiles/web/cordis.patch.yml)
      --overrides FILE   hand-written overrides (default cordis.overrides.yml beside --out)
      --shell NAME       route prefix for generated provider ids (default llm-proxy)
      --agent-runner NAME
                         narrow the listing to one client's variants, the query
                         the runtime probe sends (default dsh; "all" lists every
                         variant, which is what an unfiltered gateway serves)
      --check            exit 1 when the file on disk is out of date; write nothing
      --dry-run          print the patch; write nothing
  -h, --help             show help

The snapshot is not the runtime truth: the server also probes GET /v1/models at
startup and every 30 minutes, and applies cordis.overrides.yml on top of each
probe. This command writes the floor it serves before the first probe answers and
while the gateway is unreachable. --check therefore stays a CI gate on the
snapshot and the listing agreeing.

contextWindow is copied from the listing verbatim, the way DSH reads it. A route
that advertises nothing is sized by the route default and then by
modelconfig.DefaultLiveContextWindow (1000000). An override in --overrides may
contradict the listing; it is for a measurement.
`

// runModels handles `dsh-go models sync`.
func runModels(args []string, opts Options) {
	command := "sync"
	if len(args) > 0 {
		command = args[0]
		args = args[1:]
	}
	if command == "-h" || command == "--help" || command == "help" {
		fmt.Print(modelsHelp)
		return
	}
	switch command {
	case "sync":
		syncModels(args, opts)
	default:
		fmt.Fprintf(os.Stderr, "dsh-go: unknown models command %q\n\n%s", command, modelsHelp)
		os.Exit(2)
	}
}

func syncModels(args []string, opts Options) {
	var (
		sourceURL     string
		outPath       string
		overridesPath string
		shell         string
		agentRunner   string
		check         bool
		dryRun        bool
	)
	remain, err := lessflags.
		String("--url", &sourceURL).
		String("--out", &outPath).
		String("--overrides", &overridesPath).
		String("--shell", &shell).
		String("--agent-runner", &agentRunner).
		Bool("--check", &check).
		Bool("--dry-run", &dryRun).
		Help("-h,--help", modelsHelp).
		Parse(args)
	if err != nil {
		if err == lessflags.ErrHelp {
			return
		}
		fmt.Fprintf(os.Stderr, "dsh-go: %v\n\n%s", err, modelsHelp)
		os.Exit(2)
	}
	if len(remain) > 0 {
		fmt.Fprintf(os.Stderr, "dsh-go: models sync takes no arguments, got %q\n", remain)
		os.Exit(2)
	}
	if strings.TrimSpace(outPath) == "" {
		dir := opts.DataDir
		if strings.TrimSpace(dir) == "" {
			home, homeErr := os.UserHomeDir()
			if homeErr != nil {
				fmt.Fprintf(os.Stderr, "dsh-go: locate home: %v\n", homeErr)
				os.Exit(1)
			}
			dir = filepath.Join(home, ".dsh-go")
		}
		outPath = filepath.Join(dir, "profiles", "web", "cordis.patch.yml")
	}
	// The probe defaults to this client's variants, so the snapshot describes the
	// same route set the server will serve. "all" is the escape hatch for a
	// gateway whose variants are all reachable from this deployment.
	switch strings.ToLower(strings.TrimSpace(agentRunner)) {
	case "":
		agentRunner = modelconfig.DefaultLiveAgentRunner
	case "all", "*":
		agentRunner = ""
	}
	if strings.TrimSpace(overridesPath) == "" {
		overridesPath = filepath.Join(filepath.Dir(outPath), modelconfig.DefaultOverridesName)
	}

	result, err := modelconfig.Sync(context.Background(), modelconfig.SyncOptions{
		SourceURL:     sourceURL,
		OutPath:       outPath,
		OverridesPath: overridesPath,
		Shell:         shell,
		AgentRunner:   agentRunner,
		Check:         check,
		DryRun:        dryRun,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "dsh-go: models sync: %v\n", err)
		os.Exit(1)
	}
	if dryRun {
		fmt.Print(string(result.Bytes))
		return
	}
	if check {
		if result.Changed {
			fmt.Fprintf(os.Stderr, "dsh-go: %s is out of date (%d providers, %d models); run `dsh-go models sync`\n",
				outPath, result.Providers, result.Models)
			printFirstDifference(result.Existing, result.Bytes)
			os.Exit(1)
		}
		fmt.Printf("dsh-go: %s is up to date (%d providers, %d models)\n", outPath, result.Providers, result.Models)
		return
	}
	if !result.Changed {
		fmt.Printf("dsh-go: %s unchanged (%d providers, %d models)\n", outPath, result.Providers, result.Models)
		return
	}
	fmt.Printf("dsh-go: wrote %s (%d providers, %d models)\n", outPath, result.Providers, result.Models)
}

// printFirstDifference names the first line that differs, so a `--check`
// failure is actionable without opening the file.
func printFirstDifference(existing, generated []byte) {
	oldLines := strings.Split(string(existing), "\n")
	newLines := strings.Split(string(generated), "\n")
	for index := 0; index < len(oldLines) || index < len(newLines); index++ {
		var before, after string
		if index < len(oldLines) {
			before = oldLines[index]
		}
		if index < len(newLines) {
			after = newLines[index]
		}
		if before == after {
			continue
		}
		fmt.Fprintf(os.Stderr, "  line %d:\n    on disk: %s\n    would be: %s\n", index+1, before, after)
		return
	}
}
