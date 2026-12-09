// Command pack builds dsh-go for one packed deployment.
//
//	go run ./script/pack \
//	  --version 0.1.87 \
//	  --llm-proxy-addr https://llm-proxy-packed.xhd2015.xyz
//
// The deployment is compiled in as two link-time strings (config.IS_PACKED and
// config.LLM_PROXY_CONFIG), which is the difference between this command and
// script/build: build produces a binary that serves whatever its operator points
// it at, pack produces one that already knows its gateway. Nothing is written
// into the checkout, and no overlay is used — the module may come from the
// module cache, where the Go tool refuses overlays.
//
// The credential is NOT part of the build: the document names the install file
// the token is read from, so one artifact serves every machine.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/xhd2015/deepseek-harness-go/config"
	"github.com/xhd2015/deepseek-harness-go/version"

	lessflags "github.com/xhd2015/less-flags"
)

const help = `Usage: go run ./script/pack --llm-proxy-addr URL [options]

Build dsh-go for one packed deployment: the gateway address, the credential file
and the listing mode are compiled in.

Options:
  --llm-proxy-addr URL   the gateway this build talks to (required)
  --auth-file PATH       JSON file holding the install credential
                         (default ~/.eluc-packed/auth.json)
  --auth-field NAME      field inside that file (default token)
  --listing MODE         dynamic (list from the gateway) or static (default dynamic)
  --models LIST          for --listing static: id[:name] separated by commas
  --default-model ROUTE  provider/model sessions start on
  --version VERSION      version stamped into the binary (default: git describe)
  --platforms LIST       comma-separated <os>-<arch> (default: all four)
  --out-dir DIR          where to write artifacts (default dist)
  -h, --help             show this help

Examples:
  go run ./script/pack --llm-proxy-addr https://llm-proxy-packed.xhd2015.xyz
  go run ./script/pack --llm-proxy-addr https://proxy.example.com --platforms linux-amd64
`

// platforms is the build matrix. It matches the one eluc-packed publishes, so a
// machine can be given either artifact for the same target.
var platforms = []string{"darwin-arm64", "darwin-amd64", "linux-amd64", "linux-arm64"}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) > 0 {
		switch args[0] {
		case "-h", "--help", "help":
			fmt.Print(help)
			return nil
		}
	}
	var addr, authFile, authField, listing, models, defaultModel, ver, list, outDir string
	remain, err := lessflags.
		String("--llm-proxy-addr", &addr).
		String("--auth-file", &authFile).
		String("--auth-field", &authField).
		String("--listing", &listing).
		String("--models", &models).
		String("--default-model", &defaultModel).
		String("--version", &ver).
		String("--platforms", &list).
		String("--out-dir", &outDir).
		Parse(args)
	if err != nil {
		return err
	}
	if len(remain) > 0 {
		return fmt.Errorf("unrecognized arguments: %s", strings.Join(remain, " "))
	}
	if strings.TrimSpace(addr) == "" {
		return fmt.Errorf("--llm-proxy-addr is required: a packed binary has no other way to reach models")
	}
	if strings.TrimSpace(authFile) == "" {
		authFile = "~/.eluc-packed/auth.json"
	}
	if strings.TrimSpace(ver) == "" {
		ver = version.Version
		if strings.TrimSpace(ver) == "" || strings.HasSuffix(ver, "-dev") {
			if described, err := gitDescribe(); err == nil {
				ver = described
			}
		}
	}
	targets, err := resolvePlatforms(list)
	if err != nil {
		return err
	}

	doc := config.LLMProxyConfig{Addr: strings.TrimSpace(addr), DefaultModel: defaultModel}
	doc.Auth.File = authFile
	doc.Auth.Field = authField
	doc.Listing.Mode = listing
	if mode := strings.ToLower(strings.TrimSpace(listing)); mode == "" {
		doc.Listing.Mode = config.ListingDynamic
	}
	if doc.Listing.Mode == config.ListingStatic {
		parsed, err := parseModels(models)
		if err != nil {
			return err
		}
		doc.Listing.Models = parsed
	} else if strings.TrimSpace(models) != "" {
		return fmt.Errorf("--models needs --listing static")
	}
	// Validate what this command writes by the same parser the binary runs at
	// startup: a document that cannot be applied must not reach a release.
	raw, err := json.Marshal(doc)
	if err != nil {
		return err
	}
	if strings.ContainsAny(string(raw), " \n\t") {
		return fmt.Errorf("packed JSON must be compact: ldflags splits on spaces, got %s", raw)
	}
	if _, err := config.ParseLLMProxyConfig(string(raw)); err != nil {
		return err
	}

	if strings.TrimSpace(outDir) == "" {
		outDir = "dist"
	}
	for _, platform := range targets {
		goos, goarch, _ := strings.Cut(platform, "-")
		targetDir := filepath.Join(outDir, platform)
		if err := os.MkdirAll(targetDir, 0o755); err != nil {
			return err
		}
		binary := filepath.Join(targetDir, "dsh-go")
		fmt.Printf("==> %-13s %s\n", platform, ver)
		if err := build(binary, goos, goarch, ldflagsFor(ver, raw)); err != nil {
			return err
		}
	}
	fmt.Printf("gateway: %s\nauth:    %s\n", doc.Addr, doc.Auth.File)
	return nil
}

const (
	configPkg  = "github.com/xhd2015/deepseek-harness-go/config"
	versionPkg = "github.com/xhd2015/deepseek-harness-go/version"
)

// ldflagsFor is the whole injection: the version, the packed switch, and the
// document. One string because the linker sees one -ldflags value, and the
// document must therefore stay free of spaces.
func ldflagsFor(ver string, raw []byte) string {
	return "-s -w" +
		" -X " + versionPkg + ".Version=" + ver +
		" -X " + configPkg + ".IS_PACKED=true" +
		" -X " + configPkg + ".LLM_PROXY_CONFIG=" + string(raw)
}

func build(binary, goos, goarch, ldflags string) error {
	cmd := exec.Command("go", "build", "-trimpath", "-ldflags="+ldflags, "-o", binary, "./cmd/dsh-go")
	cmd.Env = append(os.Environ(), "GOOS="+goos, "GOARCH="+goarch, "CGO_ENABLED=0")
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func resolvePlatforms(raw string) ([]string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return platforms, nil
	}
	var out []string
	for _, part := range strings.Split(raw, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		known := false
		for _, platform := range platforms {
			if platform == part {
				known = true
				break
			}
		}
		if !known {
			return nil, fmt.Errorf("platform %q is not built; supported: %s", part, strings.Join(platforms, ", "))
		}
		out = append(out, part)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("--platforms named nothing")
	}
	return out, nil
}

// parseModels reads the id[:name] list for a static catalog.
func parseModels(raw string) ([]config.LLMModel, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, fmt.Errorf("--listing static needs --models id[:name]")
	}
	var out []config.LLMModel
	for _, part := range strings.Split(raw, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		id, name, _ := strings.Cut(part, ":")
		id = strings.TrimSpace(id)
		if id == "" {
			return nil, fmt.Errorf("--models has an entry with no id: %q", part)
		}
		out = append(out, config.LLMModel{ID: id, Name: strings.TrimSpace(name)})
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("--models named nothing")
	}
	return out, nil
}

func gitDescribe() (string, error) {
	out, err := exec.Command("git", "describe", "--tags", "--always", "--dirty").Output()
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}
