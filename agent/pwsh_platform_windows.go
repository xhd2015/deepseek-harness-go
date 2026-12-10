//go:build windows

package agent

// The Windows half of the controller: prepare and spawn, nothing about order.

import (
	"context"
	"fmt"
	"os"

	"golang.org/x/sys/windows"

	"github.com/xhd2015/deepseek-harness-go/agent/winsandbox"
)

// nativePwshPlatform is the real platform.
type nativePwshPlatform struct{}

// prepare resolves the spawn's argv, environment and roots.
//
// The private temp directory is created and validated ONLY for a confined mode: a
// danger-full-access run consults neither grant, so building and validating an ACL directory
// for it would do privileged work that is then discarded, and would make an unconfined mode
// fail on a sandbox it does not use.
func (nativePwshPlatform) prepare(ctx context.Context, p *pwshController, workdir string) (winsandbox.SpawnOptions, error) {
	program, err := p.executor.pwshProgram()
	if err != nil {
		return winsandbox.SpawnOptions{}, err
	}
	options := winsandbox.SpawnOptions{
		Argv: pwshArgv(program, p.command),
		Dir:  workdir,
		Env:  shellChildEnvironment(os.Environ(), p.executor.dshHome, p.inv.SessionID, pwshTerminalEnv),
		Mode: winsandbox.Mode(p.mode),
	}
	if p.mode != string(winsandbox.ModeDangerFull) {
		workspace, workspaceErr := p.executor.confinedWorkspace(p.inv)
		if workspaceErr != nil {
			return winsandbox.SpawnOptions{}, workspaceErr
		}
		privateTemp, tempErr := p.executor.privateTempDir(p.inv, workspace)
		if tempErr != nil {
			return winsandbox.SpawnOptions{}, tempErr
		}
		options.WorkspaceRoot = workspace
		options.TempDir = privateTemp
	}
	// The gate runs AFTER the ACL work, immediately before the spawn call, so a deadline that
	// expired during preparation is caught before any process exists.
	if err := ctx.Err(); err != nil {
		return winsandbox.SpawnOptions{}, fmt.Errorf("cancelled during preparation: %w", err)
	}
	return options, nil
}

// spawn starts the child through the injectable spawn function.
func (nativePwshPlatform) spawn(options winsandbox.SpawnOptions) (pwshChild, error) {
	child, err := pwshSpawn(options)
	if err != nil {
		return nil, err
	}
	return child, nil
}

// defaultPwshPlatform returns the Windows platform.
func defaultPwshPlatform() pwshPlatform { return nativePwshPlatform{} }

// revokeTempGrant removes the private temp directory's capability ACE.
func revokeTempGrant(dir string) error {
	sid, err := sidFromString(winsandbox.TempWriteSid(dir))
	if err != nil {
		return err
	}
	return winsandbox.RevokeWrite(dir, sid)
}

// sidFromString parses a capability SID.
func sidFromString(text string) (*windows.SID, error) {
	sid, err := windows.StringToSid(text)
	if err != nil {
		return nil, fmt.Errorf("parse SID %q: %w", text, err)
	}
	return sid, nil
}
