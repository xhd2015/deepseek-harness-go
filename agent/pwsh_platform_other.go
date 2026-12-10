//go:build !windows

package agent

// The non-Windows answers for the controller's platform seam.
//
// The pwsh tool is not offered on these platforms, so there is no spawn to perform. The seam
// still needs a value, because the controller's state machine is COMPILED here — that is the
// point of keeping it portable: its rules are tested on this host, and only the process it
// starts is absent.

import (
	"context"
	"fmt"

	"github.com/xhd2015/deepseek-harness-go/agent/winsandbox"
)

// defaultPwshPlatform returns the platform this build runs on.
func defaultPwshPlatform() pwshPlatform { return unsupportedPwshPlatform{} }

// unsupportedPwshPlatform refuses to prepare anything.
type unsupportedPwshPlatform struct{}

// prepare refuses, because this build has no confined spawn.
func (unsupportedPwshPlatform) prepare(context.Context, *pwshController, string) (winsandbox.SpawnOptions, error) {
	return winsandbox.SpawnOptions{}, fmt.Errorf("the pwsh tool is not available on this platform")
}

// spawn refuses for the same reason.
func (unsupportedPwshPlatform) spawn(winsandbox.SpawnOptions) (pwshChild, error) {
	return nil, fmt.Errorf("the pwsh tool is not available on this platform")
}

// revokeTempGrant is a no-op where no grant was ever applied.
func revokeTempGrant(string) error { return nil }
