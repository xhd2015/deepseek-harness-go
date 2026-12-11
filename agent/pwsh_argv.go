package agent

// The pwsh invocation's argv and environment, mirroring dsh-pwsh-local.
//
// Two details are contracts rather than styling:
//
//   - The command rides as ONE argv element after -Command, so PowerShell parses
//     the text itself and no intermediate shell sits between the caller and it.
//     Native Win32 paths therefore pass through unchanged: there is no
//     shell-quoting layer to escape.
//   - The UTF-8 preamble rides on line 1 with "; " separators. The subprocess
//     collector decodes bytes as UTF-8, and Windows PowerShell 5.1 — the
//     last-resort fallback executable — writes the console/OEM code page by
//     default, which garbles non-ASCII output. Keeping the statements on line 1
//     is what keeps PowerShell error line numbers accurate.

import (
	"os"
	"strings"
)

// pwshEncodingPreamble pins output encoding to UTF-8 for every command.
const pwshEncodingPreamble = "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); " +
	"$OutputEncoding = [System.Text.UTF8Encoding]::new($false); "

// pwshTerminalEnv are the model-friendly overrides. TERM=dumb is deliberately
// absent: it is a POSIX concept, and pwsh honors NO_COLOR instead.
var pwshTerminalEnv = []string{"NO_COLOR=1", "PAGER=cat", "GIT_PAGER=cat"}

// pwshArgv builds the exact argv for one command.
func pwshArgv(program, command string) []string {
	return []string{
		program,
		"-NoLogo",
		"-NoProfile",
		"-NonInteractive",
		"-Command",
		pwshEncodingPreamble + command,
	}
}

// shellChildEnvironment is the ambient environment minus credential-shaped
// names and every DSH_* name, then the harness facts and the terminal
// overrides.
//
// The order matters: the scrub runs first, so an ambient DSH_HOME or a leaked
// token cannot survive by appearing after the managed values; then the managed
// facts are appended; then the terminal overrides, which a caller's own explicit
// env still wins over because the caller's entries are applied by the spawn, not
// here.
func shellChildEnvironment(parent []string, dshHome, sessionID string, terminal []string) []string {
	env := make([]string, 0, len(parent)+len(terminal)+3)
	for _, entry := range parent {
		key, _, ok := strings.Cut(entry, "=")
		if !ok || key == "" {
			continue
		}
		upper := strings.ToUpper(key)
		if strings.HasPrefix(upper, "DSH_") || sensitiveEnvName(upper) {
			continue
		}
		env = append(env, entry)
	}
	if dshHome != "" {
		env = append(env, "DSH_HOME="+dshHome)
	}
	env = append(env, "DSH_SHELL=1")
	if sessionID != "" {
		env = append(env, "DSH_SESSION_ID="+sessionID)
	}
	env = append(env, terminal...)
	return env
}

// osEnviron is the ambient environment, factored so a test can pin the same
// call the executor makes.
func osEnviron() []string { return os.Environ() }
