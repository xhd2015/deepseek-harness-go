package agent

import (
	"strings"
	"testing"
)

// TestShellDefinitionMatchesAvailability pins the one invariant the tool layer must
// never break: the tool that is offered, its dialect wording, and its escalation
// surface all follow the build's availability.
//
// On a POSIX host that is bash with escalation. On Windows the same code yields pwsh
// with escalation only when the sandbox probe passed, and no tool at all when it did
// not — so this test states both halves and picks the one this host is.
func TestShellDefinitionMatchesAvailability(t *testing.T) {
	executor, _ := newToolTestExecutor(t)
	definitions := executor.Definitions()
	availability := shellAvailabilityFor()

	byName := map[string]bool{}
	for _, definition := range definitions {
		byName[definition.Name] = true
	}
	switch availability.Kind {
	case shellKindBash:
		if !byName["bash"] {
			t.Fatalf("this build offers bash but Definitions has none")
		}
		if byName["pwsh"] {
			t.Fatalf("this build offers bash and still advertises pwsh")
		}
	case shellKindPwsh:
		if !byName["pwsh"] {
			t.Fatalf("this build offers pwsh but Definitions has none")
		}
		if byName["bash"] {
			t.Fatalf("this build offers pwsh and still advertises bash")
		}
	case shellKindNone:
		if byName["bash"] || byName["pwsh"] {
			t.Fatalf("this build offers no shell but advertises one: %v", byName)
		}
	default:
		t.Fatalf("unknown shell availability %q", availability.Kind)
	}
}

// TestShellDefinitionAdvertisesEscalationOnlyWhenItConfines is the enable gate: a
// tool whose build cannot enforce a mode must not offer to retry against one.
func TestShellDefinitionAdvertisesEscalationOnlyWhenItConfines(t *testing.T) {
	executor, _ := newToolTestExecutor(t)
	availability := shellAvailabilityFor()
	if availability.Kind == shellKindNone {
		t.Skip("this build offers no shell tool")
	}
	definition, ok := executor.shellToolDefinition()
	if !ok {
		t.Fatalf("the build reports %q but produced no definition", availability.Kind)
	}
	properties, _ := definition.Parameters["properties"].(map[string]any)
	_, hasEscalation := properties["sandbox_permissions"]
	_, hasJustification := properties["justification"]
	if availability.Confinement {
		if !hasEscalation || !hasJustification {
			t.Fatalf("a confining build does not advertise escalation: %v", keysOf(properties))
		}
		return
	}
	if hasEscalation || hasJustification {
		t.Fatalf("a build that cannot confine advertises escalation: %v", keysOf(properties))
	}
}

// TestShellDefinitionStatementConfinesWithitssurface keeps the description and the
// schema telling the same story, which is the mistake that makes a model retry a
// denial that will never be enforced.
func TestShellDefinitionDescriptionMatchesItsSurface(t *testing.T) {
	executor, _ := newToolTestExecutor(t)
	availability := shellAvailabilityFor()
	if availability.Kind == shellKindNone {
		t.Skip("this build offers no shell tool")
	}
	definition, _ := executor.shellToolDefinition()
	// The confinement contract belongs to the pwsh tool. The bash description keeps its
	// original wording, which is a separate, unapproved change.
	if availability.Kind != shellKindPwsh {
		if strings.Contains(definition.Description, "ConstrainedLanguage") ||
			strings.Contains(definition.Description, "named pipes") {
			t.Fatalf("the bash description gained pwsh-only contract text")
		}
		return
	}
	if availability.Confinement {
		for _, phrase := range []string{"file sandbox", "ConstrainedLanguage", "named pipes"} {
			if !strings.Contains(definition.Description, phrase) {
				t.Fatalf("a confining pwsh build does not state %q", phrase)
			}
		}
		return
	}
	for _, phrase := range []string{"file sandbox", "ConstrainedLanguage", "named pipes"} {
		if strings.Contains(definition.Description, phrase) {
			t.Fatalf("a pwsh build that cannot confine mentions %q", phrase)
		}
	}
}

// TestShellParametersAreSharedAcrossDialects pins that the two shells differ only in
// wording and the confinement clause, so a field cannot appear on one and not the
// other.
func TestShellParametersAreSharedAcrossDialects(t *testing.T) {
	bash := shellParameters(shellKindBash, true)
	pwsh := shellParameters(shellKindPwsh, true)
	bashProperties := bash["properties"].(map[string]any)
	pwshProperties := pwsh["properties"].(map[string]any)
	if len(bashProperties) != len(pwshProperties) {
		t.Fatalf("bash has %d properties and pwsh %d", len(bashProperties), len(pwshProperties))
	}
	for name := range bashProperties {
		if _, ok := pwshProperties[name]; !ok {
			t.Fatalf("pwsh is missing the %q parameter", name)
		}
	}
	// The required list is identical and in the same order.
	bashRequired := bash["required"].([]string)
	pwshRequired := pwsh["required"].([]string)
	if strings.Join(bashRequired, ",") != strings.Join(pwshRequired, ",") {
		t.Fatalf("required lists differ: %v vs %v", bashRequired, pwshRequired)
	}
	// The command description is dialect-specific.
	bashCommand := bashProperties["command"].(map[string]any)["description"].(string)
	pwshCommand := pwshProperties["command"].(map[string]any)["description"].(string)
	if bashCommand == pwshCommand {
		t.Fatalf("both dialects describe their command identically: %q", bashCommand)
	}
	if !strings.Contains(pwshCommand, "PowerShell") || !strings.Contains(bashCommand, "bash") {
		t.Fatalf("the command descriptions do not name their dialect: %q / %q", bashCommand, pwshCommand)
	}
}

// TestShellParametersDropEscalationWhenNotConfining pins the narrower surface.
func TestShellParametersDropEscalationWhenNotConfining(t *testing.T) {
	properties := shellParameters(shellKindPwsh, false)["properties"].(map[string]any)
	for _, name := range []string{"sandbox_permissions", "justification"} {
		if _, ok := properties[name]; ok {
			t.Fatalf("a non-confining surface still advertises %q", name)
		}
	}
	// The ordinary surface stays intact.
	for _, name := range []string{"description", "command", "timeoutMs", "workdir", "run_in_background"} {
		if _, ok := properties[name]; !ok {
			t.Fatalf("a non-confining surface dropped %q", name)
		}
	}
}

// keysOf lists a property map's names for a failure message.
func keysOf(properties map[string]any) []string {
	names := make([]string, 0, len(properties))
	for name := range properties {
		names = append(names, name)
	}
	return names
}
