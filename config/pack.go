// Package config holds the build-time facts one dsh-go binary is compiled for.
//
// An ordinary dsh-go is built from a checkout with no deployment in mind: it
// serves whatever flags, environment and profile its operator points it at. A
// packed binary is the opposite — it is built for exactly one gateway and one
// kind of install — and the difference between the two is these two variables.
//
// They are variables rather than constants because the Go linker can only set
// string variables (-X), and that is the one injection mechanism that works
// whether this module is resolved from a checkout, a replace, or the module
// cache. An overlay cannot touch a file under GOMODCACHE, so a constant would
// be settable from some builds and not others.
package config

import "strings"

// IS_PACKED reports whether this binary was built for one packed deployment.
//
// Every ordinary build leaves it "false", and then nothing reads
// LLM_PROXY_CONFIG: the constant is documentation, not configuration. It is a
// string because -X cannot set a bool; read it through Packed.
var IS_PACKED = "false"

// LLM_PROXY_CONFIG is the packed llm-proxy document as compact JSON: the
// gateway address, the file this install keeps its credential in, how routes
// are listed, and optionally the default route.
//
// It never carries a token. The credential is per-install (install.sh writes it)
// while this document is per-build, so a build can be copied to another machine
// without carrying that machine's access with it.
var LLM_PROXY_CONFIG = ""

// Packed reports whether this build was packed.
func Packed() bool {
	return strings.EqualFold(strings.TrimSpace(IS_PACKED), "true")
}
