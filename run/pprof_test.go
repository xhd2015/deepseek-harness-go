package run

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

func TestServerPprofExplicitPortAndToken(t *testing.T) {
	t.Setenv(EnvToken, "test-token")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer test-token" || r.URL.Path != "/api/pprof" || r.Method != http.MethodGet {
			http.Error(w, "unexpected request", http.StatusBadRequest)
			return
		}
		fmt.Fprint(w, `{"enabled":true}`)
	}))
	defer server.Close()
	addr, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	var output strings.Builder
	if err := runServerCommand(t.Context(), []string{"pprof", "status", "--port", addr.Port()}, &output); err != nil {
		t.Fatal(err)
	}
	if output.String() != "pprof: enabled\n" {
		t.Fatalf("status = %q", output.String())
	}
}

func TestServerPprofCommandsAndHelp(t *testing.T) {
	_, command, tail := splitCommand([]string{"server", "pprof", "--help"})
	if command != "server" || strings.Join(tail, " ") != "pprof --help" {
		t.Fatalf("command = %q %v", command, tail)
	}
	for _, path := range [][]string{{"--help"}, {"pprof", "--help"}, {"pprof", "heap", "--help"}} {
		if err := runServerCommand(t.Context(), path, new(strings.Builder)); err != nil {
			t.Fatalf("%v: %v", path, err)
		}
	}
}

func TestServerPprofSkill(t *testing.T) {
	var output strings.Builder
	if err := runServerCommand(t.Context(), []string{"pprof", "--skill"}, &output); err != nil {
		t.Fatal(err)
	}
	if out := output.String(); !strings.HasPrefix(out, "---\nname: server-pprof\n") ||
		!strings.Contains(out, "dsh-go server pprof allocs --seconds 90") || strings.Contains(out, "__PPROF_CLI__") {
		t.Fatal("expected the offline skill with the standalone command prefix")
	}
	output.Reset()
	if err := runServerCommand(t.Context(), []string{"pprof", "--skill", "--help"}, &output); err != nil || !strings.Contains(output.String(), "--skill") {
		t.Fatalf("skill help = %q, error %v", output.String(), err)
	}
	output.Reset()
	if err := runServerCommand(t.Context(), []string{"pprof", "--skill", "--port", "1"}, &output); err == nil || output.Len() != 0 {
		t.Fatalf("skill with connection options = %q, error %v", output.String(), err)
	}
}
