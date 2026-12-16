package server

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/xhd2015/dot-pkgs/go-pkgs/server/pprof"
)

func TestPprofStandaloneAccess(t *testing.T) {
	s, err := New(Config{Service: testService(t), Token: "test-token", Pprof: pprof.NewMemorySwitch(false)})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		change func(*http.Request)
		want   int
	}{
		{"bearer", func(r *http.Request) {}, http.StatusOK},
		{"non-loopback peer", func(r *http.Request) { r.RemoteAddr = "192.0.2.1:1234" }, http.StatusForbidden},
		{"foreign host", func(r *http.Request) { r.Host = "other.example" }, http.StatusForbidden},
		{"foreign origin", func(r *http.Request) { r.Header.Set("Origin", "https://other.example") }, http.StatusForbidden},
		{"cross-site resource", func(r *http.Request) { r.Header.Set("Sec-Fetch-Site", "cross-site") }, http.StatusForbidden},
		{"query token", func(r *http.Request) {
			r.Header.Del("Authorization")
			r.URL.RawQuery = "token=test-token"
		}, http.StatusUnauthorized},
		{"cookie", func(r *http.Request) {
			r.Header.Del("Authorization")
			r.AddCookie(&http.Cookie{Name: CookieName, Value: cookieValue("test-token")})
		}, http.StatusUnauthorized},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, "http://127.0.0.1/api/pprof", nil)
			req.RemoteAddr = "127.0.0.1:1234"
			req.Header.Set("Authorization", "Bearer test-token")
			tc.change(req)
			rec := httptest.NewRecorder()
			s.Handler().ServeHTTP(rec, req)
			if rec.Code != tc.want || rec.Header().Get("Set-Cookie") != "" {
				t.Fatalf("pprof: HTTP %d %s", rec.Code, rec.Body.String())
			}
		})
	}

	req := httptest.NewRequest(http.MethodPut, "http://[::1]:8300/api/pprof", strings.NewReader(`{"enabled":true}`))
	req.RemoteAddr = "[::1]:1234"
	req.Header.Set("Authorization", "Bearer test-token")
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || rec.Body.String() != "{\"enabled\":true}\n" {
		t.Fatalf("enable: HTTP %d %s", rec.Code, rec.Body.String())
	}
}

func TestPprofEmbeddedDoesNotReachFrontend(t *testing.T) {
	frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer frontend.Close()
	s, err := New(Config{Service: testService(t), ProxyTo: frontend.URL})
	if err != nil {
		t.Fatal(err)
	}
	for _, target := range []string{"/api/pprof", "/debug/pprof/heap", "/debug//pprof/heap", "/debug/pprof/../ignored"} {
		req := httptest.NewRequest(http.MethodGet, target, nil)
		rec := httptest.NewRecorder()
		s.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("%s: HTTP %d %s", target, rec.Code, rec.Body.String())
		}
	}
}
