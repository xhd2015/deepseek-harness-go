package server

import (
	"net"
	"net/http"
	"net/netip"
	"path"
	"strings"

	"github.com/xhd2015/dot-pkgs/go-pkgs/server/pprof"
)

func (s *Server) servePprof(w http.ResponseWriter, r *http.Request) {
	if s.profiler == nil {
		http.NotFound(w, r)
		return
	}
	// The peer must connect locally and address the server as loopback. An
	// unrelated hostname resolving to loopback must not gain access.
	peer, _, _ := net.SplitHostPort(r.RemoteAddr)
	if !isLoopbackIP(peer) || !isLoopbackHost(r.Host) {
		http.Error(w, "pprof requires a loopback connection and host", http.StatusForbidden)
		return
	}
	switch r.Header.Get("Sec-Fetch-Site") {
	case "same-site", "cross-site":
		http.Error(w, "cross-origin pprof request", http.StatusForbidden)
		return
	}
	if origin := r.Header.Get("Origin"); origin != "" {
		scheme := "http"
		if r.TLS != nil {
			scheme = "https"
		}
		if !strings.EqualFold(origin, scheme+"://"+r.Host) {
			http.Error(w, "cross-origin pprof request", http.StatusForbidden)
			return
		}
	}
	if s.cfg.Token != "" && !s.hasBearerToken(r) {
		w.Header().Set("WWW-Authenticate", "Bearer")
		http.Error(w, "pprof requires a bearer token", http.StatusUnauthorized)
		return
	}
	paths := pprof.Paths{}
	if !paths.Matches(r.URL.Path) || path.Clean(r.URL.Path) != strings.TrimSuffix(r.URL.Path, "/") {
		http.NotFound(w, r)
		return
	}
	s.profiler.ServeHTTP(w, r)
}

func isLoopbackIP(host string) bool {
	addr, err := netip.ParseAddr(host)
	return err == nil && addr.Unmap().IsLoopback()
}

func isLoopbackHost(host string) bool {
	if name, _, err := net.SplitHostPort(host); err == nil {
		host = name
	} else if strings.HasPrefix(host, "[") && strings.HasSuffix(host, "]") {
		host = host[1 : len(host)-1]
	}
	return strings.EqualFold(host, "localhost") || isLoopbackIP(host)
}
