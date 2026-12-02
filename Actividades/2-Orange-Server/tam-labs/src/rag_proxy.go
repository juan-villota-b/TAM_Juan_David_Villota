package main

import (
	"fmt"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"time"
)

// newRAGProxy forwards /api/agente/* to the Python RAG service. The service
// runs on the laptop; the board only proxies, so the scratch container keeps
// its small footprint and no model runs on the Orange Pi.
func newRAGProxy(raw string) (http.Handler, error) {
	target, err := url.Parse(raw)
	if err != nil || target.Scheme == "" || target.Host == "" {
		return nil, fmt.Errorf("RAG_BASE_URL inválida: %q", raw)
	}
	proxy := httputil.NewSingleHostReverseProxy(target)
	proxy.FlushInterval = -1 // stream NDJSON chunks immediately
	proxy.Transport = &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           (&net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          16,
		MaxIdleConnsPerHost:   8,
		IdleConnTimeout:       90 * time.Second,
		ResponseHeaderTimeout: 300 * time.Second,
	}
	proxy.ErrorHandler = func(w http.ResponseWriter, _ *http.Request, err error) {
		log.Printf("rag proxy: %v", err)
		writeError(
			w,
			http.StatusBadGateway,
			"El agente RAG no está disponible. Verificá que tam-rag esté corriendo en el PC.",
		)
	}
	return proxy, nil
}
