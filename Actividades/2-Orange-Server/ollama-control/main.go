// ollama-control starts and stops the PC's Ollama service on demand.
//
// It is intentionally tiny and root-owned: the RAG service on the Orange Pi
// calls it over Tailscale with a shared token. Ollama itself stays disabled at
// boot; this daemon only starts it while a session holds a lease.
package main

import (
	"crypto/subtle"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/exec"
	"strconv"
	"sync"
	"time"
)

type controller struct {
	mu      sync.Mutex
	token   string
	lease   time.Duration
	active  bool
	expires time.Time
}

func env(name, fallback string) string {
	if value := os.Getenv(name); value != "" {
		return value
	}
	return fallback
}

func leaseFromEnv() time.Duration {
	seconds, err := strconv.Atoi(env("OLLAMA_CONTROL_LEASE", "180"))
	if err != nil || seconds < 30 {
		seconds = 180
	}
	return time.Duration(seconds) * time.Second
}

func runSystemctl(action string) error {
	command := exec.Command("systemctl", action, "ollama")
	output, err := command.CombinedOutput()
	if err != nil {
		return fmt.Errorf("systemctl %s ollama: %w (%s)", action, err, string(output))
	}
	return nil
}

func ollamaActive() bool {
	return exec.Command("systemctl", "is-active", "--quiet", "ollama").Run() == nil
}

func (c *controller) statusLocked() map[string]any {
	remaining := 0
	if c.active {
		remaining = int(time.Until(c.expires).Seconds())
		if remaining < 0 {
			remaining = 0
		}
	}
	return map[string]any{
		"active":    c.active,
		"ollama":    ollamaActive(),
		"remaining": remaining,
		"lease":     int(c.lease.Seconds()),
	}
}

func (c *controller) writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func (c *controller) authorized(r *http.Request) bool {
	if c.token == "" {
		return false
	}
	provided := r.Header.Get("X-Control-Token")
	return subtle.ConstantTimeCompare([]byte(provided), []byte(c.token)) == 1
}

func (c *controller) auth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !c.authorized(r) {
			c.writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "token inválido"})
			return
		}
		next(w, r)
	}
}

func (c *controller) status(w http.ResponseWriter, _ *http.Request) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.writeJSON(w, http.StatusOK, c.statusLocked())
}

func (c *controller) start(w http.ResponseWriter, _ *http.Request) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.active || !ollamaActive() {
		if err := runSystemctl("start"); err != nil {
			log.Printf("start failed: %v", err)
			c.writeJSON(w, http.StatusBadGateway, map[string]string{"error": err.Error()})
			return
		}
	}
	c.active = true
	c.expires = time.Now().Add(c.lease)
	log.Printf("lease started until %s", c.expires.Format(time.RFC3339))
	c.writeJSON(w, http.StatusOK, c.statusLocked())
}

func (c *controller) heartbeat(w http.ResponseWriter, _ *http.Request) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.active {
		c.writeJSON(w, http.StatusConflict, map[string]string{"error": "no hay una sesión local activa"})
		return
	}
	c.expires = time.Now().Add(c.lease)
	c.writeJSON(w, http.StatusOK, c.statusLocked())
}

func (c *controller) stop(w http.ResponseWriter, _ *http.Request) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := runSystemctl("stop"); err != nil {
		log.Printf("stop failed: %v", err)
	}
	c.active = false
	c.expires = time.Time{}
	log.Printf("lease stopped")
	c.writeJSON(w, http.StatusOK, c.statusLocked())
}

func (c *controller) watchdog() {
	ticker := time.NewTicker(5 * time.Second)
	defer ticker.Stop()
	for range ticker.C {
		c.mu.Lock()
		if c.active && time.Now().After(c.expires) {
			log.Printf("lease expired; stopping Ollama")
			if err := runSystemctl("stop"); err != nil {
				log.Printf("stop failed: %v", err)
			}
			c.active = false
			c.expires = time.Time{}
		}
		c.mu.Unlock()
	}
}

func main() {
	token := os.Getenv("OLLAMA_CONTROL_TOKEN")
	if token == "" {
		log.Fatal("OLLAMA_CONTROL_TOKEN is required")
	}
	addr := env("OLLAMA_CONTROL_ADDR", "127.0.0.1:8011")
	controller := &controller{token: token, lease: leaseFromEnv()}
	log.Printf("ollama-control on %s (lease %s)", addr, controller.lease)
	go controller.watchdog()

	mux := http.NewServeMux()
	mux.HandleFunc("GET /status", controller.auth(controller.status))
	mux.HandleFunc("POST /start", controller.auth(controller.start))
	mux.HandleFunc("POST /heartbeat", controller.auth(controller.heartbeat))
	mux.HandleFunc("POST /stop", controller.auth(controller.stop))

	server := &http.Server{
		Addr:              addr,
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
	}
	if err := server.ListenAndServe(); err != nil {
		log.Fatal(err)
	}
}
