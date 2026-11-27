package main

import (
	"bytes"
	"compress/gzip"
	"embed"
	"fmt"
	"io/fs"
	"log"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"
)

//go:embed static
var staticFiles embed.FS

// watchers counts connected browser tabs. Heavy collectors are skipped while
// nobody is watching, so an idle dashboard costs almost nothing.
var watchers atomic.Int32

var upgrader = websocket.Upgrader{
	ReadBufferSize:  1024,
	WriteBufferSize: 8192,
	CheckOrigin:     func(r *http.Request) bool { return true },
}

func wsHandler(c *Collector) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()

		if watchers.Add(1) == 1 {
			go c.CollectAllNow()
		}
		defer watchers.Add(-1)
		conn.SetReadLimit(512)
		_ = conn.SetReadDeadline(time.Now().Add(70 * time.Second))
		conn.SetPongHandler(func(string) error {
			return conn.SetReadDeadline(time.Now().Add(70 * time.Second))
		})

		go func() {
			for {
				if _, _, err := conn.NextReader(); err != nil {
					conn.Close()
					return
				}
			}
		}()

		ticker := time.NewTicker(time.Second)
		defer ticker.Stop()
		lastPing := time.Now()

		var buf bytes.Buffer
		for range ticker.C {
			if time.Since(lastPing) > 25*time.Second {
				if err := conn.WriteControl(websocket.PingMessage, nil, time.Now().Add(5*time.Second)); err != nil {
					return
				}
				lastPing = time.Now()
			}
			raw, err := c.Marshal()
			if err != nil {
				continue
			}
			buf.Reset()
			zw, _ := gzip.NewWriterLevel(&buf, gzip.BestSpeed)
			_, _ = zw.Write(raw)
			_ = zw.Close()

			_ = conn.SetWriteDeadline(time.Now().Add(5 * time.Second))
			if err := conn.WriteMessage(websocket.BinaryMessage, buf.Bytes()); err != nil {
				return
			}
		}
	}
}

func snapshotHandler(c *Collector) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		raw, err := c.Marshal()
		if err != nil {
			http.Error(w, "encode error", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("Content-Type", "application/json")
		if strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") {
			w.Header().Set("Content-Encoding", "gzip")
			zw := gzip.NewWriter(w)
			_, _ = zw.Write(raw)
			_ = zw.Close()
			return
		}
		_, _ = w.Write(raw)
	}
}

func main() {
	c := NewCollector()
	c.Start()

	sub, err := fs.Sub(staticFiles, "static")
	if err != nil {
		log.Fatal(err)
	}
	files := http.FileServer(http.FS(sub))
	index, _ := staticFiles.ReadFile("static/index.html")

	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(index)
	})
	mux.Handle("/static/", http.StripPrefix("/static/", cacheControl(files)))
	mux.HandleFunc("/ws", wsHandler(c))
	mux.HandleFunc("/api/snapshot", snapshotHandler(c))
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"status":"ok","watchers":%d}`, watchers.Load())
	})

	srv := &http.Server{
		Addr:              "127.0.0.1:8002",
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
	}
	log.Printf("orangepi-status listening on %s", srv.Addr)
	log.Fatal(srv.ListenAndServe())
}

func cacheControl(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "public, max-age=3600")
		h.ServeHTTP(w, r)
	})
}
