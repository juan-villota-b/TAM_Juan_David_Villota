// Command tam-labs serves the TAM model lab: two MNIST classifiers and a
// time-series window workbench, with no TensorFlow at runtime.
package main

import (
	"context"
	"embed"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"log"
	"math"
	"net/http"
	"os"
	"os/signal"
	"path"
	"runtime"
	"runtime/debug"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"tamlabs/internal/mnist"
	"tamlabs/internal/regression"
	"tamlabs/internal/series"
)

//go:embed assets/mnist assets/series assets/web
var embedded embed.FS

var version = "dev"

const (
	maxUploadBytes = 8 << 20
	maxPixels      = 16_000_000
)

type app struct {
	mnist       *mnist.Engine
	filters     []byte
	series      *series.Engine
	web         fs.FS
	static      fs.FS
	rag         http.Handler
	started     time.Time
	latency     map[string]float64
	seriesMS    map[string]float64
	latencyOnce sync.Once
	lastConv    atomic.Uint64
}

// ensureLatency measures the models on the first visit, when the board has
// finished booting. Measuring at startup gave inflated numbers on a busy boot.
func (a *app) ensureLatency() {
	a.latencyOnce.Do(func() {
		a.latency = measureLatency(a.mnist.Dense)
		a.seriesMS = measureSeries(a.series.Catalog)
	})
}

func main() {
	addr := flag.String("addr", "127.0.0.1:8003", "listen address")
	ragDefault := os.Getenv("RAG_BASE_URL")
	if ragDefault == "" {
		ragDefault = "http://127.0.0.1:8010"
	}
	ragURL := flag.String("rag", ragDefault, "base URL of the RAG service on the PC")
	health := flag.Bool("healthcheck", false, "probe /health and exit")
	probeAddr := flag.String("probe", "127.0.0.1:8003", "address probed by -healthcheck")
	flag.Parse()

	if *health {
		os.Exit(probe(*probeAddr))
	}

	a, err := build()
	if err != nil {
		log.Fatalf("startup: %v", err)
	}
	ragProxy, err := newRAGProxy(*ragURL)
	if err != nil {
		log.Fatalf("rag: %v", err)
	}
	a.rag = ragProxy
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", a.page("index.html"))
	mux.HandleFunc("GET /digitos", a.page("digitos.html"))
	mux.HandleFunc("GET /series", a.page("series.html"))
	mux.HandleFunc("GET /regresion", a.page("regresion.html"))
	mux.HandleFunc("GET /modelos", a.page("modelos.html"))
	mux.HandleFunc("GET /agente", a.page("agente.html"))
	mux.Handle("GET /static/", cacheStatic(http.StripPrefix("/static", http.FileServerFS(a.static))))
	mux.Handle("/api/agente/", http.StripPrefix("/api/agente", a.rag))
	mux.HandleFunc("POST /api/digitos", a.handleDigit)
	mux.HandleFunc("GET /api/series", a.handleSeriesList)
	mux.HandleFunc("GET /api/series/data", a.handleSeriesData)
	mux.HandleFunc("POST /api/series/forecast", a.handleForecast)
	mux.HandleFunc("GET /api/series/backtest", a.handleBacktest)
	mux.HandleFunc("POST /api/regresion/train", a.handleRegression)
	mux.HandleFunc("GET /api/modelos", a.handleModels)
	mux.HandleFunc("GET /health", a.handleHealth)
	mux.HandleFunc("GET /api/debug/mem", func(w http.ResponseWriter, _ *http.Request) {
		var m runtime.MemStats
		runtime.ReadMemStats(&m)
		writeJSON(w, http.StatusOK, map[string]any{
			"heap_alloc_mb": float64(m.HeapAlloc) / 1e6,
			"heap_inuse_mb": float64(m.HeapInuse) / 1e6,
			"heap_sys_mb":   float64(m.HeapSys) / 1e6,
			"heap_free_mb":  float64(m.HeapReleased) / 1e6,
			"sys_mb":        float64(m.Sys) / 1e6,
			"num_gc":        m.NumGC,
			"gomemlimit_mb": float64(debug.SetMemoryLimit(-1)) / 1e6,
		})
	})

	handler := gzipMiddleware(securityHeaders(mux))
	srv := &http.Server{
		Addr:              *addr,
		Handler:           handler,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       120 * time.Second,
		// The remote chat model can take minutes when it expands the query and
		// then writes the answer; a shorter write deadline truncates the stream.
		WriteTimeout: 300 * time.Second,
		IdleTimeout:  90 * time.Second,
		ErrorLog:     log.New(os.Stderr, "http: ", log.LstdFlags),
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		shutdown, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdown)
	}()

	log.Printf("tam-labs %s listening on http://%s (%s)", version, *addr, a.mnist.Describe())
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatalf("listen: %v", err)
	}
}

func build() (*app, error) {
	mnistFS, err := fs.Sub(embedded, "assets/mnist")
	if err != nil {
		return nil, err
	}
	seriesFS, err := fs.Sub(embedded, "assets/series")
	if err != nil {
		return nil, err
	}
	webFS, err := fs.Sub(embedded, "assets/web")
	if err != nil {
		return nil, err
	}
	staticFS, err := fs.Sub(embedded, "assets/web/static")
	if err != nil {
		return nil, err
	}

	denseBlob, err := fs.ReadFile(mnistFS, "dense.tamw")
	if err != nil {
		return nil, err
	}
	convBlob, err := fs.ReadFile(mnistFS, "conv.tamw")
	if err != nil {
		return nil, err
	}
	dense, err := mnist.LoadDense(denseBlob)
	if err != nil {
		return nil, err
	}
	conv, err := mnist.LoadConv(convBlob)
	if err != nil {
		return nil, err
	}
	filters, err := mnist.FiltersPNG(conv)
	if err != nil {
		return nil, err
	}
	cat, err := series.Load(seriesFS, ".")
	if err != nil {
		return nil, err
	}
	return &app{
		mnist:    &mnist.Engine{Dense: dense, Conv: conv},
		filters:  filters,
		series:   series.NewEngine(cat),
		web:      webFS,
		static:   staticFS,
		started:  time.Now(),
		latency:  map[string]float64{},
		seriesMS: map[string]float64{},
	}, nil
}

func measureSeries(cat *series.Catalog) map[string]float64 {
	out := map[string]float64{}
	for _, ds := range cat.Sets {
		model := ds.Neural["dnn"]
		if model == nil {
			continue
		}
		window := make([]float64, ds.Window)
		for i := range window {
			window[i] = math.Sin(float64(i) * 0.3)
		}
		samples := make([]float64, 0, 15)
		for i := 0; i < 15; i++ {
			t := time.Now()
			model.Forecast(window, ds.Horizon)
			samples = append(samples, float64(time.Since(t).Microseconds())/1000)
		}
		sort.Float64s(samples)
		out[ds.ID] = samples[len(samples)/2]
	}
	return out
}

// measureLatency benchmarks the dense model, which is cheap and stable. The
// convolution's real cost is recorded from each /api/digitos request instead:
// back-to-back benchmarks hit the container CPU quota and report inflated
// numbers.
func measureLatency(dense *mnist.Dense) map[string]float64 {
	sample := make([]float32, 784)
	for i := range sample {
		sample[i] = float32((i*37)%256) / 255
	}
	timings := make([]float64, 0, 7)
	for i := 0; i < 7; i++ {
		t := time.Now()
		dense.Forward(sample)
		timings = append(timings, float64(time.Since(t).Microseconds())/1000)
	}
	sort.Float64s(timings)
	return map[string]float64{"dense": timings[len(timings)/2]}
}

func (a *app) page(name string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		data, err := fs.ReadFile(a.web, name)
		if err != nil {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		_, _ = w.Write(data)
	}
}

// cacheStatic marks hashed/versioned assets as immutable. CSS and JS URLs carry
// a ?v= query; fonts and images are build artifacts that change with the binary.
func cacheStatic(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "public, max-age=31536000, immutable")
		next.ServeHTTP(w, r)
	})
}

func (a *app) handleHealth(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":  "ok",
		"version": version,
		"uptime":  int(time.Since(a.started).Seconds()),
	})
}

func (a *app) handleDigit(w http.ResponseWriter, r *http.Request) {
	started := time.Now()
	r.Body = http.MaxBytesReader(w, r.Body, maxUploadBytes)
	file, header, err := r.FormFile("image")
	if err != nil {
		writeError(w, http.StatusBadRequest, "No se recibió ninguna imagen en el campo 'image'.")
		return
	}
	defer file.Close()

	limited := io.LimitReader(file, maxUploadBytes+1)
	raw, err := io.ReadAll(limited)
	if err != nil {
		writeError(w, http.StatusBadRequest, "No se pudo leer el archivo.")
		return
	}
	if len(raw) > maxUploadBytes {
		writeError(w, http.StatusRequestEntityTooLarge, "La imagen supera los 8 MB.")
		return
	}
	if !supportedName(header.Filename) {
		writeError(w, http.StatusUnsupportedMediaType, "Formato no soportado. Usá PNG, JPG, WEBP, BMP o GIF.")
		return
	}

	cfg, _, err := imageConfig(raw)
	if err != nil {
		writeError(w, http.StatusBadRequest, "El archivo no es una imagen legible.")
		return
	}
	if cfg.Width*cfg.Height > maxPixels {
		writeError(w, http.StatusUnprocessableEntity, "La imagen supera los 16 megapíxeles.")
		return
	}

	img, err := mnist.Decode(raw)
	if err != nil {
		writeError(w, http.StatusBadRequest, "El archivo no es una imagen legible.")
		return
	}
	pre := time.Now()
	processed, err := mnist.Preprocess(img)
	if err != nil {
		writeError(w, http.StatusUnprocessableEntity, err.Error())
		return
	}
	preprocessMS := float64(time.Since(pre).Microseconds()) / 1000

	input := mnist.ToFloats(processed)

	t := time.Now()
	denseProbs := a.mnist.Dense.Forward(input)
	denseMS := float64(time.Since(t).Microseconds()) / 1000

	t = time.Now()
	convProbs, maps, maps2 := a.mnist.Conv.ForwardDetailed(input)
	convMS := float64(time.Since(t).Microseconds()) / 1000
	a.lastConv.Store(math.Float64bits(convMS))

	mapsPNG, err := mnist.MapsPNG(maps, 26, 32)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "No se pudo generar la visualización.")
		return
	}
	// The second convolution is stored plane-major; MapsPNG expects
	// channel-last pixels.
	const conv2Side, conv2Channels = 24, 64
	conv2Flat := make([]float32, conv2Side*conv2Side*conv2Channels)
	for co := 0; co < conv2Channels; co++ {
		for p := 0; p < conv2Side*conv2Side; p++ {
			conv2Flat[p*conv2Channels+co] = maps2[co*conv2Side*conv2Side+p]
		}
	}
	maps2PNG, err := mnist.MapsPNG(conv2Flat, conv2Side, conv2Channels)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "No se pudo generar la visualización.")
		return
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"processed_png":     dataURL(pngBytes(processed, 28)),
		"conv1_maps_png":    dataURL(mapsPNG),
		"conv1_filters_png": dataURL(a.filters),
		"conv2_maps_png":    dataURL(maps2PNG),
		"dense":             predictionPayload(denseProbs, denseMS),
		"conv":              predictionPayload(convProbs, convMS),
		"preprocess_ms":     preprocessMS,
		"total_ms":          float64(time.Since(started).Microseconds()) / 1000,
	})
}

func (a *app) handleSeriesList(w http.ResponseWriter, _ *http.Request) {
	out := make([]series.Summary, 0, len(a.series.Catalog.Sets))
	for _, ds := range a.series.Catalog.Sets {
		out = append(out, ds.Summary())
	}
	writeJSON(w, http.StatusOK, out)
}

func (a *app) handleSeriesData(w http.ResponseWriter, r *http.Request) {
	ds, ok := a.dataset(w, r)
	if !ok {
		return
	}
	ds = ds.WithWindow(intParam(r, "window", ds.Window), ds.Horizon)
	if ds.Synthetic {
		ds.Generate(parseParams(r, ds.Defaults))
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"meta":   ds.Summary(),
		"values": ds.Values,
		"clean":  ds.Clean,
		"labels": ds.Labels,
	})
}

type forecastRequest struct {
	Dataset string                  `json:"dataset"`
	Origin  int                     `json:"origin"`
	Window  int                     `json:"window"`
	Horizon int                     `json:"horizon"`
	Mode    string                  `json:"mode"`
	Params  *series.SyntheticParams `json:"params,omitempty"`
}

func (a *app) handleForecast(w http.ResponseWriter, r *http.Request) {
	var req forecastRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4096)).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "Cuerpo JSON inválido.")
		return
	}
	ds, ok := a.series.Catalog.Get(req.Dataset)
	if !ok {
		writeError(w, http.StatusNotFound, "Serie desconocida.")
		return
	}
	// Recursive mode only needs one step from the network at a time. Keep the
	// native horizon so the pretrained weights remain available for a long
	// rollout; the requested recursive horizon is applied by ForecastRecursive.
	windowHorizon := req.Horizon
	if req.Mode == "recursive" {
		windowHorizon = ds.Horizon
	}
	if ds.Synthetic {
		params := parseParams(r, ds.Defaults)
		if req.Params != nil {
			params = sanitize(*req.Params, ds.Defaults)
		}
		ds = ds.WithWindow(req.Window, windowHorizon)
		ds.Generate(params)
	} else {
		ds = ds.WithWindow(req.Window, windowHorizon)
	}
	var forecast *series.Forecast
	var err error
	if req.Mode == "recursive" {
		forecast, err = a.series.ForecastRecursive(ds, req.Origin, req.Horizon)
	} else {
		forecast, err = a.series.ForecastAt(ds, req.Origin, req.Horizon)
	}
	if err != nil {
		writeError(w, http.StatusUnprocessableEntity, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, forecast)
}

func (a *app) handleBacktest(w http.ResponseWriter, r *http.Request) {
	ds, ok := a.dataset(w, r)
	if !ok {
		return
	}
	h := intParam(r, "h", ds.Horizon)
	ds = ds.WithWindow(intParam(r, "window", ds.Window), h)
	if ds.Synthetic {
		ds.Generate(parseParams(r, ds.Defaults))
	}
	writeJSON(w, http.StatusOK, a.series.Backtest(ds, h))
}

func intParam(r *http.Request, key string, fallback int) int {
	raw := r.URL.Query().Get(key)
	if raw == "" {
		return fallback
	}
	value, err := strconv.Atoi(raw)
	if err != nil {
		return fallback
	}
	return value
}

func (a *app) handleRegression(w http.ResponseWriter, r *http.Request) {
	var req regression.Request
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4096)).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "Cuerpo JSON inválido.")
		return
	}
	writeJSON(w, http.StatusOK, regression.Train(req))
}

func (a *app) dataset(w http.ResponseWriter, r *http.Request) (*series.Dataset, bool) {
	id := r.URL.Query().Get("id")
	ds, ok := a.series.Catalog.Get(id)
	if !ok {
		writeError(w, http.StatusNotFound, "Serie desconocida.")
		return nil, false
	}
	return ds, true
}

func (a *app) handleModels(w http.ResponseWriter, _ *http.Request) {
	a.ensureLatency()
	type seriesCard struct {
		series.Summary
		LatencyMS float64 `json:"latency_ms"`
	}
	summaries := make([]seriesCard, 0, len(a.series.Catalog.Sets))
	for _, ds := range a.series.Catalog.Sets {
		summaries = append(summaries, seriesCard{Summary: ds.Summary(), LatencyMS: a.seriesMS[ds.ID]})
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"version": version,
		"uptime":  int(time.Since(a.started).Seconds()),
		"mnist": []map[string]any{
			{
				"id": "dense", "name": "Red densa", "architecture": "784 → 64 → 16 → 10",
				"params": a.mnist.Dense.Params(), "accuracy": 0.9713,
				"latency_ms": a.latency["dense"], "input": "28×28 en escala de grises",
			},
			{
				"id": "conv", "name": "Convolucional", "architecture": "Conv 32·3×3 → Conv 64·3×3 → Dense 10",
				"params": a.mnist.Conv.Params(), "accuracy": 0.9870,
				"latency_ms": math.Float64frombits(a.lastConv.Load()), "input": "28×28 en escala de grises",
			},
		},
		"series": summaries,
		"runtime": map[string]any{
			"go":           true,
			"weights":      "TAMW float32",
			"tensorflow":   false,
			"go_version":   runtime.Version(),
			"gomaxprocs":   runtime.GOMAXPROCS(0),
			"num_cpu":      runtime.NumCPU(),
			"rss_bytes":    rssBytes(),
			"binary_bytes": binaryBytes(),
			"uptime":       int(time.Since(a.started).Seconds()),
		},
	})
}

func supportedName(name string) bool {
	if name == "" {
		return true
	}
	if path.Ext(name) == "" {
		return true
	}
	lower := strings.ToLower(name)
	for _, ext := range []string{".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"} {
		if strings.HasSuffix(lower, ext) {
			return true
		}
	}
	return false
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(payload)
}

func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, map[string]string{"error": message})
}

func probe(addr string) int {
	client := http.Client{Timeout: 2 * time.Second}
	resp, err := client.Get("http://" + addr + "/health")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 1
	}
	return 0
}

func rssBytes() int64 {
	data, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0
	}
	fields := strings.Fields(string(data))
	if len(fields) < 2 {
		return 0
	}
	pages, err := strconv.ParseInt(fields[1], 10, 64)
	if err != nil {
		return 0
	}
	return pages * int64(os.Getpagesize())
}

func binaryBytes() int64 {
	exe, err := os.Executable()
	if err != nil {
		return 0
	}
	info, err := os.Stat(exe)
	if err != nil {
		return 0
	}
	return info.Size()
}

func parseParams(r *http.Request, defaults series.SyntheticParams) series.SyntheticParams {
	q := r.URL.Query()
	get := func(key string, fallback float64) float64 {
		raw := q.Get(key)
		if raw == "" {
			return fallback
		}
		v, err := strconv.ParseFloat(raw, 64)
		if err != nil {
			return fallback
		}
		return v
	}
	p := series.SyntheticParams{
		Amp:    get("amp", defaults.Amp),
		Period: get("period", defaults.Period),
		Phase:  get("phase", defaults.Phase),
		Noise:  get("noise", defaults.Noise),
		Offset: get("offset", defaults.Offset),
		Seed:   int64(get("seed", float64(defaults.Seed))),
	}
	return sanitize(p, defaults)
}

func sanitize(p, defaults series.SyntheticParams) series.SyntheticParams {
	if p.Period < 8 || p.Period > 1000 {
		p.Period = defaults.Period
	}
	if p.Amp < 0.05 || p.Amp > 20 {
		p.Amp = defaults.Amp
	}
	if p.Noise < 0 {
		p.Noise = 0
	}
	if p.Noise > 5 {
		p.Noise = 5
	}
	if p.Offset < -100 || p.Offset > 100 {
		p.Offset = defaults.Offset
	}
	return p
}
