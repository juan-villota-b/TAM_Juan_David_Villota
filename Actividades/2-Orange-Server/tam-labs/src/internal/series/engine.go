package series

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"sync"
	"time"
)

const (
	maxHistory         = 730
	ridgeLambda        = 1.0
	backtestCount      = 96
	maxRecursive       = 400
	recursiveCacheSize = 16
	z80                = 1.2815515655446004
)

var modelNames = map[string]string{
	"dnn":      "DNN (densa)",
	"rnn":      "RNN",
	"lstm":     "LSTM",
	"gru":      "GRU",
	"ridge":    "Lineal (ridge)",
	"harmonic": "Armónico (ω fija)",
	"seasonal": "Estacional ingenuo",
	"naive":    "Ingenuo",
}

// modelIDs is the stable order shown by the UI: trained architectures first,
// then the classical baselines.
func modelIDs(ds *Dataset) []string {
	ids := make([]string, 0, len(ds.Models)+4)
	for _, m := range ds.Models {
		ids = append(ids, m.ID)
	}
	ids = append(ids, "ridge")
	if ds.BasePeriod() > 0 {
		ids = append(ids, "harmonic")
	}
	if ds.Period > 0 {
		ids = append(ids, "seasonal")
	}
	ids = append(ids, "naive")
	return ids
}

// modelParams reports the number of fitted coefficients the UI shows next to
// each model, so the harmonic model's four can be compared with the networks.
func modelParams(ds *Dataset, id string) int {
	switch id {
	case "ridge":
		return ds.Window*ds.Horizon + ds.Window + ds.Horizon
	case "harmonic":
		return 4
	case "seasonal", "naive":
		return 0
	default:
		if model, ok := ds.Neural[id]; ok {
			return model.Params()
		}
		return 0
	}
}

// modelGroup separates the three information regimes shown in the comparison:
// networks trained once, models refit at every origin, and models that receive
// the true period.
func modelGroup(id string) string {
	switch id {
	case "dnn", "rnn", "lstm", "gru":
		return "preentrenado"
	case "ridge":
		return "reajustado"
	case "harmonic", "seasonal":
		return "oráculo"
	default:
		return "baseline"
	}
}

func usesPeriod(id string) bool {
	return id == "harmonic" || id == "seasonal"
}

func isNeural(id string) bool {
	switch id {
	case "dnn", "rnn", "lstm", "gru":
		return true
	}
	return false
}

func (d *Dataset) nativeWindow() int {
	if d.NativeWindow > 0 {
		return d.NativeWindow
	}
	return d.Window
}

func (d *Dataset) nativeHorizon() int {
	if d.NativeHorizon > 0 {
		return d.NativeHorizon
	}
	return d.Horizon
}

// cleanValues is the target the lab wants to recover. Real series have no known
// clean signal, so they fall back to the observed values.
func (d *Dataset) cleanValues() []float64 {
	if len(d.Clean) == len(d.Values) && len(d.Clean) > 0 {
		return d.Clean
	}
	return d.Values
}

func (d *Dataset) observedValues() []float64 {
	if len(d.Values) == 0 {
		return d.cleanValues()
	}
	return d.Values
}

// neuralAvailable reports whether the pretrained weights can run at the
// selected window and horizon. The adaptive models are always available.
func (d *Dataset) neuralAvailable(id string, h int) bool {
	if !isNeural(id) {
		return true
	}
	model, ok := d.Neural[id]
	if !ok || model == nil {
		return false
	}
	return d.Window == d.nativeWindow() && h <= d.nativeHorizon()
}

func (d *Dataset) epochsFor(id string) int {
	for _, model := range d.Models {
		if model.ID == id {
			return model.Epochs
		}
	}
	return 0
}

// ModelForecast is one model's prediction for a single origin.
type ModelForecast struct {
	ID          string    `json:"id"`
	Name        string    `json:"name"`
	Group       string    `json:"group"`
	UsesPeriod  bool      `json:"uses_period,omitempty"`
	Params      int       `json:"params,omitempty"`
	Pred        []float64 `json:"pred"`
	MAE         *float64  `json:"mae,omitempty"`
	RMSE        *float64  `json:"rmse,omitempty"`
	ObservedMAE *float64  `json:"observed_mae,omitempty"`
	LatencyMS   float64   `json:"latency_ms"`
}

// Forecast is the response of /api/series/forecast.
type Forecast struct {
	Dataset     string          `json:"dataset"`
	Origin      int             `json:"origin"`
	Window      int             `json:"window"`
	WindowStart int             `json:"window_start"`
	WindowEnd   int             `json:"window_end"`
	Horizon     int             `json:"horizon"`
	Mode        string          `json:"mode"`
	Target      string          `json:"target"`
	NoiseSigma  float64         `json:"noise_sigma,omitempty"`
	Unit        string          `json:"unit"`
	Models      []ModelForecast `json:"models"`
	Actual      []float64       `json:"actual"`
	Observed    []float64       `json:"observed,omitempty"`
	ActualStart int             `json:"actual_start"`
	Interval    *Interval       `json:"interval,omitempty"`
	LatencyMS   float64         `json:"latency_ms"`
}

// Interval is an 80% prediction band around the ridge forecast.
type Interval struct {
	Low  []float64 `json:"low"`
	High []float64 `json:"high"`
}

// ModelScore aggregates a model's backtest error.
type ModelScore struct {
	ID           string    `json:"id"`
	Name         string    `json:"name"`
	Group        string    `json:"group"`
	UsesPeriod   bool      `json:"uses_period,omitempty"`
	Params       int       `json:"params,omitempty"`
	Epochs       int       `json:"epochs,omitempty"`
	MAE          float64   `json:"mae"`
	RMSE         float64   `json:"rmse"`
	MASE         float64   `json:"mase"`
	Skill        float64   `json:"skill"`
	ObservedMAE  float64   `json:"observed_mae"`
	ObservedRMSE float64   `json:"observed_rmse"`
	NoiseRatio   float64   `json:"noise_ratio,omitempty"`
	ByHorizon    []float64 `json:"by_horizon"`
}

// Backtest is the rolling-origin evaluation of every model.
type Backtest struct {
	Dataset    string       `json:"dataset"`
	Window     int          `json:"window"`
	Horizon    int          `json:"horizon"`
	Target     string       `json:"target"`
	NoiseSigma float64      `json:"noise_sigma,omitempty"`
	Origins    int          `json:"origins"`
	From       int          `json:"from"`
	To         int          `json:"to"`
	Models     []ModelScore `json:"models"`
	ResidStd   []float64    `json:"resid_std"`
	Millis     float64      `json:"millis"`
}

// Engine owns the catalog and the backtest cache.
type Engine struct {
	Catalog *Catalog

	mu        sync.Mutex
	backtests map[string]*Backtest
	recursive map[string]*Forecast
}

// NewEngine builds an engine over a catalog.
func NewEngine(cat *Catalog) *Engine {
	return &Engine{
		Catalog:   cat,
		backtests: make(map[string]*Backtest),
		recursive: make(map[string]*Forecast),
	}
}

func backtestKey(ds *Dataset, h int) string {
	return ds.ID + ":" + ds.Variant + ":" + strconv.Itoa(ds.Window) + ":" + strconv.Itoa(h)
}

// ForecastAt predicts h steps from the window ending at origin.
func (e *Engine) ForecastAt(ds *Dataset, origin, h int) (*Forecast, error) {
	if origin < ds.Window-1 || origin >= len(ds.Values) {
		return nil, fmt.Errorf("origen fuera de rango")
	}
	if h < 1 || h > ds.Horizon {
		return nil, fmt.Errorf("horizonte fuera de rango (1..%d)", ds.Horizon)
	}
	started := time.Now()

	observedValues := ds.observedValues()
	cleanValues := ds.cleanValues()
	window := append([]float64(nil), observedValues[origin-ds.Window+1:origin+1]...)
	ids := modelIDs(ds)
	models := make([]ModelForecast, 0, len(ids))
	ridgePred := make([]float64, h)
	ridgeOK := false

	for _, id := range ids {
		if !ds.neuralAvailable(id, h) {
			continue
		}
		t0 := time.Now()
		pred, ok := e.predictAt(ds, id, window, origin, h)
		if !ok {
			continue
		}
		latency := float64(time.Since(t0).Microseconds()) / 1000
		if id == "ridge" {
			copy(ridgePred, pred)
			ridgeOK = true
		}
		models = append(models, ModelForecast{
			ID: id, Name: modelNames[id], Group: modelGroup(id), UsesPeriod: usesPeriod(id),
			Params: modelParams(ds, id), Pred: pred, LatencyMS: latency,
		})
	}

	var actual, observedFuture []float64
	actualStart := origin + 1
	if actualStart < len(cleanValues) {
		end := min(actualStart+h, len(cleanValues))
		actual = append([]float64(nil), cleanValues[actualStart:end]...)
		observedFuture = append([]float64(nil), observedValues[actualStart:min(actualStart+h, len(observedValues))]...)
	}
	if len(actual) > 0 {
		for i := range models {
			mae, rmse := errors(models[i].Pred, actual)
			models[i].MAE = &mae
			models[i].RMSE = &rmse
			if len(observedFuture) > 0 {
				omae, _ := errors(models[i].Pred, observedFuture)
				models[i].ObservedMAE = &omae
			}
		}
	}

	target := ds.Target
	if target == "" {
		if len(ds.Clean) == len(ds.Values) && len(ds.Clean) > 0 {
			target = "clean"
		} else {
			target = "observed"
		}
	}

	resp := &Forecast{
		Dataset: ds.ID, Origin: origin, Window: ds.Window,
		WindowStart: origin - ds.Window + 1, WindowEnd: origin,
		Horizon: h, Mode: "direct", Target: target, NoiseSigma: ds.NoiseSigma,
		Unit: ds.Unit, Models: models,
		Actual: actual, Observed: observedFuture, ActualStart: actualStart,
		LatencyMS: float64(time.Since(started).Microseconds()) / 1000,
	}
	if bt := e.cachedBacktest(ds, ds.Horizon); ridgeOK && bt != nil && len(bt.ResidStd) >= h {
		low := make([]float64, h)
		high := make([]float64, h)
		for t := 0; t < h; t++ {
			low[t] = ridgePred[t] - z80*bt.ResidStd[t]
			high[t] = ridgePred[t] + z80*bt.ResidStd[t]
		}
		resp.Interval = &Interval{Low: low, High: high}
	}
	return resp, nil
}

func (e *Engine) predictAt(ds *Dataset, id string, window []float64, origin, h int) ([]float64, bool) {
	if !ds.neuralAvailable(id, h) {
		return nil, false
	}
	switch id {
	case "ridge":
		ridge, ok := FitRidge(ds.Values, origin, ds.Window, ds.Horizon, maxHistory, ridgeLambda)
		if !ok {
			return nil, false
		}
		return ridge.Predict(window)[:h], true
	case "harmonic":
		model, ok := FitHarmonic(ds.Values, origin, ds.BasePeriod(), maxHistory)
		if !ok {
			return nil, false
		}
		return model.Forecast(origin, h), true
	case "seasonal":
		if ds.Period <= 0 {
			return nil, false
		}
		out := make([]float64, h)
		for t := 0; t < h; t++ {
			idx := origin + 1 + t - ds.Period
			if idx < 0 || idx >= len(ds.Values) {
				return nil, false
			}
			out[t] = ds.Values[idx]
		}
		return out, true
	case "naive":
		out := make([]float64, h)
		last := ds.Values[origin]
		for t := range out {
			out[t] = last
		}
		return out, true
	default:
		model, ok := ds.Neural[id]
		if !ok {
			return nil, false
		}
		return model.Forecast(window, h), true
	}
}

// RecursiveLimit is the longest rollout available from an origin.
func RecursiveLimit(ds *Dataset, origin int) int {
	if origin < 0 || origin >= len(ds.Values)-1 {
		return 0
	}
	limit := len(ds.Values) - 1 - origin
	if limit > maxRecursive {
		limit = maxRecursive
	}
	return limit
}

func recursiveKey(ds *Dataset, origin, h int) string {
	return ds.ID + ":" + ds.Variant + ":" + strconv.Itoa(ds.Window) + ":" +
		strconv.Itoa(origin) + ":" + strconv.Itoa(h)
}

func (e *Engine) cachedRecursive(ds *Dataset, origin, h int) *Forecast {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.recursive[recursiveKey(ds, origin, h)]
}

// ForecastRecursive rolls each model forward on its own predictions. Unlike
// ForecastAt (direct multi-step), the input window stops being observed after
// the origin, so the error measures how each model survives when it feeds on
// itself: the notebook's recursive-prediction experiment.
func (e *Engine) ForecastRecursive(ds *Dataset, origin, h int) (*Forecast, error) {
	if origin < ds.Window-1 || origin >= len(ds.Values) {
		return nil, fmt.Errorf("origen fuera de rango")
	}
	limit := RecursiveLimit(ds, origin)
	if limit < 1 {
		return nil, fmt.Errorf("no quedan pasos futuros desde este origen")
	}
	if h < 1 || h > limit {
		return nil, fmt.Errorf("horizonte fuera de rango (1..%d)", limit)
	}
	if cached := e.cachedRecursive(ds, origin, h); cached != nil {
		return cached, nil
	}
	started := time.Now()

	cleanValues := ds.cleanValues()
	observedValues := ds.observedValues()
	ids := modelIDs(ds)
	models := make([]ModelForecast, 0, len(ids))
	for _, id := range ids {
		if !ds.neuralAvailable(id, 1) {
			continue
		}
		t0 := time.Now()
		pred := e.recursivePath(ds, id, origin, h)
		if pred == nil {
			continue
		}
		models = append(models, ModelForecast{
			ID: id, Name: modelNames[id], Group: modelGroup(id), UsesPeriod: usesPeriod(id),
			Params: modelParams(ds, id), Pred: pred,
			LatencyMS: float64(time.Since(t0).Microseconds()) / 1000,
		})
	}

	actual := append([]float64(nil), cleanValues[origin+1:origin+1+h]...)
	observedFuture := append([]float64(nil), observedValues[origin+1:origin+1+h]...)
	for i := range models {
		mae, rmse := errors(models[i].Pred, actual)
		models[i].MAE = &mae
		models[i].RMSE = &rmse
		omae, _ := errors(models[i].Pred, observedFuture)
		models[i].ObservedMAE = &omae
	}

	target := ds.Target
	if target == "" {
		if len(ds.Clean) == len(ds.Values) && len(ds.Clean) > 0 {
			target = "clean"
		} else {
			target = "observed"
		}
	}

	resp := &Forecast{
		Dataset: ds.ID, Origin: origin, Window: ds.Window,
		WindowStart: origin - ds.Window + 1, WindowEnd: origin,
		Horizon: h, Mode: "recursive", Target: target, NoiseSigma: ds.NoiseSigma,
		Unit: ds.Unit, Models: models,
		Actual: actual, Observed: observedFuture, ActualStart: origin + 1,
		LatencyMS: float64(time.Since(started).Microseconds()) / 1000,
	}
	e.mu.Lock()
	if len(e.recursive) >= recursiveCacheSize {
		e.recursive = make(map[string]*Forecast)
	}
	e.recursive[recursiveKey(ds, origin, h)] = resp
	e.mu.Unlock()
	return resp, nil
}

// recursivePath produces one model's free-running path. It returns nil when
// the model cannot run from this origin. The window is shifted in place so a
// long rollout does not allocate per step.
func (e *Engine) recursivePath(ds *Dataset, id string, origin, h int) []float64 {
	if !ds.neuralAvailable(id, 1) {
		return nil
	}
	switch id {
	case "naive":
		out := make([]float64, h)
		last := ds.Values[origin]
		for i := range out {
			out[i] = last
		}
		return out
	case "seasonal":
		if ds.Period <= 0 {
			return nil
		}
		out := make([]float64, h)
		for d := 0; d < h; d++ {
			idx := origin + 1 + d - ds.Period
			if idx <= origin {
				if idx < 0 {
					return nil
				}
				out[d] = ds.Values[idx]
				continue
			}
			prev := d - ds.Period
			if prev < 0 {
				return nil
			}
			out[d] = out[prev]
		}
		return out
	case "ridge":
		ridge, ok := FitRidge(ds.Values, origin, ds.Window, ds.Horizon, maxHistory, ridgeLambda)
		if !ok {
			return nil
		}
		window := make([]float64, ds.Window)
		copy(window, ds.Values[origin-ds.Window+1:origin+1])
		out := make([]float64, h)
		for d := 0; d < h; d++ {
			out[d] = ridge.Predict(window)[0]
			copy(window, window[1:])
			window[ds.Window-1] = out[d]
		}
		return out
	case "harmonic":
		model, ok := FitHarmonic(ds.Values, origin, ds.BasePeriod(), maxHistory)
		if !ok {
			return nil
		}
		return model.Forecast(origin, h)
	default:
		model, ok := ds.Neural[id]
		if !ok {
			return nil
		}
		window := make([]float64, ds.Window)
		copy(window, ds.Values[origin-ds.Window+1:origin+1])
		out := make([]float64, h)
		for d := 0; d < h; d++ {
			out[d] = model.Forecast(window, 1)[0]
			copy(window, window[1:])
			window[ds.Window-1] = out[d]
		}
		return out
	}
}

func (e *Engine) cachedBacktest(ds *Dataset, h int) *Backtest {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.backtests[backtestKey(ds, h)]
}

// Backtest evaluates every model at rolling origins in the held-out region.
func (e *Engine) Backtest(ds *Dataset, h int) *Backtest {
	if h < 1 || h > ds.Horizon {
		h = ds.Horizon
	}
	key := backtestKey(ds, h)
	e.mu.Lock()
	if bt, ok := e.backtests[key]; ok {
		e.mu.Unlock()
		return bt
	}
	e.mu.Unlock()

	started := time.Now()
	cleanValues := ds.cleanValues()
	observedValues := ds.observedValues()
	last := len(ds.Values) - 1 - h
	first := ds.Split
	if first < ds.Window {
		first = ds.Window
	}
	if last < first {
		last = first
	}
	stride := 1
	if span := last - first; span > backtestCount {
		stride = span / backtestCount
	}

	type acc struct {
		abs, sq, obsAbs, obsSq []float64
		n                      int
	}
	ids := modelIDs(ds)
	stats := make(map[string]*acc, len(ids))
	ridgeSq := make([]float64, h)
	ridgeN := 0
	origins := 0

	for origin := first; origin <= last; origin += stride {
		window := observedValues[origin-ds.Window+1 : origin+1]
		actual := cleanValues[origin+1 : origin+1+h]
		observedFuture := observedValues[origin+1 : origin+1+h]
		origins++

		for _, id := range ids {
			if !ds.neuralAvailable(id, h) {
				continue
			}
			pred, ok := e.predictAt(ds, id, window, origin, h)
			if !ok {
				continue
			}
			a, ok := stats[id]
			if !ok {
				a = &acc{
					abs: make([]float64, h), sq: make([]float64, h),
					obsAbs: make([]float64, h), obsSq: make([]float64, h),
				}
				stats[id] = a
			}
			a.n++
			for t := 0; t < h; t++ {
				diff := actual[t] - pred[t]
				a.abs[t] += math.Abs(diff)
				a.sq[t] += diff * diff
				obsDiff := observedFuture[t] - pred[t]
				a.obsAbs[t] += math.Abs(obsDiff)
				a.obsSq[t] += obsDiff * obsDiff
				if id == "ridge" {
					ridgeSq[t] += diff * diff
				}
			}
			if id == "ridge" {
				ridgeN++
			}
		}
	}

	scores := make([]ModelScore, 0, len(ids))
	var baseMAE float64
	for _, id := range ids {
		a, ok := stats[id]
		if !ok || a.n == 0 {
			continue
		}
		var mae, rmse, obsMAE, obsRMSE float64
		byH := make([]float64, h)
		for t := 0; t < h; t++ {
			byH[t] = a.abs[t] / float64(a.n)
			mae += a.abs[t]
			rmse += a.sq[t]
			obsMAE += a.obsAbs[t]
			obsRMSE += a.obsSq[t]
		}
		mae /= float64(a.n * h)
		rmse = math.Sqrt(rmse / float64(a.n*h))
		obsMAE /= float64(a.n * h)
		obsRMSE = math.Sqrt(obsRMSE / float64(a.n*h))
		if id == "naive" {
			baseMAE = mae
		}
		scores = append(scores, ModelScore{
			ID: id, Name: modelNames[id], Group: modelGroup(id), UsesPeriod: usesPeriod(id),
			Params: modelParams(ds, id), Epochs: ds.epochsFor(id),
			MAE: mae, RMSE: rmse, ObservedMAE: obsMAE, ObservedRMSE: obsRMSE,
			ByHorizon: byH,
		})
	}
	for i := range scores {
		if baseMAE > 0 {
			scores[i].MASE = scores[i].MAE / baseMAE
			scores[i].Skill = 1 - scores[i].MASE
		}
		if ds.NoiseSigma > 0 {
			scores[i].NoiseRatio = scores[i].MAE / ds.NoiseSigma
		}
	}
	sort.SliceStable(scores, func(i, j int) bool { return scores[i].MAE < scores[j].MAE })

	resid := make([]float64, h)
	if ridgeN > 0 {
		for t := 0; t < h; t++ {
			resid[t] = math.Sqrt(ridgeSq[t] / float64(ridgeN))
		}
	}

	target := ds.Target
	if target == "" {
		if len(ds.Clean) == len(ds.Values) && len(ds.Clean) > 0 {
			target = "clean"
		} else {
			target = "observed"
		}
	}

	bt := &Backtest{
		Dataset: ds.ID, Window: ds.Window, Horizon: h, Target: target, NoiseSigma: ds.NoiseSigma,
		Origins: origins, From: first, To: last,
		Models: scores, ResidStd: resid,
		Millis: float64(time.Since(started).Microseconds()) / 1000,
	}
	e.mu.Lock()
	e.backtests[key] = bt
	e.mu.Unlock()
	return bt
}

func errors(pred, actual []float64) (mae, rmse float64) {
	n := min(len(pred), len(actual))
	if n == 0 {
		return 0, 0
	}
	for i := 0; i < n; i++ {
		d := actual[i] - pred[i]
		mae += math.Abs(d)
		rmse += d * d
	}
	return mae / float64(n), math.Sqrt(rmse / float64(n))
}
