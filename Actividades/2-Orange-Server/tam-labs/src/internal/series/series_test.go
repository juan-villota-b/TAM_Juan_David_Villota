package series

import (
	"math"
	"sync"
	"testing"
)

func cosineSeries(n int, period, amp, offset, phase float64) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = offset + amp*math.Cos(2*math.Pi*float64(i)/period+phase)
	}
	return out
}

func testDataset(n, split, window, horizon int, period float64) *Dataset {
	return &Dataset{
		ID: "test", Name: "test", Window: window, Horizon: horizon,
		Split: split, Points: n, Neural: map[string]Neural{},
		activePeriod: period,
		Values:       cosineSeries(n, period, 2, 2.5, 0.3),
	}
}

func findForecast(t *testing.T, models []ModelForecast, id string) ModelForecast {
	t.Helper()
	for _, m := range models {
		if m.ID == id {
			return m
		}
	}
	t.Fatalf("model %q not found in %v", id, models)
	return ModelForecast{}
}

func findScore(t *testing.T, models []ModelScore, id string) ModelScore {
	t.Helper()
	for _, m := range models {
		if m.ID == id {
			return m
		}
	}
	t.Fatalf("model %q not found in %v", id, models)
	return ModelScore{}
}

func TestFitHarmonicRecoversCosine(t *testing.T) {
	values := cosineSeries(720, 48, 2, 2.5, 0.4)
	model, ok := FitHarmonic(values, 400, 48, maxHistory)
	if !ok {
		t.Fatal("fit failed")
	}
	got := model.Forecast(400, 100)
	for i, v := range got {
		want := values[401+i]
		if math.Abs(v-want) > 1e-6 {
			t.Fatalf("step %d: got %.9f want %.9f", i+1, v, want)
		}
	}
}

func TestFitHarmonicWithTrend(t *testing.T) {
	values := make([]float64, 500)
	for i := range values {
		values[i] = 1 + 0.05*float64(i) + 2*math.Cos(2*math.Pi*float64(i)/40+0.7)
	}
	model, ok := FitHarmonic(values, 300, 40, maxHistory)
	if !ok {
		t.Fatal("fit failed")
	}
	for i, v := range model.Forecast(300, 40) {
		want := values[301+i]
		if math.Abs(v-want) > 1e-6 {
			t.Fatalf("step %d: got %.9f want %.9f", i+1, v, want)
		}
	}
}

func TestFitHarmonicWrongPeriod(t *testing.T) {
	values := cosineSeries(720, 48, 2, 2.5, 0)
	model, ok := FitHarmonic(values, 400, 50, maxHistory)
	if !ok {
		t.Fatal("fit failed")
	}
	mae, _ := errors(model.Forecast(400, 50), values[401:451])
	if mae < 0.5 {
		t.Fatalf("a 4%% period error should hurt: MAE %.4f", mae)
	}
}

func TestFitHarmonicNeedsHistory(t *testing.T) {
	if _, ok := FitHarmonic([]float64{1, 2, 3}, 2, 10, maxHistory); ok {
		t.Fatal("fit should fail with fewer than 8 observations")
	}
	if _, ok := FitHarmonic(cosineSeries(100, 10, 1, 0, 0), 10, 0, maxHistory); ok {
		t.Fatal("fit should fail without a period")
	}
}

type fakeNeural struct{}

func (fakeNeural) ID() string  { return "dnn" }
func (fakeNeural) Params() int { return 1 }
func (fakeNeural) Forecast(window []float64, h int) []float64 {
	out := make([]float64, h)
	for i := range out {
		out[i] = window[len(window)-1]
	}
	return out
}

func TestGenerateStoresCleanAndObserved(t *testing.T) {
	ds := &Dataset{Points: 200}
	ds.Generate(SyntheticParams{Amp: 2, Period: 48, Offset: 2.5, Noise: 0.2, Seed: 3})
	if len(ds.Clean) != 200 || len(ds.Values) != 200 {
		t.Fatalf("lengths: clean %d observed %d", len(ds.Clean), len(ds.Values))
	}
	if ds.Target != "clean" || math.Abs(ds.NoiseSigma-0.2) > 1e-12 {
		t.Fatalf("metadata: target %q sigma %v", ds.Target, ds.NoiseSigma)
	}
	var sq float64
	for i := range ds.Clean {
		diff := ds.Values[i] - ds.Clean[i]
		sq += diff * diff
	}
	rms := math.Sqrt(sq / float64(len(ds.Clean)))
	if rms < 0.1 || rms > 0.4 {
		t.Fatalf("noise RMS %.4f out of range", rms)
	}
}

func TestForecastSeparatesCleanAndObserved(t *testing.T) {
	ds := testDataset(720, 240, 32, 16, 48)
	ds.NativeWindow, ds.NativeHorizon = 32, 16
	ds.Clean = append([]float64(nil), ds.Values...)
	for i := range ds.Values {
		ds.Values[i] += 0.3
	}
	ds.Target = "clean"
	ds.NoiseSigma = 0.3
	engine := NewEngine(&Catalog{})
	forecast, err := engine.ForecastAt(ds, 300, 16)
	if err != nil {
		t.Fatal(err)
	}
	if forecast.Target != "clean" {
		t.Fatalf("target: %q", forecast.Target)
	}
	if math.Abs(forecast.Actual[0]-ds.Clean[301]) > 1e-9 {
		t.Fatalf("actual should be clean: got %v want %v", forecast.Actual[0], ds.Clean[301])
	}
	if math.Abs(forecast.Observed[0]-ds.Values[301]) > 1e-9 {
		t.Fatalf("observed should be noisy: got %v want %v", forecast.Observed[0], ds.Values[301])
	}
}

func TestWindowChangeHidesPretrainedModels(t *testing.T) {
	ds := testDataset(720, 240, 32, 16, 48)
	ds.NativeWindow, ds.NativeHorizon = 32, 16
	ds.Models = []ModelInfo{{ID: "dnn", Name: "DNN"}}
	ds.Neural["dnn"] = fakeNeural{}
	engine := NewEngine(&Catalog{})

	same := ds.WithWindow(32, 16)
	forecast, err := engine.ForecastAt(same, 300, 16)
	if err != nil {
		t.Fatal(err)
	}
	findForecast(t, forecast.Models, "dnn")

	other := ds.WithWindow(16, 16)
	if len(other.Models) != 0 {
		t.Fatalf("pretrained models should be hidden: %v", other.Models)
	}
	forecast, err = engine.ForecastAt(other, 300, 16)
	if err != nil {
		t.Fatal(err)
	}
	for _, model := range forecast.Models {
		if model.ID == "dnn" {
			t.Fatal("dnn should not run at a non-native window")
		}
	}
	findForecast(t, forecast.Models, "ridge")
}

func TestVariantSelection(t *testing.T) {
	ds := testDataset(720, 240, 32, 16, 48)
	ds.NativeWindow, ds.NativeHorizon = 32, 16
	ds.Anchor = "mean"
	ds.Variants = []Variant{
		{Window: 16, Models: []ModelInfo{{ID: "dnn", Name: "DNN"}},
			Neural: map[string]Neural{"dnn": fakeNeural{}}},
		{Window: 32, Models: []ModelInfo{{ID: "dnn", Name: "DNN"}},
			Neural: map[string]Neural{"dnn": fakeNeural{}}},
		{Window: 64, Models: []ModelInfo{{ID: "dnn", Name: "DNN"}},
			Neural: map[string]Neural{"dnn": fakeNeural{}}},
	}

	clone := ds.WithWindow(16, 16)
	if clone.NativeWindow != 16 || len(clone.Models) != 1 || clone.Neural["dnn"] == nil {
		t.Fatalf("variant 16 not selected: native %d models %d", clone.NativeWindow, len(clone.Models))
	}
	if got := ds.WithWindow(24, 16); len(got.Models) != 0 || got.Neural != nil {
		t.Fatalf("variant 24 should be hidden: models %d neural %v", len(got.Models), got.Neural)
	}
	if got := ds.WithWindow(16, 17); len(got.Models) != 0 || got.Neural != nil {
		t.Fatalf("horizon above native should hide nets: models %d neural %v", len(got.Models), got.Neural)
	}
}

func TestBacktestMASEAndObserved(t *testing.T) {
	ds := testDataset(240, 120, 16, 8, 24)
	ds.NativeWindow, ds.NativeHorizon = 16, 8
	ds.Clean = append([]float64(nil), ds.Values...)
	for i := range ds.Values {
		ds.Values[i] += 0.2 * math.Sin(float64(i)*1.7)
	}
	ds.Target = "clean"
	ds.NoiseSigma = 0.2
	engine := NewEngine(&Catalog{})
	bt := engine.Backtest(ds, 8)
	naive := findScore(t, bt.Models, "naive")
	if math.Abs(naive.MASE-1) > 1e-6 {
		t.Fatalf("naive MASE should be 1: %v", naive.MASE)
	}
	harmonic := findScore(t, bt.Models, "harmonic")
	if harmonic.ObservedMAE <= harmonic.MAE {
		t.Fatalf("a noisy observation should add error: clean %v observed %v", harmonic.MAE, harmonic.ObservedMAE)
	}
	if harmonic.NoiseRatio <= 0 {
		t.Fatalf("harmonic noise ratio should be positive: %v", harmonic.NoiseRatio)
	}
}

func TestBasePeriod(t *testing.T) {
	real := &Dataset{Period: 365}
	if got := real.BasePeriod(); got != 365 {
		t.Fatalf("real period: got %v", got)
	}
	synth := &Dataset{}
	synth.Generate(SyntheticParams{Amp: 2, Period: 48, Noise: 0, Offset: 2.5, Seed: 1})
	if got := synth.BasePeriod(); got != 48 {
		t.Fatalf("synthetic period: got %v", got)
	}
}

func TestForecastAtIncludesHarmonic(t *testing.T) {
	ds := testDataset(720, 240, 32, 16, 48)
	engine := NewEngine(&Catalog{})
	forecast, err := engine.ForecastAt(ds, 300, 16)
	if err != nil {
		t.Fatal(err)
	}
	if forecast.Mode != "direct" {
		t.Fatalf("mode: %q", forecast.Mode)
	}
	harmonic := findForecast(t, forecast.Models, "harmonic")
	if harmonic.Params != 4 {
		t.Fatalf("harmonic params: %d", harmonic.Params)
	}
	if harmonic.MAE == nil || *harmonic.MAE > 1e-6 {
		t.Fatalf("harmonic should nail a clean cosine: %v", harmonic.MAE)
	}
	if len(harmonic.Pred) != 16 || len(forecast.Actual) != 16 {
		t.Fatalf("lengths: pred %d actual %d", len(harmonic.Pred), len(forecast.Actual))
	}
}

func TestForecastRecursiveRollsModels(t *testing.T) {
	ds := testDataset(720, 240, 32, 16, 48)
	engine := NewEngine(&Catalog{})
	forecast, err := engine.ForecastRecursive(ds, 300, 120)
	if err != nil {
		t.Fatal(err)
	}
	if forecast.Mode != "recursive" {
		t.Fatalf("mode: %q", forecast.Mode)
	}
	if forecast.Horizon != 120 || len(forecast.Actual) != 120 {
		t.Fatalf("horizon %d actual %d", forecast.Horizon, len(forecast.Actual))
	}
	harmonic := findForecast(t, forecast.Models, "harmonic")
	if *harmonic.MAE > 1e-6 {
		t.Fatalf("harmonic should stay exact when rolled: %v", *harmonic.MAE)
	}
	naive := findForecast(t, forecast.Models, "naive")
	if *naive.MAE < 0.5 {
		t.Fatalf("naive should drift on a cosine: %v", *naive.MAE)
	}
	for _, m := range forecast.Models {
		if len(m.Pred) != 120 {
			t.Fatalf("%s: %d predictions", m.ID, len(m.Pred))
		}
	}
}

func TestForecastRecursiveCache(t *testing.T) {
	ds := testDataset(720, 240, 32, 16, 48)
	engine := NewEngine(&Catalog{})
	first, err := engine.ForecastRecursive(ds, 300, 50)
	if err != nil {
		t.Fatal(err)
	}
	second, err := engine.ForecastRecursive(ds, 300, 50)
	if err != nil {
		t.Fatal(err)
	}
	if first != second {
		t.Fatal("expected the cached forecast pointer")
	}
}

func TestForecastRecursiveLimits(t *testing.T) {
	ds := testDataset(720, 240, 32, 16, 48)
	engine := NewEngine(&Catalog{})
	cases := []struct {
		name   string
		origin int
		h      int
	}{
		{"origin before window", 10, 5},
		{"horizon above cap", 300, maxRecursive + 1},
		{"horizon above remaining", 700, 30},
		{"no future left", 719, 1},
	}
	for _, tc := range cases {
		if _, err := engine.ForecastRecursive(ds, tc.origin, tc.h); err == nil {
			t.Fatalf("%s: expected an error", tc.name)
		}
	}
	if _, err := engine.ForecastAt(ds, 300, 17); err == nil {
		t.Fatal("direct mode must respect the trained horizon")
	}
}

func TestSeasonalRecursion(t *testing.T) {
	values := make([]float64, 80)
	for i := range values {
		values[i] = float64(i)
	}
	ds := &Dataset{Period: 12, Window: 4, Horizon: 6, Values: values}
	engine := NewEngine(&Catalog{})
	got := engine.recursivePath(ds, "seasonal", 20, 30)
	if len(got) != 30 {
		t.Fatalf("length: %d", len(got))
	}
	for d := 0; d < 12; d++ {
		if want := values[9+d]; got[d] != want { // 20+1+d-12
			t.Fatalf("step %d: got %v want %v", d, got[d], want)
		}
	}
	for d := 12; d < 30; d++ {
		if got[d] != got[d-12] {
			t.Fatalf("step %d should repeat step %d: %v vs %v", d, d-12, got[d], got[d-12])
		}
	}
}

func TestBacktestIncludesHarmonic(t *testing.T) {
	ds := testDataset(240, 120, 16, 8, 24)
	engine := NewEngine(&Catalog{})
	bt := engine.Backtest(ds, 8)
	if bt.Origins == 0 {
		t.Fatal("no origins")
	}
	harmonic := findScore(t, bt.Models, "harmonic")
	if harmonic.Params != 4 {
		t.Fatalf("harmonic params: %d", harmonic.Params)
	}
	naive := findScore(t, bt.Models, "naive")
	if harmonic.MAE >= naive.MAE {
		t.Fatalf("harmonic %.4f should beat naive %.4f", harmonic.MAE, naive.MAE)
	}
	if len(harmonic.ByHorizon) != 8 {
		t.Fatalf("by-horizon: %d", len(harmonic.ByHorizon))
	}
}

func TestEngineConcurrent(t *testing.T) {
	ds := testDataset(720, 240, 32, 16, 48)
	engine := NewEngine(&Catalog{})
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(offset int) {
			defer wg.Done()
			if _, err := engine.ForecastRecursive(ds, 300+offset, 40); err != nil {
				t.Errorf("recursive: %v", err)
			}
			if _, err := engine.ForecastAt(ds, 300+offset, 16); err != nil {
				t.Errorf("direct: %v", err)
			}
			engine.Backtest(ds, 16)
		}(i)
	}
	wg.Wait()
}

func TestModelParams(t *testing.T) {
	ds := testDataset(100, 50, 16, 8, 24)
	if got := modelParams(ds, "harmonic"); got != 4 {
		t.Fatalf("harmonic: %d", got)
	}
	if got := modelParams(ds, "naive"); got != 0 {
		t.Fatalf("naive: %d", got)
	}
	if got := modelParams(ds, "ridge"); got != 16*8+16+8 {
		t.Fatalf("ridge: %d", got)
	}
}
