// Package series implements the window models for the time-series lab.
package series

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"math"
	"math/rand"
	"path"
	"strconv"

	"tamlabs/internal/tamw"
)

// ModelInfo is the public description of one trained architecture.
type ModelInfo struct {
	ID       string  `json:"id"`
	Name     string  `json:"name"`
	Params   int     `json:"params"`
	TestMAE  float64 `json:"test_mae"`
	TestRMSE float64 `json:"test_rmse"`
	Epochs   int     `json:"epochs"`
}

// Variant is one pretrained model set for a specific window. The synthetic
// series ships one for each supported width; real series keep a single native
// window.
type Variant struct {
	Window int         `json:"window"`
	File   string      `json:"file"`
	Models []ModelInfo `json:"models"`
	Neural map[string]Neural
}

// SyntheticParams are the knobs of the generated cosine.
type SyntheticParams struct {
	Amp    float64 `json:"amp"`
	Period float64 `json:"period"`
	Phase  float64 `json:"phase"`
	Noise  float64 `json:"noise"`
	Offset float64 `json:"offset"`
	Seed   int64   `json:"seed"`
}

// Key is a stable cache key for a parameter combination.
func (p SyntheticParams) Key() string {
	return fmt.Sprintf("%.3f|%.3f|%.3f|%.3f|%.3f|%d", p.Amp, p.Period, p.Phase, p.Noise, p.Offset, p.Seed)
}

// Dataset is one series plus the metadata needed by the lab.
type Dataset struct {
	ID        string                `json:"id"`
	Name      string                `json:"name"`
	Unit      string                `json:"unit"`
	Place     string                `json:"place"`
	Source    string                `json:"source"`
	CSV       string                `json:"csv"`
	Period    int                   `json:"period"`
	Window    int                   `json:"window"`
	Horizon   int                   `json:"horizon"`
	Split     int                   `json:"split"`
	Points    int                   `json:"points"`
	DateFrom  string                `json:"date_start"`
	DateTo    string                `json:"date_end"`
	Synthetic bool                  `json:"synthetic"`
	Defaults  SyntheticParams       `json:"defaults,omitempty"`
	Ranges    map[string][2]float64 `json:"ranges,omitempty"`
	Models    []ModelInfo           `json:"models"`

	// NativeWindow and NativeHorizon are the sizes the neural weights were
	// trained for. The workbench can change Window/Horizon for the models that
	// refit at each origin, but the pretrained networks are only valid at their
	// native sizes.
	NativeWindow  int       `json:"native_window"`
	NativeHorizon int       `json:"native_horizon"`
	Target        string    `json:"target"`
	Anchor        string    `json:"anchor,omitempty"`
	NoiseSigma    float64   `json:"noise_sigma,omitempty"`
	Windows       []int     `json:"windows,omitempty"`
	Variants      []Variant `json:"variants,omitempty"`

	Values  []float64 `json:"-"`
	Clean   []float64 `json:"-"`
	Labels  []string  `json:"-"`
	Neural  map[string]Neural
	Variant string

	// activePeriod is the period of the synthetic variant currently
	// generated; it changes with the slider and is zero for real series.
	activePeriod float64
}

// BasePeriod is the period the harmonic model uses: the metadata period for a
// real series, or the slider period of the synthetic variant.
func (d *Dataset) BasePeriod() float64 {
	if d.activePeriod > 0 {
		return d.activePeriod
	}
	return float64(d.Period)
}

// Catalog holds every dataset in a stable order.
type Catalog struct {
	Sets  []*Dataset
	byID  map[string]*Dataset
	order []string
}

// Load reads metadata, CSV values and neural weights from the embedded assets.
func Load(fsys fs.FS, dir string) (*Catalog, error) {
	metaRaw, err := fs.ReadFile(fsys, path.Join(dir, "series.json"))
	if err != nil {
		return nil, err
	}
	var metas []*Dataset
	if err := json.Unmarshal(metaRaw, &metas); err != nil {
		return nil, err
	}
	cat := &Catalog{byID: make(map[string]*Dataset, len(metas))}
	for _, ds := range metas {
		ds.NativeWindow = ds.Window
		ds.NativeHorizon = ds.Horizon
		if ds.Target == "" {
			if ds.Synthetic {
				ds.Target = "clean"
			} else {
				ds.Target = "observed"
			}
		}
		if !ds.Synthetic {
			if err := loadValues(fsys, dir, ds); err != nil {
				return nil, fmt.Errorf("%s: %w", ds.ID, err)
			}
		}
		if len(ds.Variants) > 0 {
			for i := range ds.Variants {
				variant := &ds.Variants[i]
				blob, err := fs.ReadFile(fsys, path.Join(dir, variant.File))
				if err != nil {
					return nil, fmt.Errorf("%s/%d: %w", ds.ID, variant.Window, err)
				}
				file, err := tamw.Parse(blob)
				if err != nil {
					return nil, fmt.Errorf("%s/%d: %w", ds.ID, variant.Window, err)
				}
				variant.Neural = make(map[string]Neural, len(variant.Models))
				for _, info := range variant.Models {
					model, err := LoadNeural(file, info.ID, variant.Window, ds.Horizon, ds.Anchor == "mean")
					if err != nil {
						return nil, fmt.Errorf("%s/%d/%s: %w", ds.ID, variant.Window, info.ID, err)
					}
					variant.Neural[info.ID] = model
				}
			}
			var defaultVariant *Variant
			for i := range ds.Variants {
				if ds.Variants[i].Window == ds.Window {
					defaultVariant = &ds.Variants[i]
					break
				}
			}
			if defaultVariant == nil {
				return nil, fmt.Errorf("%s: no variant for window %d", ds.ID, ds.Window)
			}
			ds.Models = defaultVariant.Models
			ds.Neural = defaultVariant.Neural
		} else {
			blob, err := fs.ReadFile(fsys, path.Join(dir, ds.ID+".tamw"))
			if err != nil {
				return nil, err
			}
			file, err := tamw.Parse(blob)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", ds.ID, err)
			}
			ds.Neural = make(map[string]Neural, len(ds.Models))
			for _, info := range ds.Models {
				model, err := LoadNeural(file, info.ID, ds.Window, ds.Horizon, ds.Anchor == "mean")
				if err != nil {
					return nil, fmt.Errorf("%s/%s: %w", ds.ID, info.ID, err)
				}
				ds.Neural[info.ID] = model
			}
		}
		cat.Sets = append(cat.Sets, ds)
		cat.byID[ds.ID] = ds
		cat.order = append(cat.order, ds.ID)
	}
	return cat, nil
}

func loadValues(fsys fs.FS, dir string, ds *Dataset) error {
	file, err := fsys.Open(path.Join(dir, ds.CSV))
	if err != nil {
		return err
	}
	defer file.Close()
	reader := csv.NewReader(file)
	if _, err := reader.Read(); err != nil {
		return err
	}
	for {
		row, err := reader.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		if len(row) < 2 {
			continue
		}
		v, err := strconv.ParseFloat(row[1], 64)
		if err != nil {
			return err
		}
		ds.Values = append(ds.Values, v)
		ds.Labels = append(ds.Labels, row[0])
	}
	if len(ds.Values) == 0 {
		return fmt.Errorf("empty series")
	}
	ds.Points = len(ds.Values)
	if ds.Split <= 0 || ds.Split >= len(ds.Values) {
		ds.Split = int(float64(len(ds.Values)) * 0.7)
	}
	return nil
}

// Get returns a dataset by id.
func (c *Catalog) Get(id string) (*Dataset, bool) {
	ds, ok := c.byID[id]
	return ds, ok
}

// IDs returns the dataset ids in metadata order.
func (c *Catalog) IDs() []string { return c.order }

// Summary is the public, JSON-friendly view of a dataset.
type Summary struct {
	ID        string                `json:"id"`
	Name      string                `json:"name"`
	Unit      string                `json:"unit"`
	Place     string                `json:"place"`
	Source    string                `json:"source"`
	Period    int                   `json:"period"`
	Window    int                   `json:"window"`
	Horizon   int                   `json:"horizon"`
	Split     int                   `json:"split"`
	Points    int                   `json:"points"`
	DateFrom  string                `json:"date_start"`
	DateTo    string                `json:"date_end"`
	Synthetic bool                  `json:"synthetic"`
	Defaults  SyntheticParams       `json:"defaults,omitempty"`
	Ranges    map[string][2]float64 `json:"ranges,omitempty"`
	Models    []ModelInfo           `json:"models"`
	// BasePeriod is the period the harmonic model assumes: the metadata
	// period of a real series or the active slider period of the synthetic.
	BasePeriod    float64 `json:"base_period,omitempty"`
	NativeWindow  int     `json:"native_window"`
	NativeHorizon int     `json:"native_horizon"`
	Target        string  `json:"target"`
	Anchor        string  `json:"anchor,omitempty"`
	NoiseSigma    float64 `json:"noise_sigma,omitempty"`
	Windows       []int   `json:"windows,omitempty"`
	// Legacy fields used by the model cards: the dense model's figures.
	Params  int     `json:"params"`
	Offline float64 `json:"offline_mae"`
	Epochs  int     `json:"trained_epochs"`
}

// Summary builds the public view.
func (d *Dataset) Summary() Summary {
	out := Summary{
		ID: d.ID, Name: d.Name, Unit: d.Unit, Place: d.Place, Source: d.Source,
		Period: d.Period, Window: d.Window, Horizon: d.Horizon, Split: d.Split,
		Points: d.Points, DateFrom: d.DateFrom, DateTo: d.DateTo,
		Synthetic: d.Synthetic, Defaults: d.Defaults, Ranges: d.Ranges, Models: d.Models,
		BasePeriod: d.BasePeriod(), NativeWindow: d.NativeWindow, NativeHorizon: d.NativeHorizon,
		Target: d.Target, Anchor: d.Anchor, NoiseSigma: d.NoiseSigma, Windows: d.Windows,
	}
	if len(d.Models) > 0 {
		pick := d.Models[0]
		for _, m := range d.Models {
			if m.ID == "dnn" {
				pick = m
			}
		}
		out.Params = pick.Params
		out.Offline = pick.TestMAE
		out.Epochs = pick.Epochs
	}
	return out
}

// Clone returns a copy with its own values and labels, so the synthetic
// generator can produce a transient dataset without touching the catalog.
func (d *Dataset) Clone() *Dataset {
	copy := *d
	copy.Values = append([]float64(nil), d.Values...)
	copy.Clean = append([]float64(nil), d.Clean...)
	copy.Labels = append([]string(nil), d.Labels...)
	return &copy
}

// WithWindow returns a transient dataset with the requested window and
// horizon. The pretrained networks are hidden when either size differs from
// the sizes their weights were trained for; the adaptive models keep working.
func (d *Dataset) WithWindow(window, horizon int) *Dataset {
	if window < 8 {
		window = d.Window
	}
	if horizon < 1 {
		horizon = d.Horizon
	}
	clone := d.Clone()
	clone.Window = window
	clone.Horizon = horizon
	if len(d.Variants) > 0 {
		if horizon > d.nativeHorizon() {
			clone.Models = nil
			clone.Neural = nil
			return clone
		}
		for _, variant := range d.Variants {
			if variant.Window == window {
				clone.Models = variant.Models
				clone.Neural = variant.Neural
				clone.NativeWindow = variant.Window
				clone.NativeHorizon = d.nativeHorizon()
				return clone
			}
		}
		clone.Models = nil
		clone.Neural = nil
		return clone
	}
	if window != d.nativeWindow() || horizon > d.nativeHorizon() {
		clone.Models = nil
		clone.Neural = nil
	}
	return clone
}

// Generate builds the clean cosine and its noisy observation. Clean is the
// target the lab wants to recover; Values is what the models actually see.
func (d *Dataset) Generate(p SyntheticParams) {
	n := d.Points
	if n <= 0 {
		n = 720
	}
	d.Values = make([]float64, n)
	d.Clean = make([]float64, n)
	d.Labels = make([]string, n)
	d.activePeriod = p.Period
	d.NoiseSigma = p.Noise
	d.Target = "clean"
	rng := newNormal(p.Seed)
	for i := 0; i < n; i++ {
		clean := p.Offset + p.Amp*math.Cos(2*math.Pi*float64(i)/p.Period+p.Phase)
		v := clean
		if p.Noise > 0 {
			v += p.Noise * rng()
		}
		d.Clean[i] = clean
		d.Values[i] = v
		d.Labels[i] = strconv.Itoa(i)
	}
	d.Variant = p.Key()
}

func newNormal(seed int64) func() float64 {
	return rand.New(rand.NewSource(seed)).NormFloat64
}

func mean(v []float64) float64 {
	var s float64
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

func std(v []float64) float64 {
	m := mean(v)
	var s float64
	for _, x := range v {
		d := x - m
		s += d * d
	}
	return math.Sqrt(s / float64(len(v)))
}
