package series

import "math"

// Harmonic is a closed-form harmonic regression with a known period: level,
// linear trend and one cosine/sine pair. Four coefficients, fitted on the
// observations up to the origin and evaluated at any future time.
//
// It is the model of the notebook's Fourier cell: when the basis carries the
// right frequency, a periodic signal needs a handful of parameters instead of
// a deep network. The frequency is *given*, never learned, and that is the
// point the series page makes visible.
type Harmonic struct {
	Period float64
	Coef   [4]float64 // level, trend, cos, sin
	T0     float64
	Scale  float64
}

// harmonicLambda keeps the normal equations invertible when the window is
// shorter than one period.
const harmonicLambda = 1e-8

// FitHarmonic solves the normal equations for the features
// [1, (t-t0)/scale, cos(wt), sin(wt)] over the last maxHistory observations.
func FitHarmonic(values []float64, origin int, period float64, maxHistory int) (*Harmonic, bool) {
	if period <= 0 || origin < 0 || origin >= len(values) || maxHistory < 8 {
		return nil, false
	}
	hi := origin
	lo := hi - maxHistory + 1
	if lo < 0 {
		lo = 0
	}
	n := hi - lo + 1
	if n < 8 {
		return nil, false
	}
	h := &Harmonic{Period: period, T0: float64(origin + 1), Scale: float64(n)}
	omega := 2 * math.Pi / period
	var ata [4][4]float64
	var atb [4]float64
	for i := lo; i <= hi; i++ {
		t := float64(i)
		x := [4]float64{1, (t - h.T0) / h.Scale, math.Cos(omega * t), math.Sin(omega * t)}
		for a := 0; a < 4; a++ {
			atb[a] += x[a] * values[i]
			for b := 0; b < 4; b++ {
				ata[a][b] += x[a] * x[b]
			}
		}
	}
	a := make([]float64, 16)
	b := make([]float64, 4)
	for i := 0; i < 4; i++ {
		b[i] = atb[i]
		for j := 0; j < 4; j++ {
			a[i*4+j] = ata[i][j]
		}
		a[i*4+i] += harmonicLambda
	}
	coef, ok := choleskySolve(a, b, 4, 1)
	if !ok {
		return nil, false
	}
	copy(h.Coef[:], coef)
	return h, true
}

// At evaluates the fitted function at index t.
func (h *Harmonic) At(t float64) float64 {
	omega := 2 * math.Pi / h.Period
	return h.Coef[0] +
		h.Coef[1]*(t-h.T0)/h.Scale +
		h.Coef[2]*math.Cos(omega*t) +
		h.Coef[3]*math.Sin(omega*t)
}

// Forecast returns the values at origin+1 .. origin+steps.
func (h *Harmonic) Forecast(origin, steps int) []float64 {
	out := make([]float64, steps)
	for i := range out {
		out[i] = h.At(float64(origin + 1 + i))
	}
	return out
}
