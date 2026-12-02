package series

import (
	"fmt"
	"math"

	"tamlabs/internal/tamw"
)

// Neural is a window model trained offline and executed in Go.
type Neural interface {
	ID() string
	Params() int
	// Forecast receives the raw window and returns h absolute values.
	Forecast(window []float64, h int) []float64
}

// ---------- shared helpers ----------

func normalizeWindow(window []float64) ([]float32, float64, float64) {
	mean := mean(window)
	sd := std(window)
	if sd < 1e-8 {
		sd = 1
	}
	x := make([]float32, len(window))
	for i, v := range window {
		x[i] = float32((v - mean) / sd)
	}
	return x, mean, sd
}

// anchor reconstructs the forecast. The original real-series weights were
// trained against the last observed value; the clean-target synthetic weights
// are trained against the window mean. centerMean selects the latter.
func anchor(delta []float32, center, sd float64, h int) []float64 {
	n := min(h, len(delta))
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		out[i] = center + float64(delta[i])*sd
	}
	return out
}

func centerFor(window []float64, mean float64, centerMean bool) float64 {
	if centerMean {
		return mean
	}
	return window[len(window)-1]
}

func matvec(x []float32, w []float32, out, in int) []float32 {
	y := make([]float32, out)
	for o := 0; o < out; o++ {
		row := w[o*in : o*in+in]
		var sum float32
		for i := 0; i < in; i++ {
			sum += row[i] * x[i]
		}
		y[o] = sum
	}
	return y
}

func transpose(src []float32, in, out int) []float32 {
	dst := make([]float32, len(src))
	for i := 0; i < in; i++ {
		for o := 0; o < out; o++ {
			dst[o*in+i] = src[i*out+o]
		}
	}
	return dst
}

func sigmoid(v float32) float32 { return 1 / (1 + float32(math.Exp(float64(-v)))) }

// ---------- DNN ----------

// DNN is the two-hidden-layer dense network.
type DNN struct {
	w1, w2, w3      []float32 // [out][in]
	b1, b2, b3      []float32
	in, hidden, out int
	centerMean      bool
}

func (d *DNN) ID() string { return "dnn" }

func (d *DNN) Params() int {
	return len(d.w1) + len(d.b1) + len(d.w2) + len(d.b2) + len(d.w3) + len(d.b3)
}

func (d *DNN) Forecast(window []float64, h int) []float64 {
	x, mean, sd := normalizeWindow(window)
	h1 := make([]float32, d.hidden)
	for o := 0; o < d.hidden; o++ {
		sum := d.b1[o]
		row := d.w1[o*d.in : o*d.in+d.in]
		for i := 0; i < d.in; i++ {
			sum += row[i] * x[i]
		}
		if sum > 0 {
			h1[o] = sum
		}
	}
	h2 := make([]float32, d.hidden)
	for o := 0; o < d.hidden; o++ {
		sum := d.b2[o]
		row := d.w2[o*d.hidden : o*d.hidden+d.hidden]
		for i := 0; i < d.hidden; i++ {
			sum += row[i] * h1[i]
		}
		if sum > 0 {
			h2[o] = sum
		}
	}
	out := make([]float32, d.out)
	for o := 0; o < d.out; o++ {
		sum := d.b3[o]
		row := d.w3[o*d.hidden : o*d.hidden+d.hidden]
		for i := 0; i < d.hidden; i++ {
			sum += row[i] * h2[i]
		}
		out[o] = sum
	}
	return anchor(out, centerFor(window, mean, d.centerMean), sd, h)
}

// ---------- SimpleRNN ----------

type RNN struct {
	kernel, recurrent []float32 // [out][in], [out][units]
	bias              []float32
	wOut              []float32
	bOut              []float32
	in, units, out    int
	centerMean        bool
}

func (r *RNN) ID() string { return "rnn" }

func (r *RNN) Params() int {
	return len(r.kernel) + len(r.recurrent) + len(r.bias) + len(r.wOut) + len(r.bOut)
}

func (r *RNN) Forecast(window []float64, h int) []float64 {
	x, mean, sd := normalizeWindow(window)
	state := make([]float32, r.units)
	for t := 0; t < len(x); t++ {
		rec := matvec(state, r.recurrent, r.units, r.units)
		for o := 0; o < r.units; o++ {
			state[o] = float32(math.Tanh(float64(r.kernel[o]*x[t] + rec[o] + r.bias[o])))
		}
	}
	delta := matvec(state, r.wOut, r.out, r.units)
	for i := range delta {
		delta[i] += r.bOut[i]
	}
	return anchor(delta, centerFor(window, mean, r.centerMean), sd, h)
}

// ---------- LSTM ----------

type LSTM struct {
	kernel, recurrent []float32 // [4u][in], [4u][u]
	bias              []float32
	wOut              []float32
	bOut              []float32
	in, units, out    int
	centerMean        bool
}

func (l *LSTM) ID() string { return "lstm" }

func (l *LSTM) Params() int {
	return len(l.kernel) + len(l.recurrent) + len(l.bias) + len(l.wOut) + len(l.bOut)
}

func (l *LSTM) Forecast(window []float64, h int) []float64 {
	x, mean, sd := normalizeWindow(window)
	u := l.units
	hState := make([]float32, u)
	cState := make([]float32, u)
	for t := 0; t < len(x); t++ {
		xt := x[t]
		rec := matvec(hState, l.recurrent, 4*u, u)
		i := make([]float32, u)
		f := make([]float32, u)
		g := make([]float32, u)
		o := make([]float32, u)
		for j := 0; j < u; j++ {
			i[j] = sigmoid(l.kernel[j]*xt + rec[j] + l.bias[j])
			f[j] = sigmoid(l.kernel[u+j]*xt + rec[u+j] + l.bias[u+j])
			g[j] = float32(math.Tanh(float64(l.kernel[2*u+j]*xt + rec[2*u+j] + l.bias[2*u+j])))
			o[j] = sigmoid(l.kernel[3*u+j]*xt + rec[3*u+j] + l.bias[3*u+j])
		}
		for j := 0; j < u; j++ {
			cState[j] = f[j]*cState[j] + i[j]*g[j]
			hState[j] = o[j] * float32(math.Tanh(float64(cState[j])))
		}
	}
	delta := matvec(hState, l.wOut, l.out, u)
	for i := range delta {
		delta[i] += l.bOut[i]
	}
	return anchor(delta, centerFor(window, mean, l.centerMean), sd, h)
}

// ---------- GRU ----------

type GRU struct {
	kernel, recurrent []float32 // [3u][in], [3u][u]
	biasIn, biasRec   []float32 // each 3u
	wOut              []float32
	bOut              []float32
	in, units, out    int
	centerMean        bool
}

func (g *GRU) ID() string { return "gru" }

func (g *GRU) Params() int {
	return len(g.kernel) + len(g.recurrent) + len(g.biasIn) + len(g.biasRec) + len(g.wOut) + len(g.bOut)
}

func (g *GRU) Forecast(window []float64, h int) []float64 {
	x, mean, sd := normalizeWindow(window)
	u := g.units
	state := make([]float32, u)
	next := make([]float32, u)
	for t := 0; t < len(x); t++ {
		xt := x[t]
		rec := matvec(state, g.recurrent, 3*u, u)
		for j := 0; j < u; j++ {
			z := sigmoid(g.kernel[j]*xt + g.biasIn[j] + rec[j] + g.biasRec[j])
			r := sigmoid(g.kernel[u+j]*xt + g.biasIn[u+j] + rec[u+j] + g.biasRec[u+j])
			hh := float32(math.Tanh(float64(g.kernel[2*u+j]*xt + g.biasIn[2*u+j] + r*(rec[2*u+j]+g.biasRec[2*u+j]))))
			next[j] = z*state[j] + (1-z)*hh
		}
		copy(state, next)
	}
	delta := matvec(state, g.wOut, g.out, u)
	for i := range delta {
		delta[i] += g.bOut[i]
	}
	return anchor(delta, centerFor(window, mean, g.centerMean), sd, h)
}

// ---------- loader ----------

// LoadNeural builds one model from a TAMW file whose tensors use the model id
// as prefix, e.g. "lstm.rec.kernel".
func LoadNeural(f *tamw.File, id string, in, out int, centerMean bool) (Neural, error) {
	switch id {
	case "dnn":
		w1, err := f.GetShape("dnn.dense.w", in, 64)
		if err != nil {
			return nil, err
		}
		b1, _ := f.GetShape("dnn.dense.b", 64)
		w2, err := f.GetShape("dnn.dense_1.w", 64, 64)
		if err != nil {
			return nil, err
		}
		b2, _ := f.GetShape("dnn.dense_1.b", 64)
		w3, err := f.GetShape("dnn.out.w", 64, out)
		if err != nil {
			return nil, err
		}
		b3, _ := f.GetShape("dnn.out.b", out)
		if b1 == nil || b2 == nil || b3 == nil {
			return nil, fmt.Errorf("dnn: missing biases")
		}
		return &DNN{
			w1: transpose(w1.Data, in, 64), w2: transpose(w2.Data, 64, 64), w3: transpose(w3.Data, 64, out),
			b1: b1.Data, b2: b2.Data, b3: b3.Data,
			in: in, hidden: 64, out: out, centerMean: centerMean,
		}, nil

	case "rnn":
		k, err := f.GetShape("rnn.rec.kernel", 1, 32)
		if err != nil {
			return nil, err
		}
		rec, err := f.GetShape("rnn.rec.recurrent", 32, 32)
		if err != nil {
			return nil, err
		}
		b, err := f.GetShape("rnn.rec.bias", 32)
		if err != nil {
			return nil, err
		}
		wo, err := f.GetShape("rnn.out.w", 32, out)
		if err != nil {
			return nil, err
		}
		bo, err := f.GetShape("rnn.out.b", out)
		if err != nil {
			return nil, err
		}
		return &RNN{
			kernel: transpose(k.Data, 1, 32), recurrent: transpose(rec.Data, 32, 32),
			bias: b.Data, wOut: transpose(wo.Data, 32, out), bOut: bo.Data,
			in: in, units: 32, out: out, centerMean: centerMean,
		}, nil

	case "lstm":
		k, err := f.GetShape("lstm.rec.kernel", 1, 128)
		if err != nil {
			return nil, err
		}
		rec, err := f.GetShape("lstm.rec.recurrent", 32, 128)
		if err != nil {
			return nil, err
		}
		b, err := f.GetShape("lstm.rec.bias", 128)
		if err != nil {
			return nil, err
		}
		wo, err := f.GetShape("lstm.out.w", 32, out)
		if err != nil {
			return nil, err
		}
		bo, err := f.GetShape("lstm.out.b", out)
		if err != nil {
			return nil, err
		}
		return &LSTM{
			kernel: transpose(k.Data, 1, 128), recurrent: transpose(rec.Data, 32, 128),
			bias: b.Data, wOut: transpose(wo.Data, 32, out), bOut: bo.Data,
			in: in, units: 32, out: out, centerMean: centerMean,
		}, nil

	case "gru":
		k, err := f.GetShape("gru.rec.kernel", 1, 96)
		if err != nil {
			return nil, err
		}
		rec, err := f.GetShape("gru.rec.recurrent", 32, 96)
		if err != nil {
			return nil, err
		}
		b, err := f.GetShape("gru.rec.bias", 2, 96)
		if err != nil {
			return nil, err
		}
		wo, err := f.GetShape("gru.out.w", 32, out)
		if err != nil {
			return nil, err
		}
		bo, err := f.GetShape("gru.out.b", out)
		if err != nil {
			return nil, err
		}
		return &GRU{
			kernel: transpose(k.Data, 1, 96), recurrent: transpose(rec.Data, 32, 96),
			biasIn: b.Data[:96], biasRec: b.Data[96:],
			wOut: transpose(wo.Data, 32, out), bOut: bo.Data,
			in: in, units: 32, out: out, centerMean: centerMean,
		}, nil
	}
	return nil, fmt.Errorf("unknown neural model %q", id)
}
