package series

import (
	"math"
)

// Ridge is a direct multi-step linear model on the last W lags.
type Ridge struct {
	W, H         int
	Beta         []float64 // [W][H]
	MeanX, MeanY []float64
}

// FitRidge trains on every window that ends at or before origin, limited to
// maxHistory samples so a refit stays cheap on the board.
func FitRidge(y []float64, origin, w, h, maxHistory int, lambda float64) (*Ridge, bool) {
	if origin < w || origin >= len(y) || h < 1 {
		return nil, false
	}
	hi := origin - h
	lo := hi - maxHistory + 1
	if lo < w-1 {
		lo = w - 1
	}
	n := hi - lo + 1
	if n < w+2 {
		return nil, false
	}

	meanX := make([]float64, w)
	meanY := make([]float64, h)
	for i := lo; i <= hi; i++ {
		for j := 0; j < w; j++ {
			meanX[j] += y[i-w+1+j]
		}
		for t := 0; t < h; t++ {
			meanY[t] += y[i+1+t]
		}
	}
	for j := range meanX {
		meanX[j] /= float64(n)
	}
	for t := range meanY {
		meanY[t] /= float64(n)
	}

	xtx := make([]float64, w*w)
	xty := make([]float64, w*h)
	x := make([]float64, w)
	yy := make([]float64, h)
	for i := lo; i <= hi; i++ {
		for j := 0; j < w; j++ {
			x[j] = y[i-w+1+j] - meanX[j]
		}
		for t := 0; t < h; t++ {
			yy[t] = y[i+1+t] - meanY[t]
		}
		for j := 0; j < w; j++ {
			xj := x[j]
			if xj == 0 {
				continue
			}
			row := xtx[j*w:]
			for k := 0; k < w; k++ {
				row[k] += xj * x[k]
			}
			rowY := xty[j*h:]
			for t := 0; t < h; t++ {
				rowY[t] += xj * yy[t]
			}
		}
	}
	for j := 0; j < w; j++ {
		xtx[j*w+j] += lambda
	}

	beta, ok := choleskySolve(xtx, xty, w, h)
	if !ok {
		return nil, false
	}
	return &Ridge{W: w, H: h, Beta: beta, MeanX: meanX, MeanY: meanY}, true
}

// Predict forecasts h steps from a window that ends at the origin.
func (r *Ridge) Predict(window []float64) []float64 {
	out := make([]float64, r.H)
	copy(out, r.MeanY)
	for j := 0; j < r.W; j++ {
		xj := window[j] - r.MeanX[j]
		if xj == 0 {
			continue
		}
		row := r.Beta[j*r.H:]
		for t := 0; t < r.H; t++ {
			out[t] += xj * row[t]
		}
	}
	return out
}

// choleskySolve solves A X = B for symmetric positive definite A (n x n) and
// B (n x m), returning X as [n][m].
func choleskySolve(a, b []float64, n, m int) ([]float64, bool) {
	l := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			sum := a[i*n+j]
			for k := 0; k < j; k++ {
				sum -= l[i*n+k] * l[j*n+k]
			}
			if i == j {
				if sum <= 1e-12 {
					return nil, false
				}
				l[i*n+j] = math.Sqrt(sum)
			} else {
				l[i*n+j] = sum / l[j*n+j]
			}
		}
	}
	x := make([]float64, n*m)
	z := make([]float64, n)
	for col := 0; col < m; col++ {
		for i := 0; i < n; i++ {
			sum := b[i*m+col]
			for k := 0; k < i; k++ {
				sum -= l[i*n+k] * z[k]
			}
			z[i] = sum / l[i*n+i]
		}
		for i := n - 1; i >= 0; i-- {
			sum := z[i]
			for k := i + 1; k < n; k++ {
				sum -= l[k*n+i] * x[k*m+col]
			}
			x[i*m+col] = sum / l[i*n+i]
		}
	}
	return x, true
}
