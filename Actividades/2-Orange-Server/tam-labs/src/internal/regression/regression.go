// Package regression trains the tiny function-approximation models used by the
// regression lab: a one-dimensional MLP compared with the closed-form fit of a
// line or a cosine with a known frequency.
package regression

import (
	"math"
	"math/rand"
	"time"
)

// Request describes one regression experiment.
type Request struct {
	Kind       string  `json:"kind"` // "line" or "cosine"
	M          float64 `json:"m"`
	B          float64 `json:"b"`
	Amp        float64 `json:"amp"`
	Freq       float64 `json:"freq"`
	Phase      float64 `json:"phase"`
	Offset     float64 `json:"offset"`
	Noise      float64 `json:"noise"`
	Points     int     `json:"points"`
	TrainSplit float64 `json:"train_split"`
	SplitMode  string  `json:"split_mode"` // "interpolate" or "extrapolate"
	LR         float64 `json:"lr"`
	Epochs     int     `json:"epochs"`
	Seed       int64   `json:"seed"`
}

// Fit is one model's curve over the dense evaluation grid plus its test error.
type Fit struct {
	Label  string    `json:"label"`
	X      []float64 `json:"x"`
	Y      []float64 `json:"y"`
	MSE    float64   `json:"mse"`
	MAE    float64   `json:"mae"`
	R2     float64   `json:"r2"`
	Params int       `json:"params"`
}

// Result is the full payload for the regression page.
type Result struct {
	Kind      string    `json:"kind"`
	SplitMode string    `json:"split_mode"`
	TrainX    []float64 `json:"train_x"`
	TrainY    []float64 `json:"train_y"`
	TestX     []float64 `json:"test_x"`
	TestY     []float64 `json:"test_y"`
	TrueX     []float64 `json:"true_x"`
	TrueY     []float64 `json:"true_y"`
	Loss      []float64 `json:"loss"`
	ValLoss   []float64 `json:"val_loss"`
	Closed    Fit       `json:"closed"`
	MLP       Fit       `json:"mlp"`
	TrainMS   float64   `json:"train_ms"`
	Epochs    int       `json:"epochs"`
	LR        float64   `json:"lr"`
	Hidden    int       `json:"hidden"`
}

const (
	minPoints = 60
	maxPoints = 900
	minEpochs = 40
	maxEpochs = 1000
	hidden    = 12
	grid      = 220
)

// Train runs one experiment. The split is chronological: the model trains on
// the first part of the domain and is tested on the rest, so the error measures
// extrapolation rather than interpolation.
func Train(req Request) Result {
	req = sanitize(req)
	n := req.Points
	x, _, noisy := generate(req, n)
	split := int(float64(n) * req.TrainSplit)
	if split < 2 {
		split = 2
	}
	if split > n-2 {
		split = n - 2
	}

	xTrain, yTrain, xTest, yTest := splitData(x, noisy, split, req.SplitMode, req.Seed)

	trueX := make([]float64, grid)
	trueY := make([]float64, grid)
	for i := 0; i < grid; i++ {
		trueX[i] = x[0] + (x[n-1]-x[0])*float64(i)/float64(grid-1)
		trueY[i] = cleanAt(req, trueX[i])
	}

	closedX, closedY, closedParams, closedLabel := closedFit(req, xTrain, yTrain, trueX)
	closed := Fit{
		Label: closedLabel, X: closedX, Y: closedY, Params: closedParams,
	}
	fillMetrics(&closed, xTest, yTest)

	started := time.Now()
	mlpX, mlpY, loss, valLoss, epochs := trainMLP(req, xTrain, yTrain, xTest, yTest, trueX)
	elapsed := float64(time.Since(started).Microseconds()) / 1000
	mlp := Fit{
		Label: "MLP 1→12→12→1", X: mlpX, Y: mlpY, Params: 1*hidden + hidden + hidden*hidden + hidden + hidden + 1,
	}
	fillMetrics(&mlp, xTest, yTest)

	return Result{
		Kind: req.Kind, SplitMode: req.SplitMode,
		TrainX: xTrain, TrainY: yTrain, TestX: xTest, TestY: yTest,
		TrueX: trueX, TrueY: trueY, Loss: loss, ValLoss: valLoss,
		Closed: closed, MLP: mlp, TrainMS: elapsed, Epochs: epochs, LR: req.LR, Hidden: hidden,
	}
}

func sanitize(r Request) Request {
	if r.Kind != "cosine" {
		r.Kind = "line"
	}
	if r.SplitMode != "extrapolate" {
		r.SplitMode = "interpolate"
	}
	if r.Points < minPoints || r.Points > maxPoints {
		r.Points = 220
	}
	if r.TrainSplit < 0.5 || r.TrainSplit > 0.9 {
		r.TrainSplit = 0.7
	}
	if r.LR < 1e-4 || r.LR > 0.5 {
		r.LR = 0.01
	}
	if r.Epochs < minEpochs || r.Epochs > maxEpochs {
		r.Epochs = 400
	}
	if r.Noise < 0 || r.Noise > 5 {
		r.Noise = 0.15
	}
	if r.Seed == 0 {
		r.Seed = 1
	}
	if r.M == 0 {
		r.M = 2
	}
	if r.B == 0 {
		r.B = 1
	}
	if r.Amp == 0 {
		r.Amp = 1
	}
	if r.Freq <= 0 || r.Freq > 10 {
		r.Freq = 1.5
	}
	return r
}

func domain(kind string) (float64, float64) {
	if kind == "cosine" {
		return 0, 2
	}
	return -5, 5
}

func generate(req Request, n int) (x, clean, noisy []float64) {
	lo, hi := domain(req.Kind)
	x = make([]float64, n)
	clean = make([]float64, n)
	noisy = make([]float64, n)
	rng := rand.New(rand.NewSource(req.Seed))
	for i := 0; i < n; i++ {
		x[i] = lo + (hi-lo)*float64(i)/float64(n-1)
		clean[i] = cleanAt(req, x[i])
		noisy[i] = clean[i]
		if req.Noise > 0 {
			noisy[i] += req.Noise * rng.NormFloat64()
		}
	}
	return x, clean, noisy
}

// splitData returns the train/test split. "extrapolate" keeps the
// chronological order, so the test region is outside the training domain;
// "interpolate" shuffles the points, like the notebook's train_test_split.
func splitData(x, y []float64, split int, mode string, seed int64) (trainX, trainY, testX, testY []float64) {
	if mode != "extrapolate" {
		indices := rand.New(rand.NewSource(seed + 17)).Perm(len(x))
		for i, index := range indices {
			if i < split {
				trainX = append(trainX, x[index])
				trainY = append(trainY, y[index])
			} else {
				testX = append(testX, x[index])
				testY = append(testY, y[index])
			}
		}
		return trainX, trainY, testX, testY
	}
	return x[:split], y[:split], x[split:], y[split:]
}

func cleanAt(req Request, x float64) float64 {
	if req.Kind == "cosine" {
		return req.Offset + req.Amp*math.Cos(2*math.Pi*req.Freq*x+req.Phase)
	}
	return req.M*x + req.B
}

func closedFit(req Request, x, y, gridX []float64) ([]float64, []float64, int, string) {
	out := make([]float64, len(gridX))
	if req.Kind == "cosine" {
		coef := fitHarmonic(x, y, req.Freq)
		for i, v := range gridX {
			omega := 2 * math.Pi * req.Freq * v
			out[i] = coef[0] + coef[1]*math.Cos(omega) + coef[2]*math.Sin(omega)
		}
		return gridX, out, 3, "armónico (ω conocida)"
	}
	m, b := fitLine(x, y)
	for i, v := range gridX {
		out[i] = m*v + b
	}
	return gridX, out, 2, "mínimos cuadrados"
}

func fitLine(x, y []float64) (m, b float64) {
	var sx, sy float64
	for i := range x {
		sx += x[i]
		sy += y[i]
	}
	n := float64(len(x))
	xm, ym := sx/n, sy/n
	var cov, varx float64
	for i := range x {
		dx := x[i] - xm
		cov += dx * (y[i] - ym)
		varx += dx * dx
	}
	if math.Abs(varx) < 1e-12 {
		return 0, ym
	}
	m = cov / varx
	return m, ym - m*xm
}

func fitHarmonic(x, y []float64, freq float64) [3]float64 {
	var ata [3][3]float64
	var atb [3]float64
	for i := range x {
		omega := 2 * math.Pi * freq * x[i]
		f := [3]float64{1, math.Cos(omega), math.Sin(omega)}
		for a := 0; a < 3; a++ {
			atb[a] += f[a] * y[i]
			for b := 0; b < 3; b++ {
				ata[a][b] += f[a] * f[b]
			}
		}
	}
	return solve3(ata, atb)
}

func solve3(a [3][3]float64, b [3]float64) [3]float64 {
	for col := 0; col < 3; col++ {
		pivot := col
		for row := col + 1; row < 3; row++ {
			if math.Abs(a[row][col]) > math.Abs(a[pivot][col]) {
				pivot = row
			}
		}
		if math.Abs(a[pivot][col]) < 1e-12 {
			return [3]float64{}
		}
		if pivot != col {
			a[col], a[pivot] = a[pivot], a[col]
			b[col], b[pivot] = b[pivot], b[col]
		}
		div := a[col][col]
		for j := col; j < 3; j++ {
			a[col][j] /= div
		}
		b[col] /= div
		for row := 0; row < 3; row++ {
			if row == col {
				continue
			}
			factor := a[row][col]
			for j := col; j < 3; j++ {
				a[row][j] -= factor * a[col][j]
			}
			b[row] -= factor * b[col]
		}
	}
	return b
}

func fillMetrics(fit *Fit, x, y []float64) {
	if len(x) == 0 {
		return
	}
	var mse, mae, meanY float64
	for _, v := range y {
		meanY += v
	}
	meanY /= float64(len(y))
	var ssTot float64
	for i := range x {
		pred := interpolate(fit.X, fit.Y, x[i])
		diff := pred - y[i]
		mse += diff * diff
		mae += math.Abs(diff)
		ssTot += (y[i] - meanY) * (y[i] - meanY)
	}
	n := float64(len(x))
	fit.MSE = mse / n
	fit.MAE = mae / n
	if ssTot > 1e-12 {
		fit.R2 = 1 - mse/ssTot
	}
}

func interpolate(x, y []float64, at float64) float64 {
	if len(x) == 0 {
		return 0
	}
	if at <= x[0] {
		return y[0]
	}
	if at >= x[len(x)-1] {
		return y[len(y)-1]
	}
	lo, hi := 0, len(x)-1
	for hi-lo > 1 {
		mid := (lo + hi) / 2
		if x[mid] <= at {
			lo = mid
		} else {
			hi = mid
		}
	}
	span := x[hi] - x[lo]
	if math.Abs(span) < 1e-12 {
		return y[lo]
	}
	t := (at - x[lo]) / span
	return y[lo]*(1-t) + y[hi]*t
}

// trainMLP fits a 1-H-H-1 tanh network with Adam. Inputs and targets are
// normalised with the training statistics so the same learning rate works for
// the line and the cosine.
func trainMLP(req Request, xTrain, yTrain, xTest, yTest, gridX []float64) ([]float64, []float64, []float64, []float64, int) {
	xMean, xStd := meanStd(xTrain)
	yMean, yStd := meanStd(yTrain)
	norm := func(v, mean, sd float64) float64 {
		if sd < 1e-9 {
			return 0
		}
		return (v - mean) / sd
	}

	h := hidden
	params := make([]float64, 1*h+h+h*h+h+h+1)
	rng := rand.New(rand.NewSource(req.Seed))
	for i := range params {
		params[i] = rng.NormFloat64() * 0.4
	}
	grad := make([]float64, len(params))
	adamM := make([]float64, len(params))
	adamV := make([]float64, len(params))
	beta1, beta2 := 0.9, 0.999
	eps := 1e-8

	offW1 := 0
	offB1 := offW1 + h
	offW2 := offB1 + h
	offB2 := offW2 + h*h
	offW3 := offB2 + h
	offB3 := offW3 + h

	forward := func(raw float64) (h1, h2 []float64, out float64) {
		x := norm(raw, xMean, xStd)
		h1 = make([]float64, h)
		h2 = make([]float64, h)
		for j := 0; j < h; j++ {
			h1[j] = math.Tanh(params[offW1+j]*x + params[offB1+j])
		}
		for j := 0; j < h; j++ {
			sum := params[offB2+j]
			for k := 0; k < h; k++ {
				sum += params[offW2+j*h+k] * h1[k]
			}
			h2[j] = math.Tanh(sum)
		}
		out = params[offB3]
		for j := 0; j < h; j++ {
			out += params[offW3+j] * h2[j]
		}
		return h1, h2, out
	}

	losses := make([]float64, 0, req.Epochs)
	valLosses := make([]float64, 0, req.Epochs)
	step := 0
	for epoch := 0; epoch < req.Epochs; epoch++ {
		for i := range grad {
			grad[i] = 0
		}
		var trainLoss float64
		for i := range xTrain {
			x := norm(xTrain[i], xMean, xStd)
			target := norm(yTrain[i], yMean, yStd)
			h1, h2, out := forward(xTrain[i])
			diff := out - target
			trainLoss += diff * diff
			dOut := 2 * diff / float64(len(xTrain))

			grad[offB3] += dOut
			for j := 0; j < h; j++ {
				grad[offW3+j] += dOut * h2[j]
			}
			dH2 := make([]float64, h)
			for j := 0; j < h; j++ {
				dH2[j] = dOut * params[offW3+j] * (1 - h2[j]*h2[j])
				grad[offB2+j] += dH2[j]
				for k := 0; k < h; k++ {
					grad[offW2+j*h+k] += dH2[j] * h1[k]
				}
			}
			dH1 := make([]float64, h)
			for k := 0; k < h; k++ {
				var sum float64
				for j := 0; j < h; j++ {
					sum += dH2[j] * params[offW2+j*h+k]
				}
				dH1[k] = sum * (1 - h1[k]*h1[k])
				grad[offB1+k] += dH1[k]
				grad[offW1+k] += dH1[k] * x
			}
		}
		losses = append(losses, trainLoss/float64(len(xTrain)))

		var valLoss float64
		for i := range xTest {
			_, _, out := forward(xTest[i])
			diff := out - norm(yTest[i], yMean, yStd)
			valLoss += diff * diff
		}
		if len(xTest) > 0 {
			valLoss /= float64(len(xTest))
		}
		valLosses = append(valLosses, valLoss)

		step++
		for i := range params {
			adamM[i] = beta1*adamM[i] + (1-beta1)*grad[i]
			adamV[i] = beta2*adamV[i] + (1-beta2)*grad[i]*grad[i]
			mHat := adamM[i] / (1 - math.Pow(beta1, float64(step)))
			vHat := adamV[i] / (1 - math.Pow(beta2, float64(step)))
			params[i] -= req.LR * mHat / (math.Sqrt(vHat) + eps)
		}
		if math.IsNaN(losses[len(losses)-1]) || math.IsInf(losses[len(losses)-1], 0) {
			losses[len(losses)-1] = 1e9
			break
		}
	}

	pred := make([]float64, len(gridX))
	for i, v := range gridX {
		_, _, out := forward(v)
		pred[i] = out*yStd + yMean
	}
	return gridX, pred, losses, valLosses, len(losses)
}

func meanStd(values []float64) (mean, sd float64) {
	if len(values) == 0 {
		return 0, 1
	}
	for _, v := range values {
		mean += v
	}
	mean /= float64(len(values))
	for _, v := range values {
		diff := v - mean
		sd += diff * diff
	}
	sd = math.Sqrt(sd / float64(len(values)))
	if sd < 1e-9 {
		sd = 1
	}
	return mean, sd
}
