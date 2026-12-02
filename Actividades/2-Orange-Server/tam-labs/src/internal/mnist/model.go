// Package mnist runs both trained digit classifiers with no TensorFlow.
package mnist

import (
	"fmt"
	"math"
	"runtime"
	"sync"

	"tamlabs/internal/tamw"
)

// Dense is the 784-64-16-10 multilayer perceptron.
type Dense struct {
	w1, w2, w3 []float32 // transposed: [out][in]
	b1, b2, b3 []float32
}

// Conv is the two-layer convolutional network.
type Conv struct {
	w1, w2, wd []float32 // conv kernels in [co][ky][kx][ci] order
	b1, b2, bd []float32
}

// Engine holds both models plus their metadata.
type Engine struct {
	Dense *Dense
	Conv  *Conv
}

// Params counts trainable scalars.
func (d *Dense) Params() int {
	return len(d.w1) + len(d.b1) + len(d.w2) + len(d.b2) + len(d.w3) + len(d.b3)
}

// Params counts trainable scalars.
func (c *Conv) Params() int {
	return len(c.w1) + len(c.b1) + len(c.w2) + len(c.b2) + len(c.wd) + len(c.bd)
}

// LoadDense parses the MLP blob.
func LoadDense(blob []byte) (*Dense, error) {
	f, err := tamw.Parse(blob)
	if err != nil {
		return nil, err
	}
	w1, err := f.GetShape("dense.w", 784, 64)
	if err != nil {
		return nil, err
	}
	b1, err := f.GetShape("dense.b", 64)
	if err != nil {
		return nil, err
	}
	w2, err := f.GetShape("dense_1.w", 64, 16)
	if err != nil {
		return nil, err
	}
	b2, err := f.GetShape("dense_1.b", 16)
	if err != nil {
		return nil, err
	}
	w3, err := f.GetShape("dense_2.w", 16, 10)
	if err != nil {
		return nil, err
	}
	b3, err := f.GetShape("dense_2.b", 10)
	if err != nil {
		return nil, err
	}
	return &Dense{
		w1: transpose(w1.Data, 784, 64),
		w2: transpose(w2.Data, 64, 16),
		w3: transpose(w3.Data, 16, 10),
		b1: b1.Data, b2: b2.Data, b3: b3.Data,
	}, nil
}

// LoadConv parses the CNN blob.
func LoadConv(blob []byte) (*Conv, error) {
	f, err := tamw.Parse(blob)
	if err != nil {
		return nil, err
	}
	w1, err := f.GetShape("conv2d.w", 3, 3, 1, 32)
	if err != nil {
		return nil, err
	}
	b1, err := f.GetShape("conv2d.b", 32)
	if err != nil {
		return nil, err
	}
	w2, err := f.GetShape("conv2d_1.w", 3, 3, 32, 64)
	if err != nil {
		return nil, err
	}
	b2, err := f.GetShape("conv2d_1.b", 64)
	if err != nil {
		return nil, err
	}
	wd, err := f.GetShape("dense.w", 36864, 10)
	if err != nil {
		return nil, err
	}
	bd, err := f.GetShape("dense.b", 10)
	if err != nil {
		return nil, err
	}
	return &Conv{
		w1: convWeights(w1.Data, 1, 32),
		w2: convWeights(w2.Data, 32, 64),
		wd: transpose(wd.Data, 36864, 10),
		b1: b1.Data, b2: b2.Data, bd: bd.Data,
	}, nil
}

// transpose turns [in][out] into [out][in].
func transpose(src []float32, in, out int) []float32 {
	dst := make([]float32, len(src))
	for i := 0; i < in; i++ {
		for o := 0; o < out; o++ {
			dst[o*in+i] = src[i*out+o]
		}
	}
	return dst
}

// convWeights turns Keras [ky][kx][ci][co] into [co][ky][kx][ci].
func convWeights(src []float32, cin, cout int) []float32 {
	const k = 3
	dst := make([]float32, len(src))
	for ky := 0; ky < k; ky++ {
		for kx := 0; kx < k; kx++ {
			for ci := 0; ci < cin; ci++ {
				for co := 0; co < cout; co++ {
					srcIdx := ((ky*k+kx)*cin+ci)*cout + co
					dstIdx := ((co*k+ky)*k+kx)*cin + ci
					dst[dstIdx] = src[srcIdx]
				}
			}
		}
	}
	return dst
}

// Forward classifies a 28x28 image with values in [0,1] (row-major, 784).
func (d *Dense) Forward(img []float32) []float32 {
	h1 := make([]float32, 64)
	for o := 0; o < 64; o++ {
		sum := d.b1[o]
		row := d.w1[o*784 : o*784+784]
		for i := 0; i < 784; i++ {
			sum += row[i] * img[i]
		}
		if sum > 0 {
			h1[o] = sum
		}
	}
	h2 := make([]float32, 16)
	for o := 0; o < 16; o++ {
		sum := d.b2[o]
		row := d.w2[o*64 : o*64+64]
		for i := 0; i < 64; i++ {
			sum += row[i] * h1[i]
		}
		if sum > 0 {
			h2[o] = sum
		}
	}
	logits := make([]float32, 10)
	for o := 0; o < 10; o++ {
		sum := d.b3[o]
		row := d.w3[o*16 : o*16+16]
		for i := 0; i < 16; i++ {
			sum += row[i] * h2[i]
		}
		logits[o] = sum
	}
	return softmax(logits)
}

// Forward classifies a 28x28 image and returns the first-convolution
// activation maps (26x26x32, row-major) for the visualization.
func (c *Conv) Forward(img []float32) ([]float32, []float32) {
	probs, a1, _ := c.ForwardDetailed(img)
	return probs, a1
}

// ForwardDetailed also returns the second-convolution maps (24x24x64,
// channel-major) for the deeper visualization.
func (c *Conv) ForwardDetailed(img []float32) ([]float32, []float32, []float32) {
	const (
		in    = 28
		mid   = 26
		out   = 24
		c1    = 32
		c2    = 64
		ks    = 3
		inC1  = 1
		inC2  = c1
		plane = mid * mid
	)

	a1 := make([]float32, mid*mid*c1)
	workers := runtime.GOMAXPROCS(0)
	if workers > c1 {
		workers = c1
	}
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(start int) {
			defer wg.Done()
			for co := start; co < c1; co += workers {
				base := co * ks * ks * inC1
				for y := 0; y < mid; y++ {
					for x := 0; x < mid; x++ {
						sum := c.b1[co]
						k := base
						for ky := 0; ky < ks; ky++ {
							for kx := 0; kx < ks; kx++ {
								idx := (y+ky)*in + (x + kx)
								sum += img[idx] * c.w1[k]
								k++
							}
						}
						if sum > 0 {
							a1[(y*mid+x)*c1+co] = sum
						}
					}
				}
			}
		}(w)
	}
	wg.Wait()

	a2 := make([]float32, out*out*c2)
	workers = runtime.GOMAXPROCS(0)
	if workers > c2 {
		workers = c2
	}
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(start int) {
			defer wg.Done()
			for co := start; co < c2; co += workers {
				base := co * ks * ks * inC2
				outBase := co * out * out
				for y := 0; y < out; y++ {
					for x := 0; x < out; x++ {
						sum := c.b2[co]
						k := base
						for ky := 0; ky < ks; ky++ {
							for kx := 0; kx < ks; kx++ {
								a1Idx := ((y+ky)*mid + (x + kx)) * c1
								for ci := 0; ci < c1; ci++ {
									sum += a1[a1Idx+ci] * c.w2[k+ci]
								}
								k += c1
							}
						}
						if sum > 0 {
							a2[outBase+y*out+x] = sum
						}
					}
				}
			}
		}(w)
	}
	wg.Wait()

	// Keras Flatten on channels_last produces [y][x][channel], while the conv
	// kernels above write one contiguous plane per channel.
	flat := make([]float32, out*out*c2)
	for co := 0; co < c2; co++ {
		planeBase := co * out * out
		for p := 0; p < out*out; p++ {
			flat[p*c2+co] = a2[planeBase+p]
		}
	}

	logits := make([]float32, 10)
	for o := 0; o < 10; o++ {
		sum := c.bd[o]
		row := c.wd[o*36864 : o*36864+36864]
		for i := 0; i < 36864; i++ {
			sum += row[i] * flat[i]
		}
		logits[o] = sum
	}
	return softmax(logits), a1, a2
}

// Softmax is exported for the time-series classifier-free models.
func softmax(logits []float32) []float32 {
	max := logits[0]
	for _, v := range logits[1:] {
		if v > max {
			max = v
		}
	}
	var sum float64
	out := make([]float32, len(logits))
	for i, v := range logits {
		e := math.Exp(float64(v - max))
		out[i] = float32(e)
		sum += e
	}
	for i := range out {
		out[i] = float32(float64(out[i]) / sum)
	}
	return out
}

// Argmax returns the most likely class.
func Argmax(p []float32) int {
	best := 0
	for i, v := range p {
		if v > p[best] {
			best = i
		}
	}
	return best
}

// Confidence is the probability assigned to the winning class.
func Confidence(p []float32) float32 { return p[Argmax(p)] }

// Describe returns a human summary of the loaded engine.
func (e *Engine) Describe() string {
	return fmt.Sprintf("dense %d params, conv %d params", e.Dense.Params(), e.Conv.Params())
}
