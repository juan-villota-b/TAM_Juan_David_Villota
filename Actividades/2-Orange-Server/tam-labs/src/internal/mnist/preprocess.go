package mnist

import (
	"bytes"
	"errors"
	xdraw "golang.org/x/image/draw"
	"image"
	"image/color"
	"image/draw"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"sort"

	_ "golang.org/x/image/bmp"
	_ "golang.org/x/image/webp"
)

// ErrEmpty means the image had no detectable glyph after thresholding.
var ErrEmpty = errors.New("no se detectó ningún trazo en la imagen")

// ErrTiny means the detected glyph is too small to classify.
var ErrTiny = errors.New("el trazo detectado es demasiado pequeño para clasificarlo")

const (
	canvasSize = 28
	digitBox   = 20
)

// Decode turns any supported image into a white-backed RGBA image at origin 0,0.
// Anything larger than 400 px is scaled down first: a digit needs no more
// resolution, and the smaller buffer cuts preprocessing from ~110 ms to ~40 ms
// on the A55 while keeping peak memory low.
func Decode(data []byte) (image.Image, error) {
	src, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	b := src.Bounds()
	if b.Dx() < 2 || b.Dy() < 2 {
		return nil, errors.New("la imagen es demasiado pequeña")
	}

	const maxSide = 400
	if b.Dx() > maxSide || b.Dy() > maxSide {
		scale := math.Min(float64(maxSide)/float64(b.Dx()), float64(maxSide)/float64(b.Dy()))
		tw := max(1, int(math.Round(float64(b.Dx())*scale)))
		th := max(1, int(math.Round(float64(b.Dy())*scale)))
		small := image.NewRGBA(image.Rect(0, 0, tw, th))
		draw.Draw(small, small.Bounds(), &image.Uniform{C: color.White}, image.Point{}, draw.Src)
		xdraw.ApproxBiLinear.Scale(small, small.Bounds(), src, b, xdraw.Over, nil)
		return small, nil
	}

	dst := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(dst, dst.Bounds(), &image.Uniform{C: color.White}, image.Point{}, draw.Src)
	draw.Draw(dst, dst.Bounds(), src, b.Min, draw.Over)
	return dst, nil
}

// Preprocess reproduces the Python pipeline: grayscale, optional inversion,
// Otsu threshold, largest component, 20x20 fit, center of mass, 28x28 canvas.
func Preprocess(img image.Image) ([]uint8, error) {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	gray := make([]uint8, w*h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			gray[y*w+x] = color.GrayModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.Gray).Y
		}
	}

	if lightBorder(gray, w, h) {
		for i := range gray {
			gray[i] = 255 - gray[i]
		}
	}

	threshold := otsu(gray)
	binary := make([]bool, len(gray))
	for i, v := range gray {
		binary[i] = int(v) > threshold
	}
	binary = largestComponent(binary, w, h)

	minX, minY, maxX, maxY := w, h, -1, -1
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if binary[y*w+x] {
				if x < minX {
					minX = x
				}
				if x > maxX {
					maxX = x
				}
				if y < minY {
					minY = y
				}
				if y > maxY {
					maxY = y
				}
			}
		}
	}
	if maxX < 0 {
		return nil, ErrEmpty
	}
	gw, gh := maxX-minX+1, maxY-minY+1
	if gw < 2 || gh < 2 {
		return nil, ErrTiny
	}

	crop := make([]uint8, gw*gh)
	for y := 0; y < gh; y++ {
		for x := 0; x < gw; x++ {
			if binary[(minY+y)*w+minX+x] {
				crop[y*gw+x] = 255
			}
		}
	}

	newW, newH := digitBox, digitBox
	if gh >= gw {
		newW = max(1, int(math.Round(float64(gw)*(digitBox/float64(gh)))))
	} else {
		newH = max(1, int(math.Round(float64(gh)*(digitBox/float64(gw)))))
	}
	scaled := resizeArea(crop, gw, gh, newW, newH)

	out := make([]uint8, canvasSize*canvasSize)
	top := (canvasSize - newH) / 2
	left := (canvasSize - newW) / 2
	for y := 0; y < newH; y++ {
		copy(out[(top+y)*canvasSize+left:(top+y)*canvasSize+left+newW], scaled[y*newW:(y+1)*newW])
	}

	return centerOfMass(out), nil
}

func lightBorder(gray []uint8, w, h int) bool {
	n := 2*w + 2*h - 4
	border := make([]uint8, 0, n)
	border = append(border, gray[0:w]...)
	border = append(border, gray[(h-1)*w:h*w]...)
	for y := 1; y < h-1; y++ {
		border = append(border, gray[y*w], gray[y*w+w-1])
	}
	sort.Slice(border, func(i, j int) bool { return border[i] < border[j] })
	median := float64(border[len(border)/2])
	if len(border)%2 == 0 {
		median = (float64(border[len(border)/2-1]) + float64(border[len(border)/2])) / 2
	}
	return median > 127
}

// otsu returns the threshold that maximizes between-class variance.
// The binary decision uses "greater than", matching cv2.THRESH_BINARY.
func otsu(gray []uint8) int {
	var hist [256]int
	for _, v := range gray {
		hist[v]++
	}
	total := len(gray)
	var sum float64
	for i := 0; i < 256; i++ {
		sum += float64(i) * float64(hist[i])
	}
	var sumB, wB float64
	best, threshold := -1.0, 0
	for t := 0; t < 256; t++ {
		wB += float64(hist[t])
		if wB == 0 {
			continue
		}
		wF := float64(total) - wB
		if wF == 0 {
			break
		}
		sumB += float64(t) * float64(hist[t])
		mB := sumB / wB
		mF := (sum - sumB) / wF
		between := wB * wF * (mB - mF) * (mB - mF)
		if between > best {
			best = between
			threshold = t
		}
	}
	return threshold
}

// largestComponent keeps the biggest 8-connected blob.
func largestComponent(mask []bool, w, h int) []bool {
	labels := make([]int32, len(mask))
	for i := range labels {
		labels[i] = -1
	}
	stack := make([]int, 0, 1024)
	bestLabel, bestArea, next := int32(-1), 0, int32(0)
	for start := range mask {
		if !mask[start] || labels[start] >= 0 {
			continue
		}
		label := next
		next++
		area := 0
		labels[start] = label
		stack = append(stack[:0], start)
		for len(stack) > 0 {
			idx := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			area++
			x, y := idx%w, idx/w
			for dy := -1; dy <= 1; dy++ {
				for dx := -1; dx <= 1; dx++ {
					if dx == 0 && dy == 0 {
						continue
					}
					nx, ny := x+dx, y+dy
					if nx < 0 || ny < 0 || nx >= w || ny >= h {
						continue
					}
					ni := ny*w + nx
					if mask[ni] && labels[ni] < 0 {
						labels[ni] = label
						stack = append(stack, ni)
					}
				}
			}
		}
		if area > bestArea {
			bestArea, bestLabel = area, label
		}
	}
	if bestLabel < 0 {
		return mask
	}
	out := make([]bool, len(mask))
	for i, label := range labels {
		out[i] = label == bestLabel
	}
	return out
}

// resizeArea downsamples with box averaging and upsamples with nearest
// neighbour, mirroring the intent of cv2.INTER_AREA for this pipeline.
func resizeArea(src []uint8, sw, sh, dw, dh int) []uint8 {
	dst := make([]uint8, dw*dh)
	scaleX := float64(sw) / float64(dw)
	scaleY := float64(sh) / float64(dh)
	for y := 0; y < dh; y++ {
		y0 := float64(y) * scaleY
		y1 := y0 + scaleY
		for x := 0; x < dw; x++ {
			x0 := float64(x) * scaleX
			x1 := x0 + scaleX
			var sum, weight float64
			for sy := int(math.Floor(y0)); sy < int(math.Ceil(y1)); sy++ {
				if sy < 0 || sy >= sh {
					continue
				}
				fy := math.Min(y1, float64(sy+1)) - math.Max(y0, float64(sy))
				if fy <= 0 {
					continue
				}
				for sx := int(math.Floor(x0)); sx < int(math.Ceil(x1)); sx++ {
					if sx < 0 || sx >= sw {
						continue
					}
					fx := math.Min(x1, float64(sx+1)) - math.Max(x0, float64(sx))
					if fx <= 0 {
						continue
					}
					sum += float64(src[sy*sw+sx]) * fx * fy
					weight += fx * fy
				}
			}
			if weight > 0 {
				dst[y*dw+x] = uint8(math.Round(sum / weight))
			}
		}
	}
	return dst
}

// centerOfMass shifts the glyph so its center of mass sits at the canvas center.
func centerOfMass(canvas []uint8) []uint8 {
	var sum, sy, sx float64
	for y := 0; y < canvasSize; y++ {
		for x := 0; x < canvasSize; x++ {
			v := float64(canvas[y*canvasSize+x])
			if v == 0 {
				continue
			}
			sum += v
			sy += v * float64(y)
			sx += v * float64(x)
		}
	}
	if sum == 0 {
		return canvas
	}
	cy, cx := sy/sum, sx/sum
	dy := int(math.RoundToEven(canvasSize/2 - cy))
	dx := int(math.RoundToEven(canvasSize/2 - cx))
	if dy == 0 && dx == 0 {
		return canvas
	}
	out := make([]uint8, len(canvas))
	for y := 0; y < canvasSize; y++ {
		ny := y + dy
		if ny < 0 || ny >= canvasSize {
			continue
		}
		for x := 0; x < canvasSize; x++ {
			nx := x + dx
			if nx < 0 || nx >= canvasSize {
				continue
			}
			out[ny*canvasSize+nx] = canvas[y*canvasSize+x]
		}
	}
	return out
}

// ToFloats scales a 28x28 uint8 image into the [0,1] input both models expect.
func ToFloats(img []uint8) []float32 {
	out := make([]float32, len(img))
	for i, v := range img {
		out[i] = float32(v) / 255
	}
	return out
}
