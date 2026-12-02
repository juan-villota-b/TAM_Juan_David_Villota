package mnist

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
)

const (
	gridColumns = 8
	cellPixels  = 48
	gapPixels   = 4
)

// FiltersPNG tiles the 32 kernels of the first convolution, nearest-neighbour
// upscaled and stretched to full contrast, exactly like the Python original.
func FiltersPNG(c *Conv) ([]byte, error) {
	const (
		channels = 32
		kernel   = 3
	)
	tiles := make([][]float32, channels)
	for co := 0; co < channels; co++ {
		tile := make([]float32, kernel*kernel)
		for i := 0; i < kernel*kernel; i++ {
			tile[i] = c.w1[co*kernel*kernel+i]
		}
		tiles[co] = tile
	}
	return gridPNG(tiles, kernel, kernel, false)
}

// MapsPNG tiles the 32 activation maps of the first convolution.
func MapsPNG(maps []float32, side, channels int) ([]byte, error) {
	tiles := make([][]float32, channels)
	for co := 0; co < channels; co++ {
		tile := make([]float32, side*side)
		for p := 0; p < side*side; p++ {
			tile[p] = maps[p*channels+co]
		}
		tiles[co] = tile
	}
	return gridPNG(tiles, side, side, true)
}

func gridPNG(tiles [][]float32, tw, th int, bilinear bool) ([]byte, error) {
	rows := (len(tiles) + gridColumns - 1) / gridColumns
	width := gridColumns*cellPixels + (gridColumns+1)*gapPixels
	height := rows*cellPixels + (rows+1)*gapPixels
	img := image.NewGray(image.Rect(0, 0, width, height))

	for index, tile := range tiles {
		scaled := stretch(tile)
		row, col := index/gridColumns, index%gridColumns
		ox := gapPixels + col*(cellPixels+gapPixels)
		oy := gapPixels + row*(cellPixels+gapPixels)
		for y := 0; y < cellPixels; y++ {
			for x := 0; x < cellPixels; x++ {
				var value uint8
				if bilinear {
					value = sampleBilinear(scaled, tw, th, x, y)
				} else {
					value = sampleNearest(scaled, tw, th, x, y)
				}
				img.SetGray(ox+x, oy+y, color.Gray{Y: value})
			}
		}
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func stretch(tile []float32) []uint8 {
	low, high := float32(math.Inf(1)), float32(math.Inf(-1))
	for _, v := range tile {
		if v < low {
			low = v
		}
		if v > high {
			high = v
		}
	}
	out := make([]uint8, len(tile))
	if high <= low {
		return out
	}
	for i, v := range tile {
		out[i] = uint8(math.Round(float64((v - low) / (high - low) * 255)))
	}
	return out
}

func sampleNearest(src []uint8, sw, sh int, x, y int) uint8 {
	sx := x * sw / cellPixels
	sy := y * sh / cellPixels
	return src[sy*sw+sx]
}

func sampleBilinear(src []uint8, sw, sh int, x, y int) uint8 {
	// Match PIL's resize mapping: (x + 0.5) * scale - 0.5 with clamping.
	fx := (float64(x)+0.5)*float64(sw)/float64(cellPixels) - 0.5
	fy := (float64(y)+0.5)*float64(sh)/float64(cellPixels) - 0.5
	x0, y0 := int(math.Floor(fx)), int(math.Floor(fy))
	tx, ty := fx-float64(x0), fy-float64(y0)
	at := func(px, py int) float64 {
		if px < 0 {
			px = 0
		}
		if py < 0 {
			py = 0
		}
		if px >= sw {
			px = sw - 1
		}
		if py >= sh {
			py = sh - 1
		}
		return float64(src[py*sw+px])
	}
	v := at(x0, y0)*(1-tx)*(1-ty) + at(x0+1, y0)*tx*(1-ty) +
		at(x0, y0+1)*(1-tx)*ty + at(x0+1, y0+1)*tx*ty
	return uint8(math.Round(v))
}
