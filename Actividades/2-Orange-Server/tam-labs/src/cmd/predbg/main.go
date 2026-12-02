// Command predbg dumps one preprocessing case (input, python-expected, go) as PNGs.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"

	"tamlabs/internal/mnist"
)

type preprocCase struct {
	File string `json:"file"`
	Kind string `json:"kind"`
}

func main() {
	name := flag.String("case", "", "case file name")
	ref := flag.String("ref", "../ref", "reference directory")
	out := flag.String("out", "/tmp/opencode/tamlabs/debug", "output directory")
	flag.Parse()

	data, err := os.ReadFile(filepath.Join(*ref, "preproc", "cases.json"))
	must(err)
	var cases []preprocCase
	must(json.Unmarshal(data, &cases))
	expected, err := os.ReadFile(filepath.Join(*ref, "preproc", "expected.bin"))
	must(err)

	index := -1
	for i, c := range cases {
		if c.File == *name {
			index = i
		}
	}
	if index < 0 {
		fmt.Println("case not found")
		os.Exit(1)
	}

	raw, err := os.ReadFile(filepath.Join(*ref, "preproc", "cases", *name))
	must(err)
	img, err := mnist.Decode(raw)
	must(err)
	got, err := mnist.Preprocess(img)
	must(err)
	want := expected[index*784 : (index+1)*784]

	must(os.MkdirAll(*out, 0o755))
	writePNG(filepath.Join(*out, "input.png"), img)
	write28(filepath.Join(*out, "want.png"), want)
	write28(filepath.Join(*out, "got.png"), got)
	diff := make([]uint8, 784)
	for i := range diff {
		d := int(got[i]) - int(want[i])
		if d < 0 {
			d = -d
		}
		diff[i] = uint8(d)
	}
	write28(filepath.Join(*out, "diff.png"), diff)
	fmt.Printf("%s: wrote input/want/got/diff to %s\n", *name, *out)
}

func write28(path string, img []uint8) {
	rect := image.Rect(0, 0, 28, 28)
	rgba := image.NewRGBA(rect)
	for y := 0; y < 28; y++ {
		for x := 0; x < 28; x++ {
			v := img[y*28+x]
			rgba.Set(x, y, color.RGBA{v, v, v, 255})
		}
	}
	f, err := os.Create(path)
	must(err)
	defer f.Close()
	must(png.Encode(f, rgba))
}

func writePNG(path string, img image.Image) {
	f, err := os.Create(path)
	must(err)
	defer f.Close()
	must(png.Encode(f, img))
}

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
