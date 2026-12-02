// Command validate checks the Go reimplementation against TensorFlow references.
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"tamlabs/internal/mnist"
)

type refCase struct {
	Index int       `json:"index"`
	Label int       `json:"label"`
	Dense []float32 `json:"dense"`
	Conv  []float32 `json:"conv"`
}

type refFile struct {
	Accuracy map[string]float64 `json:"accuracy"`
	Cases    []refCase          `json:"cases"`
}

type preprocCase struct {
	File  string               `json:"file"`
	Kind  string               `json:"kind"`
	Label int                  `json:"label"`
	Probs map[string][]float32 `json:"probs"`
}

func main() {
	assets := flag.String("assets", "src/assets", "asset directory")
	ref := flag.String("ref", "ref", "reference directory")
	limit := flag.Int("limit", 2000, "images to score for accuracy")
	flag.Parse()

	denseBlob, err := os.ReadFile(filepath.Join(*assets, "mnist", "dense.tamw"))
	must(err)
	convBlob, err := os.ReadFile(filepath.Join(*assets, "mnist", "conv.tamw"))
	must(err)
	dense, err := mnist.LoadDense(denseBlob)
	must(err)
	conv, err := mnist.LoadConv(convBlob)
	must(err)

	var reference refFile
	data, err := os.ReadFile(filepath.Join(*ref, "mnist_ref.json"))
	must(err)
	must(json.Unmarshal(data, &reference))

	images, err := os.ReadFile(filepath.Join(*ref, "test_images.bin"))
	must(err)
	labels, err := os.ReadFile(filepath.Join(*ref, "test_labels.bin"))
	must(err)

	n := min(*limit, len(labels))
	fmt.Printf("== accuracy on %d images (TF: dense %.4f, conv %.4f)\n",
		n, reference.Accuracy["dense"], reference.Accuracy["conv"])
	hitDense, hitConv := 0, 0
	for i := 0; i < n; i++ {
		raw := images[i*784 : (i+1)*784]
		img := make([]uint8, 784)
		for j, v := range raw {
			img[j] = v
		}
		in := mnist.ToFloats(img)
		if mnist.Argmax(dense.Forward(in)) == int(labels[i]) {
			hitDense++
		}
		p, _ := conv.Forward(in)
		if mnist.Argmax(p) == int(labels[i]) {
			hitConv++
		}
	}
	fmt.Printf("go dense %.4f  go conv %.4f\n\n", float64(hitDense)/float64(n), float64(hitConv)/float64(n))

	fmt.Println("== probabilities on reference cases (max abs diff vs TF)")
	inputs, err := os.ReadFile(filepath.Join(*ref, "cases_input.bin"))
	must(err)
	worstDense, worstConv := 0.0, 0.0
	for i, c := range reference.Cases {
		img := inputs[i*784 : (i+1)*784]
		in := mnist.ToFloats(img)
		pd := dense.Forward(in)
		pc, _ := conv.Forward(in)
		for k := 0; k < 10; k++ {
			worstDense = math.Max(worstDense, math.Abs(float64(pd[k]-c.Dense[k])))
			worstConv = math.Max(worstConv, math.Abs(float64(pc[k]-c.Conv[k])))
		}
	}
	fmt.Printf("dense %.2e   conv %.2e\n\n", worstDense, worstConv)

	fmt.Println("== preprocessing parity on synthetic cases")
	casesData, err := os.ReadFile(filepath.Join(*ref, "preproc", "cases.json"))
	must(err)
	var cases []preprocCase
	must(json.Unmarshal(casesData, &cases))
	expected, err := os.ReadFile(filepath.Join(*ref, "preproc", "expected.bin"))
	must(err)
	if len(expected) != len(cases)*784 {
		fmt.Printf("expected.bin has %d bytes, want %d\n", len(expected), len(cases)*784)
		os.Exit(1)
	}

	worstMAE, exactTotal, modelMismatch := 0.0, 0, 0
	for i, c := range cases {
		raw, err := os.ReadFile(filepath.Join(*ref, "preproc", "cases", c.File))
		if err != nil {
			fmt.Println("missing", c.File)
			os.Exit(1)
		}
		img, err := mnist.Decode(raw)
		must(err)
		got, err := mnist.Preprocess(img)
		must(err)
		want := expected[i*784 : (i+1)*784]
		var abs float64
		same := 0
		for j := 0; j < 784; j++ {
			d := math.Abs(float64(got[j]) - float64(want[j]))
			abs += d
			if d == 0 {
				same++
			}
		}
		mae := abs / 784
		if mae > worstMAE {
			worstMAE = mae
		}
		if mae > 3 {
			fmt.Printf("  mae %6.2f  %s\n", mae, c.File)
		}
		if same == 784 {
			exactTotal++
		}
		pd := dense.Forward(mnist.ToFloats(got))
		pc, _ := conv.Forward(mnist.ToFloats(got))
		if mnist.Argmax(pd) != mnist.Argmax(c.Probs["dense"]) || mnist.Argmax(pc) != mnist.Argmax(c.Probs["conv"]) {
			modelMismatch++
			fmt.Printf("  mismatch %-22s kind=%-5s want %d/%d got %d/%d\n", c.File, c.Kind,
				mnist.Argmax(c.Probs["dense"]), mnist.Argmax(c.Probs["conv"]),
				mnist.Argmax(pd), mnist.Argmax(pc))
		}
	}
	fmt.Printf("cases %d · exact %d · worst MAE %.4f/255 · argmax mismatches %d\n",
		len(cases), exactTotal, worstMAE, modelMismatch)
}

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

var _ = binary.LittleEndian
