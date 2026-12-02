// Command validateseries compares the Go recurrent models with Keras references.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"

	"tamlabs/internal/series"
)

type refCase struct {
	Dataset string    `json:"dataset"`
	Kind    string    `json:"kind"`
	Window  []float64 `json:"window"`
	Pred    []float64 `json:"pred"`
}

func main() {
	assets := flag.String("assets", "assets/series", "series asset directory")
	ref := flag.String("ref", "../ref/series_ref.json", "reference JSON")
	flag.Parse()

	raw, err := os.ReadFile(*ref)
	must(err)
	var cases []refCase
	must(json.Unmarshal(raw, &cases))

	cat, err := series.Load(os.DirFS(*assets), ".")
	must(err)

	worst := 0.0
	for _, c := range cases {
		ds, ok := cat.Get(c.Dataset)
		if !ok {
			fmt.Println("missing dataset", c.Dataset)
			os.Exit(1)
		}
		model, ok := ds.Neural[c.Kind]
		if !ok {
			fmt.Println("missing model", c.Dataset, c.Kind)
			os.Exit(1)
		}
		got := model.Forecast(c.Window, ds.Horizon)
		if len(got) != len(c.Pred) {
			fmt.Printf("%s/%s: length %d, want %d\n", c.Dataset, c.Kind, len(got), len(c.Pred))
			os.Exit(1)
		}
		diff := 0.0
		for i := range got {
			diff = math.Max(diff, math.Abs(got[i]-c.Pred[i]))
		}
		worst = math.Max(worst, diff)
		fmt.Printf("%-12s %-5s max diff %.2e\n", c.Dataset, c.Kind, diff)
	}
	fmt.Printf("worst %.2e\n", worst)
}

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
