// Command seriessmoke exercises the time-series engine outside HTTP.
package main

import (
	"fmt"
	"os"

	"tamlabs/internal/series"
)

func main() {
	cat, err := series.Load(os.DirFS("assets/series"), ".")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	eng := series.NewEngine(cat)
	for _, ds := range cat.Sets {
		fmt.Printf("== %s (%d puntos, W=%d, H=%d)\n", ds.ID, ds.Points, ds.Window, ds.Horizon)
		origin := ds.Split + 40
		f, err := eng.ForecastAt(ds, origin, ds.Horizon)
		if err != nil {
			fmt.Println("forecast:", err)
			continue
		}
		for _, m := range f.Models {
			fmt.Printf("  %-22s %v\n", m.Name, round(m.Pred[:3]))
		}
		bt := eng.Backtest(ds, ds.Horizon)
		fmt.Printf("  backtest: %d origins, %.1f ms\n", bt.Origins, bt.Millis)
		for _, s := range bt.Models {
			fmt.Printf("    %-22s MAE %7.3f  RMSE %7.3f  skill %5.1f%%\n", s.Name, s.MAE, s.RMSE, s.Skill*100)
		}
	}
}

func round(v []float64) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(int(x*1000)) / 1000
	}
	return out
}
