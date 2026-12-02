package regression

import (
	"math"
	"testing"
)

func TestLineClosedFormAndMLP(t *testing.T) {
	result := Train(Request{
		Kind: "line", M: 2, B: 1, Noise: 0, Points: 200,
		TrainSplit: 0.7, SplitMode: "interpolate", LR: 0.01, Epochs: 300, Seed: 7,
	})
	if result.Closed.MSE > 1e-12 {
		t.Fatalf("closed line should be exact: MSE %.12f", result.Closed.MSE)
	}
	if result.MLP.MSE >= 1 {
		t.Fatalf("MLP should fit the line when interpolating: MSE %.4f", result.MLP.MSE)
	}
	if len(result.Loss) == 0 || result.Loss[len(result.Loss)-1] >= result.Loss[0] {
		t.Fatalf("loss should decrease: first %.6f last %.6f", result.Loss[0], result.Loss[len(result.Loss)-1])
	}
	if len(result.TrueX) != grid || len(result.MLP.Y) != grid {
		t.Fatalf("grid lengths: %d %d", len(result.TrueX), len(result.MLP.Y))
	}
}

func TestLineExtrapolationHurtsTheMLP(t *testing.T) {
	result := Train(Request{
		Kind: "line", M: 2, B: 1, Noise: 0, Points: 200,
		TrainSplit: 0.7, SplitMode: "extrapolate", LR: 0.01, Epochs: 300, Seed: 7,
	})
	if result.Closed.MSE > 1e-12 {
		t.Fatalf("closed line should extrapolate exactly: MSE %.12f", result.Closed.MSE)
	}
	if result.MLP.MSE <= 0.5 {
		t.Fatalf("a tanh MLP should not extrapolate a line: MSE %.4f", result.MLP.MSE)
	}
}

func TestCosineHarmonicIsExact(t *testing.T) {
	result := Train(Request{
		Kind: "cosine", Amp: 1.5, Freq: 1.2, Phase: 0.4, Offset: 2,
		Noise: 0, Points: 240, TrainSplit: 0.7, SplitMode: "interpolate",
		LR: 0.01, Epochs: 300, Seed: 11,
	})
	if result.Closed.MSE > 1e-5 {
		t.Fatalf("harmonic with the true frequency should be exact: MSE %.12f", result.Closed.MSE)
	}
	if math.IsNaN(result.MLP.MSE) || math.IsInf(result.MLP.MSE, 0) {
		t.Fatalf("MLP produced an invalid MSE: %v", result.MLP.MSE)
	}
	if result.MLP.MSE > result.Closed.MSE+2 {
		t.Fatalf("MLP is unexpectedly far: closed %.4f MLP %.4f", result.Closed.MSE, result.MLP.MSE)
	}
}

func TestSanitizeKeepsTrainingBounded(t *testing.T) {
	result := Train(Request{Kind: "nonsense", Points: 1, Epochs: 1, LR: -1, TrainSplit: 2})
	if result.Kind != "line" {
		t.Fatalf("kind: %q", result.Kind)
	}
	if len(result.TrainX) < minPoints {
		t.Fatalf("points not clamped: %d", len(result.TrainX))
	}
	if result.Epochs < minEpochs || result.Epochs > maxEpochs {
		t.Fatalf("epochs not clamped: %d", result.Epochs)
	}
	if result.LR <= 0 {
		t.Fatalf("learning rate not clamped: %v", result.LR)
	}
}
