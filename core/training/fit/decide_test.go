package fit_test

import (
	"math"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/fit"
	"github.com/siherrmann/modelrunner/core/training/optim"
)

// NextTokenProbs is a softmax over the candidates only, and a model trained to answer a prompt with one candidate puts its mass there.
func TestNextTokenProbs(t *testing.T) {
	m := build(t, 1, true)
	prompt := []int32{3, 1, 4, 1, 5}
	cands := []int32{7, 8, 9}
	p, err := fit.NextTokenProbs(m, prompt, cands)
	if err != nil {
		t.Fatal(err)
	}
	sum := 0.0
	for _, v := range p {
		sum += v
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Fatalf("probabilities sum to %v", sum)
	}

	// teach: prompt -> 8
	ex := data.Example{Tokens: append(append([]int32(nil), prompt...), 8), Weights: []float32{0, 0, 0, 0, 0, 1}}
	tr := fit.New(m, nil, fit.Config{Schedule: optim.Constant(1e-2), BatchExamples: 1, Epochs: 60, ClipNorm: 1})
	runFit(t, tr, []data.Example{ex})
	after, err := fit.NextTokenProbs(m, prompt, cands)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("P(candidates) before %.3f, after %.3f", p, after)
	if after[1] < 0.9 || after[1] <= p[1] {
		t.Fatalf("training toward candidate 8 did not make it the decision: %v -> %v", p, after)
	}

	if _, err := fit.NextTokenProbs(m, prompt, []int32{int32(m.Spec.Vocab)}); err == nil {
		t.Fatal("a candidate outside the vocabulary must fail")
	}
}
