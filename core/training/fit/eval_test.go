package fit_test

import (
	"math"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/fit"
	"github.com/siherrmann/modelrunner/core/training/optim"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestEvaluateEach(t *testing.T) {
	m := build(t, 1, false)
	t.Run("examples without trained tokens score nothing and do not count", func(t *testing.T) {
		ds := seqs(3, 2, 6, m.Spec.Vocab)
		masked := data.Example{Tokens: []int32{1, 2, 3}, Weights: []float32{0, 0, 0}}
		want, err := fit.Evaluate(m, ds, 0)
		require.NoError(t, err)
		each, got, err := fit.EvaluateEach(m, []data.Example{ds[0], masked, ds[1]}, 0)
		require.NoError(t, err)
		assert.Equal(t, want, got)
		require.Len(t, each, 3)
		assert.Zero(t, each[1])
	})
	t.Run("scores the end of an example that is too long", func(t *testing.T) {
		long := seqs(4, 1, 12, m.Spec.Vocab)[0]
		end := data.Example{Tokens: long.Tokens[7:], Weights: long.Weights[7:]}
		want, err := fit.Evaluate(m, []data.Example{end}, 0)
		require.NoError(t, err)
		got, err := fit.Evaluate(m, []data.Example{long}, 5)
		require.NoError(t, err)
		assert.Equal(t, want, got)
	})
	t.Run("refuses a set without trained tokens", func(t *testing.T) {
		_, _, err := fit.EvaluateEach(m, nil, 0)
		assert.ErrorContains(t, err, "no trained tokens")
	})
	t.Run("refuses a token outside the vocabulary", func(t *testing.T) {
		_, _, err := fit.EvaluateEach(m, []data.Example{{Tokens: []int32{1, 99}, Weights: []float32{1, 1}}}, 0)
		assert.Error(t, err)
	})
	t.Run("reports a graph without a loss", func(t *testing.T) {
		broken := *m
		broken.Graph = &autograd.Graph{}
		_, _, err := fit.EvaluateEach(&broken, seqs(3, 1, 6, m.Spec.Vocab), 0)
		assert.ErrorContains(t, err, "unknown target")
	})
}

func TestGreedy(t *testing.T) {
	m := build(t, 1, false)
	prompt := []int32{3, 1, 4}
	t.Run("takes the most probable token every time", func(t *testing.T) {
		all := make([]int32, m.Spec.Vocab)
		for i := range all {
			all[i] = int32(i)
		}
		out, err := fit.Greedy(m, prompt, 4, nil)
		require.NoError(t, err)
		require.Len(t, out, 4)
		seq := append([]int32(nil), prompt...)
		for i, tok := range out {
			p, err := fit.NextTokenProbs(m, seq, all)
			require.NoError(t, err)
			for id, v := range p {
				assert.LessOrEqual(t, v, p[tok], "step %d: token %d beats %d", i, id, tok)
			}
			seq = append(seq, tok)
		}
	})
	t.Run("ends with the stop token", func(t *testing.T) {
		free, err := fit.Greedy(m, prompt, 4, nil)
		require.NoError(t, err)
		out, err := fit.Greedy(m, prompt, 4, map[int32]bool{free[0]: true})
		require.NoError(t, err)
		assert.Equal(t, free[:1], out)
	})
	t.Run("reports a graph without logits", func(t *testing.T) {
		broken := *m
		broken.Graph = &autograd.Graph{}
		_, err := fit.Greedy(&broken, prompt, 1, nil)
		assert.ErrorContains(t, err, "unknown target")
	})
}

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
	pm := build(t, 1, false)
	all := make([]int32, pm.Spec.Vocab)
	for i := range all {
		all[i] = int32(i)
	}
	full, err := fit.NextTokenProbs(pm, prompt, all)
	require.NoError(t, err)

	t.Run("over the whole vocabulary they are what the loss measures", func(t *testing.T) {
		for _, id := range []int32{0, 7, 19} {
			ex := data.Example{Tokens: append(append([]int32(nil), prompt...), id), Weights: []float32{0, 0, 0, 0, 0, 1}}
			r, err := fit.Evaluate(pm, []data.Example{ex}, 0)
			require.NoError(t, err)
			assert.InDelta(t, r.Loss, -math.Log(full[id]), 1e-4, "token %d", id)
		}
	})
	t.Run("candidates share the probability in the ratio of the whole vocabulary", func(t *testing.T) {
		p, err := fit.NextTokenProbs(pm, prompt, []int32{7, 2, 11})
		require.NoError(t, err)
		sum := full[7] + full[2] + full[11]
		assert.InDeltaSlice(t, []float64{full[7] / sum, full[2] / sum, full[11] / sum}, p, 1e-9)
	})
	t.Run("refuses an empty prompt or no candidates", func(t *testing.T) {
		_, err := fit.NextTokenProbs(pm, nil, all)
		assert.ErrorContains(t, err, "needs a prompt and candidates")
		_, err = fit.NextTokenProbs(pm, prompt, nil)
		assert.ErrorContains(t, err, "needs a prompt and candidates")
	})
	t.Run("refuses a candidate outside the vocabulary", func(t *testing.T) {
		for _, id := range []int32{-1, 20} {
			_, err := fit.NextTokenProbs(pm, prompt, []int32{1, id})
			assert.ErrorContains(t, err, "outside the vocabulary of 20")
		}
	})
	t.Run("reports a graph without logits", func(t *testing.T) {
		broken := *pm
		broken.Graph = &autograd.Graph{}
		_, err := fit.NextTokenProbs(&broken, prompt, all)
		assert.ErrorContains(t, err, "unknown target")
	})
}
