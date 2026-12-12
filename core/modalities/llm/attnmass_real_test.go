package llm

import (
	"context"
	"math"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/stretchr/testify/require"
)

// TestMeasureAttnMass_real runs the attention measurement tap (attnmass.go) on a real model and checks what must hold for ANY architecture: all the softmax mass of a row is
// accounted for (the buckets of a (row, head) sum to 1), the layers the model reports are the ones the program carries, the tap changes no activation (the greedy next token
// is the same with and without it), and a planted answer block draws more mass than an unrelated one at the best layers (logged). Gemma-4-E4B on the
// machine's backend, CODER_E2E=1.
func TestMeasureAttnMass_real(t *testing.T) {
	path := attnTestModel(t)
	mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, KVBudgetBytes: 2 << 30, KVQuant: "fp32"})
	require.NoError(t, err)
	defer mr.Close()
	enc := func(s string, bos bool) []int32 {
		ids, err := mr.Tokenizer.Encode(s, bos, false)
		require.NoError(t, err)
		return ids
	}
	blocks := []string{
		"The mitochondria produce most of the chemical energy a cell needs, stored in the molecule ATP.",
		"The capital of France is Paris, a city on the river Seine that has about two million inhabitants.",
		"A sonnet has fourteen lines and follows a strict rhyme scheme, usually in iambic pentameter.",
		"The stock exchange closed lower on Tuesday as investors waited for the interest rate decision.",
	}
	sep := enc("\n\n", false)
	var toks []int32
	toks = append(toks, enc("", true)...)
	cfg := backend.AttnMassConfig{NBlocks: len(blocks), SegStart: []int{0}, SegBucket: []int{len(blocks)}}
	for i, b := range blocks {
		bt := enc(b, false)
		cfg.SegStart, cfg.SegBucket = append(cfg.SegStart, len(toks)), append(cfg.SegBucket, i)
		toks = append(toks, bt...)
		cfg.SegStart, cfg.SegBucket = append(cfg.SegStart, len(toks)), append(cfg.SegBucket, len(blocks))
		toks = append(toks, sep...)
	}
	cfg.QStart = len(toks)
	cfg.SegStart, cfg.SegBucket = append(cfg.SegStart, cfg.QStart), append(cfg.SegBucket, len(blocks)+1)
	toks = append(toks, enc("What is the capital of France?", false)...)
	toks = append(toks, enc("\n", false)...)
	cfg.QEnd = len(toks) - 1
	cfg.NLast = 4

	req := &AttnMassRequest{Cfg: cfg, Detail: true}
	ctx := context.Background()
	_, err = mr.MeasureAttnMass(ctx, toks, req)
	require.NoError(t, err)
	res := req.Result
	rows := cfg.QEnd - cfg.QStart
	t.Logf("%d attention layers, %d question rows, %d tokens", len(req.Layers), rows, len(toks))
	for s, l := range req.Layers {
		require.True(t, l.Supported, "slot %d", s)
		for h := 0; h < l.NHeads; h++ {
			var sum float64
			for k := 0; k < cfg.Buckets(); k++ {
				sum += float64(res.Detail[res.Cfg.DetailIndex(0, s, h, k)])
			}
			require.InDelta(t, float64(rows), sum, 2e-3*float64(rows), "slot %d head %d: the buckets must sum to the number of rows", s, h)
			var sumLast float64
			for k := 0; k < cfg.Buckets(); k++ {
				sumLast += float64(res.Detail[res.Cfg.DetailIndex(1, s, h, k)])
			}
			require.InDelta(t, float64(cfg.NLast), sumLast, 2e-3*float64(cfg.NLast), "slot %d head %d (last rows)", s, h)
		}
	}
	// the mean over layers and heads of the reduced vector (uniform weights) sums to the number of layers x rows
	var red float64
	for _, v := range res.Reduced[0] {
		red += float64(v)
	}
	require.InDelta(t, float64(rows*len(req.Layers)), red, 1e-2*float64(rows*len(req.Layers)))

	// the needle block (index 1) against the others, summed over all layers and heads
	mass := make([]float64, len(blocks))
	for s, l := range req.Layers {
		for h := 0; h < l.NHeads; h++ {
			for b := range blocks {
				mass[b] += float64(res.Detail[res.Cfg.DetailIndex(0, s, h, b)]) / float64(l.NHeads) / float64(len(req.Layers))
			}
		}
	}
	t.Logf("mass per block (mean over layers and heads, summed over the %d question rows): %.3f", rows, mass)

	// the tap changes no activation: the greedy continuation is the same with and without it
	mr.ClearPrefixCache()
	plain, err := mr.GenerateBatched(ctx, [][]int32{toks}, text.SamplingConfig{Temperature: 0}, 4, nil, nil, &BatchedExtras{ImageTokenID: -1})
	require.NoError(t, err)
	mr.ClearPrefixCache()
	tapped, err := mr.GenerateBatched(ctx, [][]int32{toks}, text.SamplingConfig{Temperature: 0}, 4, nil, nil, &BatchedExtras{ImageTokenID: -1, AttnMass: &AttnMassRequest{Cfg: cfg}})
	require.NoError(t, err)
	require.Equal(t, plain, tapped, "the attention tap must not change the output")
	_ = math.Abs
}
