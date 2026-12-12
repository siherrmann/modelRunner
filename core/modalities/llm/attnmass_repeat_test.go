package llm

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/stretchr/testify/require"
)

// The tests of this file are the regression tests of the sporadic "AttnMass: no question row was measured" / NaN mass (baseline/Speed-report.md, step 0): a measurement of an
// unchanged prompt must not depend on what the GPU did before, and the prompt shape (number of tiles, ragged last tile) must not matter. Gemma-4-E4B on the
// machine's backend, CODER_E2E=1.

// attnRepeatRunner opens the model of the repeat tests and a text to cut blocks from.
func attnRepeatRunner(t *testing.T) (*ModelRunner, []int32) {
	path := attnTestModel(t)
	mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, KVBudgetBytes: 2 << 30})
	require.NoError(t, err)
	t.Cleanup(func() { mr.Close() })
	ids, err := mr.Tokenizer.Encode(attnTestText(t), false, false)
	require.NoError(t, err)
	return mr, ids
}

// attnRepeatLayout lays nBlocks blocks of blockLen tokens (cut from ids at off) out behind BOS, followed by a question of qLen tokens and one decode-input token.
func attnRepeatLayout(t *testing.T, mr *ModelRunner, ids []int32, nBlocks, blockLen, qLen, off int) ([]int32, backend.AttnMassConfig) {
	require.GreaterOrEqual(t, len(ids), off+nBlocks*blockLen+qLen+1)
	toks, err := mr.Tokenizer.Encode("", true, false)
	require.NoError(t, err)
	cfg := backend.AttnMassConfig{NBlocks: nBlocks, SegStart: []int{0}, SegBucket: []int{nBlocks}}
	for i := 0; i < nBlocks; i++ {
		cfg.SegStart, cfg.SegBucket = append(cfg.SegStart, len(toks)), append(cfg.SegBucket, i)
		toks = append(toks, ids[off+i*blockLen:off+(i+1)*blockLen]...)
	}
	cfg.QStart = len(toks)
	cfg.SegStart, cfg.SegBucket = append(cfg.SegStart, cfg.QStart), append(cfg.SegBucket, nBlocks+1)
	toks = append(toks, ids[off+nBlocks*blockLen:off+nBlocks*blockLen+qLen+1]...)
	cfg.QEnd = len(toks) - 1
	cfg.NLast = 4
	return toks, cfg
}

// attnRepeatRequest is the request of one repetition: the whole detail tensor (every head measured).
func attnRepeatRequest(cfg backend.AttnMassConfig) *AttnMassRequest {
	return &AttnMassRequest{Cfg: cfg, Detail: true}
}

// attnRepeatN is the number of repetitions of the repeat tests.
const attnRepeatN = 6

// TestMeasureAttnMass_repeatStable measures the SAME ~3400 token layout over and over; every repetition must succeed and return the same reduced vector (up to the order of the
// float atomics).
func TestMeasureAttnMass_repeatStable(t *testing.T) {
	mr, ids := attnRepeatRunner(t)
	toks, cfg := attnRepeatLayout(t, mr, ids, 30, 110, 24, 0)
	var ref []float32
	fails := 0
	n := attnRepeatN
	for rep := 0; rep < n; rep++ {
		req := attnRepeatRequest(cfg)
		_, err := mr.MeasureAttnMass(context.Background(), toks, req)
		if err != nil {
			fails++
			t.Errorf("repetition %d: %v", rep, err)
			continue
		}
		red := req.Result.Reduced[0]
		if ref == nil {
			ref = append([]float32(nil), red...)
			continue
		}
		for k := range red {
			if d := math.Abs(float64(red[k] - ref[k])); !(d <= 2e-3*float64(cfg.QEnd-cfg.QStart)+2e-3*math.Abs(float64(ref[k]))) {
				t.Fatalf("repetition %d: bucket %d mass %v differs from the first run's %v", rep, k, red[k], ref[k])
			}
		}
	}
	t.Logf("%d tokens, %d repetitions, %d failed", len(toks), n, fails)
}

// TestMeasureAttnMass_variedShapes measures prompts of many different lengths (block count, block length, question length, text offset): the number of prefill tiles and the size of
// the ragged last tile change from prompt to prompt, as in the retrieval runs where the failures were seen (rows [643, 658), [2010, 2027)).
func TestMeasureAttnMass_variedShapes(t *testing.T) {
	mr, ids := attnRepeatRunner(t)
	n := attnRepeatN
	fails := 0
	for rep := 0; rep < n; rep++ {
		nb := 4 + (rep*7)%27   // 4..30 blocks
		bl := 40 + (rep*13)%90 // 40..129 tokens
		ql := 8 + (rep*5)%25   // 8..32 question tokens
		off := (rep * 29) % 400
		toks, cfg := attnRepeatLayout(t, mr, ids, nb, bl, ql, off)
		req := attnRepeatRequest(cfg)
		_, err := mr.MeasureAttnMass(context.Background(), toks, req)
		if err != nil {
			fails++
			t.Errorf("shape %d (%d tokens, %d blocks x %d, question rows [%d, %d)): %v", rep, len(toks), nb, bl, cfg.QStart, cfg.QEnd, err)
		}
	}
	t.Logf("%d shapes, %d failed", n, fails)
}

// TestMeasureAttnMass_stopsAfterLastWeightedLayer: with weights only up to a middle layer the prefill stops there (AttnMassRequest.StoppedAfter), the reduced vector is the one
// of the full-depth run, and the stopped call leaves nothing behind that a later prompt could reuse (the greedy continuation of a prompt that shares the measured prompt's prefix is the
// same before and after).
func TestMeasureAttnMass_stopsAfterLastWeightedLayer(t *testing.T) {
	mr, ids := attnRepeatRunner(t)
	toks, cfg := attnRepeatLayout(t, mr, ids, 12, 100, 20, 50)
	weights := func(ls []blocks.AttnMassLayer) []float32 { // the global layers up to the middle of the model
		w := make([]float32, len(ls))
		for i, l := range ls {
			if l.Window == 0 && i < len(ls)/2 {
				w[i] = 1
			}
		}
		return w
	}
	ctx := context.Background()
	probe := toks[:len(toks)/2] // shares its prefix with the measured prompt
	ref, err := mr.GenerateBatched(ctx, [][]int32{probe}, text.SamplingConfig{Temperature: 0}, 8, nil, nil, &BatchedExtras{ImageTokenID: -1})
	require.NoError(t, err)

	full := &AttnMassRequest{Cfg: cfg, LayerWeights: weights, Detail: true} // Detail keeps every layer in the prefill
	fb, err := mr.MeasureAttnMass(ctx, toks, full)
	require.NoError(t, err)
	require.Zero(t, full.StoppedAfter)

	early := &AttnMassRequest{Cfg: cfg, LayerWeights: weights}
	eb, err := mr.MeasureAttnMass(ctx, toks, early)
	require.NoError(t, err)
	require.Greater(t, early.StoppedAfter, 0, "the prefill must stop before the last layer")
	require.Less(t, early.StoppedAfter, len(full.Layers))
	require.Len(t, early.Layers, early.StoppedAfter)
	t.Logf("%d of %d layers, prefill %v against %v", early.StoppedAfter, len(full.Layers), eb.PrefillDur.Round(time.Millisecond), fb.PrefillDur.Round(time.Millisecond))
	for k, v := range full.Result.Reduced[0] {
		require.InDeltaf(t, v, early.Result.Reduced[0][k], 1e-3*float64(cfg.QEnd-cfg.QStart)+1e-3*math.Abs(float64(v)), "bucket %d", k)
	}

	after, err := mr.GenerateBatched(ctx, [][]int32{probe}, text.SamplingConfig{Temperature: 0}, 8, nil, nil, &BatchedExtras{ImageTokenID: -1})
	require.NoError(t, err)
	require.Equal(t, ref, after, "a stopped measurement must not leave a prefix behind")
}
