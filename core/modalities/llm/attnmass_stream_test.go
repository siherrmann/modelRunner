package llm

import (
	"context"
	"math"
	"sort"
	"strconv"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/stretchr/testify/require"
)

// TestMeasureAttnMass_streamedMatchesResident (baseline/StreamAttn-report.md): the attention measurement of a model that streams half of its layers through the
// staging slots (RunnerOptions.GPULimitMB) is the measurement of the same model fully resident: the same mass to float noise, the same ranking, the greedy
// continuation of an ordinary call unchanged, no NaN over 20 repetitions. Gemma-4-E4B on the machine's backend with half of its layers resident
// (RunnerOptions.MaxResidentLayers), CODER_E2E=1.
func TestMeasureAttnMass_streamedMatchesResident(t *testing.T) {
	path := attnTestModel(t)
	src := attnTestText(t)
	plat := gpuer.PLATFORM_AUTO
	const frac = 0.5
	open := func(maxResident int) *ModelRunner {
		mr, err := NewModelRunner(path, RunnerOptions{Platform: plat, OffloadStorage: core.OFFLOAD_RAM, MaxResidentLayers: maxResident, KVBudgetBytes: 2 << 30})
		require.NoError(t, err)
		return mr
	}
	type run struct {
		reduced, detail []float32
		layers          int
		stopped         int
		greedy          string
	}
	var (
		toks    []int32
		cfgBase backend.AttnMassConfig
		probe   []int32
	)
	measure := func(mr *ModelRunner, reps int) (out []run) {
		ctx := context.Background()
		if toks == nil {
			ids, err := mr.Tokenizer.Encode(src, false, false)
			require.NoError(t, err)
			var cfgTok []int32
			cfgTok, cfgBase = attnRepeatLayout(t, mr, ids, 12, 100, 20, 50)
			toks = cfgTok
			probe = toks[:len(toks)/2]
		}
		weights := func(ls []blocks.AttnMassLayer) []float32 { // the slots of the middle half of the model: the early stop applies and the last weighted layers are streamed ones
			w := make([]float32, len(ls))
			for i := range ls {
				if i >= len(ls)/4 && i < 3*len(ls)/4 {
					w[i] = 1
				}
			}
			return w
		}
		for _, detail := range []bool{true, false} {
			n := reps
			if detail { // the full-depth reading is the slow one when streaming: a few repetitions
				n = min(reps, 3)
			}
			for rep := 0; rep < n; rep++ {
				req := &AttnMassRequest{Cfg: cfgBase, LayerWeights: weights, Detail: detail}
				_, err := mr.MeasureAttnMass(ctx, toks, req)
				require.NoError(t, err, "detail=%v rep %d", detail, rep)
				r := run{reduced: append([]float32(nil), req.Result.Reduced[0]...), layers: len(req.Layers), stopped: req.StoppedAfter}
				if detail {
					r.detail = append([]float32(nil), req.Result.Detail...)
				}
				out = append(out, r)
			}
		}
		g, err := mr.GenerateBatched(ctx, [][]int32{probe}, text.SamplingConfig{Temperature: 0}, 12, nil, nil, &BatchedExtras{ImageTokenID: -1})
		require.NoError(t, err)
		out[0].greedy = g[0]
		return out
	}

	const reps = 20
	res := open(0)
	require.False(t, res.ResidencePlan().Streaming(len(res.Layouts())), "the reference must be fully resident")
	ref := measure(res, 1)
	res.Close()

	numLayers := len(res.Layouts())
	keep := max(3, int(frac*float64(numLayers)))
	st := open(keep)
	defer st.Close()
	plan := st.ResidencePlan()
	require.True(t, plan.Streaming(len(st.Layouts())), "%d resident layers of %d must stream", keep, numLayers)
	t.Logf("streamed model: %d of %d layers resident", plan.NumResident, len(st.Layouts()))

	got := measure(st, reps)
	maxRel, maxAbs := 0.0, 0.0
	check := func(a, b []float32, what string) {
		require.Equal(t, len(a), len(b), what)
		for k := range a {
			require.False(t, math.IsNaN(float64(b[k])), "%s: NaN at %d", what, k)
			d := math.Abs(float64(a[k] - b[k]))
			maxAbs = max(maxAbs, d)
			maxRel = max(maxRel, d/math.Max(1, math.Abs(float64(a[k]))))
			require.LessOrEqualf(t, d, 1e-5*math.Max(1, math.Abs(float64(a[k]))), "%s: element %d %v against %v", what, k, b[k], a[k])
		}
	}
	rank := func(v []float32) []int {
		idx := make([]int, len(v))
		for i := range idx {
			idx[i] = i
		}
		sort.SliceStable(idx, func(a, b int) bool { return v[idx[a]] > v[idx[b]] })
		return idx
	}
	refDetail, refStop := ref[0], ref[1]
	for i, r := range got {
		want := refStop
		if r.detail != nil {
			want = refDetail
			check(want.detail, r.detail, "detail tensor, repetition "+strconv.Itoa(i))
		}
		require.Equal(t, want.layers, r.layers)
		require.Equal(t, want.stopped, r.stopped, "the early stop must be the same")
		check(want.reduced, r.reduced, "reduced vector, repetition "+strconv.Itoa(i))
		require.Equal(t, rank(want.reduced), rank(r.reduced), "ranking")
	}
	require.Equal(t, ref[0].greedy, got[0].greedy, "greedy continuation")
	require.Equal(t, plan.NumResident, st.ResidencePlan().NumResident, "the residency stayed capped: no background promotion made layers resident behind the test's back")
	t.Logf("%d measurements, max abs diff %.3g, max rel diff %.3g, ranking and greedy output equal, stopped after %d layers", len(got), maxAbs, maxRel, refStop.stopped)
}
