package llm

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/spec/tree"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The kernel itself is tested against host oracles in gpuer/tests/shaders
// (samplerRound_test.go); this checks the host bookkeeping around it: parameter
// records, chain / tree / skipped rows and the unpacking of the results, on the CPU
// platform, against the host reference sampler kept in batchedSamplerRef_test.go.
func TestDeviceSampler_RoundTrip(t *testing.T) {
	g, ctx := newCPUCtx(t)
	const rows, T, K = 3, 4, 8
	var owned []backend.DevicePtr
	own := func(p backend.DevicePtr) backend.DevicePtr { owned = append(owned, p); return p }
	t.Cleanup(func() {
		for _, p := range owned {
			g.Driver.Free(p)
		}
	})
	cfg := []text.SamplingConfig{{Temperature: 0, RepetitionPenalty: 2.0}, {Temperature: 0}, {Temperature: 0}}
	smp, err := newDeviceSampler(g.Driver, g.Engine, rows, T, K, samplerHistCap(cfg, []int{16, 16, 16}), 1, own)
	require.NoError(t, err)

	// every slot row ranks token 10+slot first, then 20, 21, ...
	topV := make([]float32, rows*T*K)
	topI := make([]int32, rows*T*K)
	for r := 0; r < rows*T; r++ {
		for j := 0; j < K; j++ {
			topV[r*K+j] = float32(K - j)
			topI[r*K+j] = int32(20 + j)
		}
		topI[r*K] = int32(10 + r%T)
	}
	up := func(b []byte) backend.DevicePtr {
		p, e := g.Driver.Alloc(int64(len(b)))
		require.NoError(t, e)
		require.NoError(t, g.Driver.MemcpyH2D(p, b))
		return own(p)
	}
	dV, dI := up(sliceAsBytes(topV)), up(sliceAsBytes(topI))

	drafts := [][]int32{{10, 11}, {10, 99}, nil} // row 0: both guesses match the model; row 1: the second misses; row 2: no draft
	trees := []*tree.Tree{nil, nil, nil}
	history := [][]int32{{10, 10, 10}, nil, nil} // row 0: a repetition penalty of 2 pushes token 10 down (logit 8/2 = 4 < 7)
	skip := func(s int) bool { return false }
	round := samplerRound{n: rows, tile: T, topV: dV, topI: dI, skip: skip, cfg: cfg, history: history, drafts: drafts,
		trees: trees, pos: []int32{5, 5, 5}, key: []int{0, 1, 2}}
	run := func() {
		require.NoError(t, smp.launch(ctx, round))
		require.NoError(t, g.Driver.CommitDeferred(ctx.Stream))
		require.NoError(t, g.Driver.SynchronizeDevice())
		require.NoError(t, smp.read(g.Driver))
	}
	run()

	// row 0 is penalised: slot 0 chooses 21 (logit 7), not the drafted 10 -> nothing accepted, bonus 21
	acc, em, _, _ := smp.result(0)
	assert.Equal(t, 0, acc)
	assert.Equal(t, []int32{21}, em)

	// row 1: draft 10 matches slot 0's choice, 99 does not match slot 1's choice 11 -> one accepted, bonus 11
	acc, em, path, ch := smp.result(1)
	assert.Equal(t, 1, acc)
	assert.Equal(t, []int32{10, 11}, em)
	assert.Equal(t, []int32{0}, path)
	assert.Equal(t, int32(10), ch[0])
	assert.Equal(t, int32(11), ch[1])

	// row 2: no draft -> the plain argmax of slot 0
	acc, em, _, _ = smp.result(2)
	assert.Equal(t, 0, acc)
	assert.Equal(t, []int32{10}, em)

	// a tree row and a skipped row
	trees[2] = &tree.Tree{Nodes: []tree.Node{{Token: 11, Parent: -1, Weight: 1}, {Token: 10, Parent: -1, Weight: 1}, {Token: 12, Parent: 1, Weight: 1}}}
	round.skip = func(s int) bool { return s == 0 }
	run()
	acc, em, path, _ = smp.result(2)
	assert.Equal(t, 2, acc, "the tree accepts the child that matches the model, then its matching child")
	assert.Equal(t, []int32{1, 2}, path)
	assert.Equal(t, []int32{10, 12, 13}, em)
	_, em, _, _ = smp.result(0)
	assert.Empty(t, em, "a skipped row emits nothing")
}

func TestDeviceSampler_Validation(t *testing.T) {
	g, _ := newCPUCtx(t)
	own := func(p backend.DevicePtr) backend.DevicePtr { return p }
	_, err := newDeviceSampler(g.Driver, g.Engine, 1, 4, backend.SamplerMaxCandidates+1, 0, 1, own)
	assert.Error(t, err, "more than 256 candidates per row is not supported")
	_, err = newDeviceSampler(g.Driver, g.Engine, 1, backend.SamplerMaxTile+1, 8, 0, 1, own)
	assert.Error(t, err, "tiles wider than the kernel's limit are rejected")
}

func Test_samplerSeed(t *testing.T) {
	t.Run("the first seed a row asks for", func(t *testing.T) {
		got := samplerSeed([]text.SamplingConfig{{Temperature: 0}, {Seed: 7}, {Seed: 9}})
		assert.Equal(t, uint64(7), got)
	})
	t.Run("rows without a seed draw a fresh one", func(t *testing.T) {
		assert.NotZero(t, samplerSeed([]text.SamplingConfig{{Temperature: 0.8}}))
	})
}
