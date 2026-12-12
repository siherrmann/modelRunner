package audio

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core"
)

func TestNemotronPredictorStep(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver
	tiny := newTinyRNNT(t, drv)
	predHidden := tiny.dims.predHidden
	vocab := int32(tiny.dims.vocabSize)

	t.Run("returns a finite hidden vector of the predictor width", func(t *testing.T) {
		out, err := NemotronPredictorStep(ctx, []int32{vocab - 1, 3, 2}, &tiny.w.Predictor, predHidden)
		require.NoError(t, err)
		assertFinite(t, drv, out, predHidden)
	})

	t.Run("deterministic for the same history", func(t *testing.T) {
		a, err := NemotronPredictorStep(ctx, []int32{vocab - 1, 1}, &tiny.w.Predictor, predHidden)
		require.NoError(t, err)
		b, err := NemotronPredictorStep(ctx, []int32{vocab - 1, 1}, &tiny.w.Predictor, predHidden)
		require.NoError(t, err)
		assert.Equal(t, readTensor(t, drv, a, predHidden), readTensor(t, drv, b, predHidden))
	})

	t.Run("a different last token changes the state", func(t *testing.T) {
		a, err := NemotronPredictorStep(ctx, []int32{vocab - 1, 1}, &tiny.w.Predictor, predHidden)
		require.NoError(t, err)
		b, err := NemotronPredictorStep(ctx, []int32{vocab - 1, 2}, &tiny.w.Predictor, predHidden)
		require.NoError(t, err)
		assert.NotEqual(t, readTensor(t, drv, a, predHidden), readTensor(t, drv, b, predHidden))
	})

	t.Run("earlier history influences the recurrent state", func(t *testing.T) {
		a, err := NemotronPredictorStep(ctx, []int32{0, 4, 1}, &tiny.w.Predictor, predHidden)
		require.NoError(t, err)
		b, err := NemotronPredictorStep(ctx, []int32{2, 4, 1}, &tiny.w.Predictor, predHidden)
		require.NoError(t, err)
		assert.NotEqual(t, readTensor(t, drv, a, predHidden), readTensor(t, drv, b, predHidden))
	})

	t.Run("a single token history works", func(t *testing.T) {
		out, err := NemotronPredictorStep(ctx, []int32{vocab - 1}, &tiny.w.Predictor, predHidden)
		require.NoError(t, err)
		assertFinite(t, drv, out, predHidden)
	})

	t.Run("empty history is rejected", func(t *testing.T) {
		_, err := NemotronPredictorStep(ctx, nil, &tiny.w.Predictor, predHidden)
		assert.ErrorContains(t, err, "empty history")
	})

	t.Run("fails without a math engine", func(t *testing.T) {
		_, err := NemotronPredictorStep(core.GPUContext{}, []int32{0}, &tiny.w.Predictor, predHidden)
		assert.ErrorContains(t, err, "MathEngine")
	})
}

// TestNemotronPredictor_ReleasePacked proves the packed predictor buffers (summed bias, transposed W_hh, fp16 W_ih copy)
// are freed exactly once and the per-weights cache entry is dropped.
func TestNemotronPredictor_ReleasePacked(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	rec := &freeRecorder{GPUDriver: ctx.Driver, freed: map[backend.DevicePtr]int{}}
	ctx.Driver = rec
	tiny := newTinyRNNT(t, rec)
	w := &tiny.w.Predictor
	before := len(rec.allocated)

	_, err := NemotronPredictorStep(ctx, []int32{int32(tiny.dims.vocabSize) - 1, 2}, w, tiny.dims.predHidden)
	require.NoError(t, err)
	predictorPackedMu.Lock()
	p := predictorPackedBy[w]
	predictorPackedMu.Unlock()
	require.NotNil(t, p)
	var packed []backend.DevicePtr
	for l := range p.layers {
		packed = append(packed, p.layers[l].bias, p.layers[l].hhT)
		if p.layers[l].ih != w.IHWeight[l] {
			packed = append(packed, p.layers[l].ih)
		}
	}
	require.GreaterOrEqual(t, len(rec.allocated), before+4)

	require.NoError(t, releasePredictorPacked(rec, w))
	for _, ptr := range packed {
		assert.Equalf(t, 1, rec.freed[ptr], "packed buffer %p must be freed once", ptr)
	}
	for l := range p.layers {
		assert.Zero(t, rec.freed[w.IHWeight[l]], "original weights stay owned by the runner")
	}
	predictorPackedMu.Lock()
	_, still := predictorPackedBy[w]
	predictorPackedMu.Unlock()
	assert.False(t, still, "cache entry must be dropped")
	require.NoError(t, releasePredictorPacked(rec, w), "second release is a no-op")
	for _, ptr := range packed {
		assert.Equal(t, 1, rec.freed[ptr])
	}
}
