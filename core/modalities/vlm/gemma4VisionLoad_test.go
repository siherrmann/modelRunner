package vlm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_loadGemma4VisionWeights(t *testing.T) {
	env := newCPUEnv(t)
	d := env.G.Driver

	t.Run("loads every tensor of the synthetic checkpoint", func(t *testing.T) {
		w, err := loadGemma4VisionWeights(d, nil, tinyGemma4Provider(), 1)
		require.NoError(t, err)
		defer w.Close(d)
		assert.NotNil(t, w.PatchInputProjW)
		assert.NotNil(t, w.PatchPositionTable)
		assert.NotNil(t, w.EmbeddingProjectionW)
		assert.Nil(t, w.StdBias)
		assert.Nil(t, w.StdScale)
		require.Len(t, w.Layers, 1)
		l := w.Layers[0]
		for name, p := range map[string]any{
			"InputNormW": l.InputNormW, "PostAttnNormW": l.PostAttnNormW,
			"PreFeedForwardNormW": l.PreFeedForwardNormW, "PostFeedForwardNormW": l.PostFeedForwardNormW,
			"Wq": l.Wq, "Wk": l.Wk, "Wv": l.Wv, "Wo": l.Wo, "QNormW": l.QNormW, "KNormW": l.KNormW,
			"GateProjW": l.GateProjW, "UpProjW": l.UpProjW, "DownProjW": l.DownProjW,
		} {
			assert.NotNil(t, p, name)
		}
	})
	t.Run("uploads tensor bytes faithfully", func(t *testing.T) {
		prov := tinyGemma4Provider()
		w, err := loadGemma4VisionWeights(d, nil, prov, 1)
		require.NoError(t, err)
		defer w.Close(d)
		want := prov.tensors["model.embed_vision.embedding_projection.weight"]
		assert.Equal(t, want, downloadF32(t, d, w.EmbeddingProjectionW, len(want)))
	})
	t.Run("clip bounds come from scalars with infinite fallback", func(t *testing.T) {
		w, err := loadGemma4VisionWeights(d, nil, tinyGemma4Provider(), 1)
		require.NoError(t, err)
		defer w.Close(d)
		l := w.Layers[0]
		assert.EqualValues(t, -5, l.QClip.InMin)
		assert.EqualValues(t, 5, l.QClip.InMax)
		assert.True(t, l.QClip.OutMin < -1e30, "missing output_min falls back to -Inf")
		assert.True(t, l.KClip.InMax > 1e30, "missing bounds fall back to +Inf")
	})
	t.Run("missing patch embedder is an error", func(t *testing.T) {
		w, err := loadGemma4VisionWeights(d, nil, &mockTensorProvider{tensors: map[string][]float32{}}, 1)
		assert.Nil(t, w)
		require.Error(t, err)
		assert.ErrorContains(t, err, "patch_embedder.input_proj.weight")
	})
	t.Run("zero layers", func(t *testing.T) {
		w, err := loadGemma4VisionWeights(d, nil, tinyGemma4Provider(), 0)
		require.NoError(t, err)
		defer w.Close(d)
		assert.Empty(t, w.Layers)
	})
	t.Run("missing layer tensors leave nil pointers", func(t *testing.T) {
		w, err := loadGemma4VisionWeights(d, nil, tinyGemma4Provider(), 2)
		require.NoError(t, err)
		defer w.Close(d)
		require.Len(t, w.Layers, 2)
		assert.Nil(t, w.Layers[1].Wq)
	})
}

func TestGemma4VisionWeights_Close(t *testing.T) {
	env := newCPUEnv(t)
	d := env.G.Driver
	t.Run("nil receiver", func(t *testing.T) {
		var w *Gemma4VisionWeights
		assert.NotPanics(t, func() { w.Close(d) })
	})
	t.Run("nil driver", func(t *testing.T) {
		assert.NotPanics(t, func() { (&Gemma4VisionWeights{}).Close(nil) })
	})
	t.Run("loaded weights", func(t *testing.T) {
		w, err := loadGemma4VisionWeights(d, nil, tinyGemma4Provider(), 1)
		require.NoError(t, err)
		assert.NotPanics(t, func() { w.Close(d) })
	})
}
