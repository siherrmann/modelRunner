package embed

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
)

// textHarness opens the synthetic checkpoint's text tower on the CPU platform.
type textHarness struct {
	g  *gpuer.Gpuer
	ck *gemma2Checkpoint
	st backend.Stream
	tx *gemma2Text
}

func newTextHarness(t *testing.T, o synthOpts) *textHarness {
	t.Helper()
	ck, err := openGemma2Checkpoint(synthGemma2Dir(t, o))
	require.NoError(t, err)
	t.Cleanup(func() { _ = ck.Close() })
	g := newCPUGpuer(t)
	st, err := g.Driver.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Driver.DestroyStream(st) })
	tx, err := newGemma2Text(ck, g.Driver, g.Engine, st)
	require.NoError(t, err)
	t.Cleanup(tx.Close)
	return &textHarness{g: g, ck: ck, st: st, tx: tx}
}

func TestNewGemma2Text(t *testing.T) {
	t.Run("loads all weights and per-layer settings", func(t *testing.T) {
		h := newTextHarness(t, synthOpts{})
		tx := h.tx
		assert.Equal(t, synthHidden, tx.hidden)
		assert.Equal(t, synthPLE, tx.pleDim)
		assert.Equal(t, synthHeads, tx.nHeads)
		assert.Equal(t, synthEmbDim, tx.embDim)
		require.Len(t, tx.layers, synthLayers)
		assert.NotEmpty(t, tx.allocs)

		l0, l1 := tx.layers[0], tx.layers[1]
		assert.True(t, l0.sliding)
		assert.False(t, l1.sliding)
		assert.InDelta(t, 10000, l0.ropeTheta, 1e-3)
		assert.InDelta(t, 1000000, l1.ropeTheta, 1)
		assert.Equal(t, synthHeadDim, l0.headDim)
		assert.Equal(t, synthKVHeads, l0.nKVHeads)
		assert.Equal(t, float32(1), l0.layerScalar, "absent layer_scalar defaults to 1")
		assert.Equal(t, float32(0.5), l1.layerScalar)
		for _, p := range []backend.DevicePtr{tx.embedTokens, tx.pleProjection, tx.pleNorm, tx.finalNorm, tx.embedProj,
			l0.inputNorm, l0.wq, l0.wk, l0.wv, l0.wo, l0.qNorm, l0.kNorm, l0.vOnes, l0.gate, l0.up, l0.down,
			l0.pleGate, l0.pleProj, l0.plePostNorm, l0.postAttnNorm, l0.preFFNorm, l0.postFFNorm} {
			assert.NotNil(t, p)
		}
	})

	t.Run("per_layer_config overrides head geometry", func(t *testing.T) {
		h := newTextHarness(t, synthOpts{Config: func(cfg map[string]any) {
			cfg["text_config"].(map[string]any)["per_layer_config"] = map[string]any{
				"01": map[string]any{"head_dim": 8, "num_key_value_heads": 2},
			}
		}})
		assert.Equal(t, synthHeadDim, h.tx.layers[0].headDim)
		assert.Equal(t, 8, h.tx.layers[1].headDim)
		assert.Equal(t, 2, h.tx.layers[1].nKVHeads)
	})

	open := func(t *testing.T, o synthOpts) (*gemma2Checkpoint, *gpuer.Gpuer) {
		t.Helper()
		ck, err := openGemma2Checkpoint(synthGemma2Dir(t, o))
		require.NoError(t, err)
		t.Cleanup(func() { _ = ck.Close() })
		return ck, newCPUGpuer(t)
	}

	t.Run("missing global tensor errors", func(t *testing.T) {
		ck, g := open(t, synthOpts{Drop: []string{"language_model.embedding_projection.weight"}})
		_, err := newGemma2Text(ck, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "language_model.embedding_projection.weight")
	})

	t.Run("missing layer tensor errors", func(t *testing.T) {
		ck, g := open(t, synthOpts{Drop: []string{"language_model.layers.1.mlp.up_proj.weight"}})
		_, err := newGemma2Text(ck, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "layers.1.mlp.up_proj.weight")
	})

	t.Run("fewer layer_types than layers is an error, not a panic", func(t *testing.T) {
		ck, g := open(t, synthOpts{Config: func(cfg map[string]any) {
			cfg["text_config"].(map[string]any)["layer_types"] = []string{"sliding_attention"}
		}})
		_, err := newGemma2Text(ck, g.Driver, g.Engine, nil)
		assert.Error(t, err)
	})
}

func TestGemma2Text_Close(t *testing.T) {
	t.Run("frees every allocation and clears the list", func(t *testing.T) {
		h := newTextHarness(t, synthOpts{})
		require.NotEmpty(t, h.tx.allocs)
		h.tx.Close()
		assert.Nil(t, h.tx.allocs)
	})

	t.Run("closing twice is safe", func(t *testing.T) {
		h := newTextHarness(t, synthOpts{})
		h.tx.Close()
		assert.NotPanics(t, h.tx.Close)
	})
}

func Test_gemma2Text_dctx(t *testing.T) {
	h := newTextHarness(t, synthOpts{})
	ctx := h.tx.dctx()
	assert.Equal(t, h.g.Driver, ctx.Driver)
	assert.Equal(t, h.st, ctx.Stream)
}
