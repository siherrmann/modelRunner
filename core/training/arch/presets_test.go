package arch_test

import (
	"errors"
	"testing"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRegister(t *testing.T) {
	t.Run("a registered family is listed and resolved with the values of the checkpoint", func(t *testing.T) {
		arch.Register("test-family", func(c formats.ModelConfig, _ *formats.Hadamard, vocab int) (arch.Spec, error) {
			return arch.Spec{Name: "mine", Hidden: int(c.EmbeddingDim), Vocab: vocab}, nil
		})
		assert.Contains(t, arch.Families(), "test-family")
		s, err := arch.FromConfig(formats.ModelConfig{Architecture: "test-family", EmbeddingDim: 6}, nil, 5)
		require.NoError(t, err)
		assert.Equal(t, arch.Spec{Name: "mine", Hidden: 6, Vocab: 5}, s)
	})
}

func TestFamilies(t *testing.T) {
	t.Run("lists the built-in families in alphabetical order", func(t *testing.T) {
		got := arch.Families()
		assert.Subset(t, got, []string{"flint", "gemma2", "gemma3", "gemma4", "llama", "qwen2", "qwen3", "qwen35"})
		assert.IsIncreasing(t, got)
	})
}

// smallConfig is the description of a small decoder of the given family with no optional value stated.
func smallConfig(family string, layers uint32) formats.ModelConfig {
	return formats.ModelConfig{Architecture: family, EmbeddingDim: 16, TotalBlockCount: layers, HeadCount: 4, IntermediateDim: 24}
}

func TestFromConfig(t *testing.T) {
	const vocab = 11
	// plain is what every family shares for smallConfig: the defaults of absent values.
	plain := func(family string, layers int) arch.Spec {
		return arch.Spec{
			Name: family, Family: family, Vocab: vocab, Hidden: 16, Layers: layers, NHeads: 4, NKV: 4, HeadDim: 4, FFN: 24,
			Eps: 1e-5, Norm: arch.NormRMS, Gated: true, Act: ops.ActSiLU, RopeTheta: 10000,
		}
	}
	resolve := func(t *testing.T, c formats.ModelConfig) arch.Spec {
		t.Helper()
		s, err := arch.FromConfig(c, nil, vocab)
		require.NoError(t, err)
		require.NoError(t, s.Validate())
		_, err = arch.Build(s, &arch.Random{Seed: 1})
		require.NoError(t, err)
		return s
	}
	t.Run("llama pairs neighbouring elements in its rotary embedding", func(t *testing.T) {
		want := plain("llama", 2)
		want.RopeStyle = ops.RoPEInterleaved
		assert.Equal(t, want, resolve(t, smallConfig("llama", 2)))
	})
	t.Run("stated values replace the defaults", func(t *testing.T) {
		c := smallConfig("llama", 2)
		c.KVHeadCount, c.KeyLength, c.RMSNormEPS, c.RopeTheta, c.RopeDimensionCount = 2, 8, 0.25, 500, 6
		s := resolve(t, c)
		assert.Equal(t, []int{2, 8, 6}, []int{s.NKV, s.HeadDim, s.RotaryDim})
		assert.Equal(t, float32(0.25), s.Eps)
		assert.Equal(t, 500.0, s.RopeTheta)
	})
	t.Run("qwen2 has biases on the query, key and value projections", func(t *testing.T) {
		want := plain("qwen2", 2)
		want.QKVBias, want.RopeStyle = true, ops.RoPENeoX
		assert.Equal(t, want, resolve(t, smallConfig("qwen2", 2)))
	})
	t.Run("qwen3 has query and key norms and no bias", func(t *testing.T) {
		want := plain("qwen3", 2)
		want.QKNorm, want.RopeStyle = true, ops.RoPENeoX
		assert.Equal(t, want, resolve(t, smallConfig("qwen3", 2)))
	})
	t.Run("gemma2 slides its window on every other layer", func(t *testing.T) {
		c := smallConfig("gemma2", 3)
		c.SlidingWindow, c.AttnSoftcapping, c.FinalLogitSoftcapping = 7, 50, 30
		want := plain("gemma2", 3)
		want.Act, want.RopeStyle = ops.ActGELUTanh, ops.RoPENeoX
		want.PostAttnNorm, want.PostFFNNorm, want.TiedHead = true, true, true
		want.EmbedScale = 4 // sqrt(16)
		want.AttnSoftcap, want.FinalSoftcap = 50, 30
		want.PerLayer = []arch.LayerSpec{{Window: 7}, {}, {Window: 7}}
		assert.Equal(t, want, resolve(t, c))
	})
	t.Run("gemma3 attends globally on every sixth layer", func(t *testing.T) {
		c := smallConfig("gemma3", 7)
		c.SlidingWindow, c.RopeTheta = 7, 1e6
		want := plain("gemma3", 7)
		want.Act, want.RopeStyle, want.RopeTheta = ops.ActGELUTanh, ops.RoPENeoX, 1e6
		want.QKNorm, want.PostAttnNorm, want.PostFFNNorm, want.TiedHead = true, true, true, true
		want.EmbedScale = 4
		local := arch.LayerSpec{Window: 7, RopeTheta: 10000}
		want.PerLayer = []arch.LayerSpec{local, local, local, local, local, {}, local}
		assert.Equal(t, want, resolve(t, c))
	})
	t.Run("a stated local rope base replaces the one of gemma3", func(t *testing.T) {
		c := smallConfig("gemma3", 1)
		c.RopeThetaSWA = 2000
		assert.Equal(t, 2000.0, resolve(t, c).PerLayer[0].RopeTheta)
	})
	t.Run("per-layer FFN widths apply where they differ", func(t *testing.T) {
		c := smallConfig("llama", 3)
		c.LayerIntermediateDims = []uint32{24, 0, 32}
		s := resolve(t, c)
		assert.Equal(t, []int{24, 24, 32}, []int{s.LayerAt(0).FFN, s.LayerAt(1).FFN, s.LayerAt(2).FFN})
	})
	t.Run("equal per-layer FFN widths add nothing", func(t *testing.T) {
		c := smallConfig("llama", 2)
		c.LayerIntermediateDims = []uint32{24, 24}
		assert.Nil(t, resolve(t, c).PerLayer)
	})
	t.Run("an unknown architecture lists the known ones", func(t *testing.T) {
		_, err := arch.FromConfig(formats.ModelConfig{Architecture: "martian"}, nil, vocab)
		assert.ErrorContains(t, err, `no preset for architecture "martian"`)
		assert.ErrorContains(t, err, "llama")
	})
	t.Run("the error of a preset is passed on", func(t *testing.T) {
		broken := errors.New("unusable metadata")
		arch.Register("test-broken", func(formats.ModelConfig, *formats.Hadamard, int) (arch.Spec, error) { return arch.Spec{}, broken })
		_, err := arch.FromConfig(formats.ModelConfig{Architecture: "test-broken"}, nil, vocab)
		assert.ErrorIs(t, err, broken)
	})
}
