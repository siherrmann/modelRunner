package encoder

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/mocks"
)

// absentEncoderLayout returns a layout in which no tensor is reserved
// (every offset is -1), so a test can enable exactly the tensors it wants.
func absentEncoderLayout() gkvcache.EncoderWeightsLayout {
	l := gkvcache.NewEncoderWeightsLayout(8, 16, 2, 4)
	l.WqOffset, l.WqBiasOffset = -1, -1
	l.WkOffset, l.WkBiasOffset = -1, -1
	l.WvOffset, l.WvBiasOffset = -1, -1
	l.WoOffset, l.WoBiasOffset = -1, -1
	l.AttnOutputNormWeightOffset, l.AttnOutputNormBiasOffset = -1, -1
	l.FFNIntermediateOffset, l.FFNIntermediateBiasOffset = -1, -1
	l.FFNDownOffset, l.FFNDownBiasOffset = -1, -1
	l.FFNOutputNormWeightOffset, l.FFNOutputNormBiasOffset = -1, -1
	return l
}

// absentEmbeddingLayout returns a layout in which no tensor is reserved.
func absentEmbeddingLayout() gkvcache.EmbeddingWeightsLayout {
	l := gkvcache.NewEmbeddingWeightsLayout(8, 100, 32, 2)
	l.WordEmbdOffset, l.PositionEmbdOffset, l.TokenTypeEmbdOffset = -1, -1, -1
	l.EmbdNormWeightOffset, l.EmbdNormBiasOffset = -1, -1
	return l
}

func bertLayerCfg(ext formats.LayerWeightExtractor) formats.ModelConfig {
	cfg := ext.GetModelConfig()
	cfg.EmbeddingDim = 8
	cfg.HeadCount = 2
	cfg.HeadDim = 4
	cfg.IntermediateDim = 16
	return cfg
}

func Test_blk(t *testing.T) {
	t.Run("formats block index and role", func(t *testing.T) {
		assert.Equal(t, "blk.3.attn_q.weight", blk(3, "attn_q.weight"))
	})
	t.Run("block zero and empty role", func(t *testing.T) {
		assert.Equal(t, "blk.0.", blk(0, ""))
	})
}

func Test_tensorPresent(t *testing.T) {
	tests := []struct {
		name string
		info formats.TensorInfo
		ok   bool
		want bool
	}{
		{"unknown tensor", formats.TensorInfo{}, false, false},
		{"known with size only", formats.TensorInfo{SizeInBytes: 16}, true, true},
		{"known with data only", formats.TensorInfo{Data: []byte{1}}, true, true},
		{"known but empty is treated as absent", formats.TensorInfo{}, true, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ext := mocks.NewMockLayerWeightExtractor(t)
			ext.EXPECT().GetTensorInfo("x").Return(tt.info, tt.ok)
			assert.Equal(t, tt.want, tensorPresent(ext, "x"))
		})
	}
}

func Test_tensorByteSize(t *testing.T) {
	tests := []struct {
		name string
		info formats.TensorInfo
		ok   bool
		want int64
	}{
		{"unknown tensor returns the default", formats.TensorInfo{}, false, 99},
		{"F32 uses the data length", formats.TensorInfo{Data: make([]byte, 12)}, true, 12},
		{"F32 without data uses SizeInBytes", formats.TensorInfo{SizeInBytes: 20}, true, 20},
		{"F32 with neither falls back to elemCount*4", formats.TensorInfo{}, true, 40},
		{"quantized type is reported as dequantized F32 size", formats.TensorInfo{Type: 8, Data: make([]byte, 5)}, true, 40},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ext := mocks.NewMockLayerWeightExtractor(t)
			ext.EXPECT().GetTensorInfo("x").Return(tt.info, tt.ok)
			assert.Equal(t, tt.want, tensorByteSize(ext, "x", 10, 99))
		})
	}
}

func TestComputeEncoderLayerLayout(t *testing.T) {
	ext := bertFixtureCheckpoint(t)
	cfg := bertLayerCfg(ext)

	layout, err := computeEncoderLayerLayout(ext, 0, cfg)
	require.NoError(t, err)

	assert.Equal(t, 8, layout.HiddenDim)
	assert.Equal(t, 2, layout.NumHeads)
	assert.Equal(t, 4, layout.HeadDim)
	assert.Equal(t, 16, layout.IntermediateDim)

	t.Run("offsets are non-overlapping and monotonically increasing", func(t *testing.T) {
		offsets := []struct {
			name string
			off  int64
			size int64
		}{
			{"Wq", layout.WqOffset, 8 * 8 * 4},
			{"WqBias", layout.WqBiasOffset, 8 * 4},
			{"Wk", layout.WkOffset, 8 * 8 * 4},
			{"Wv", layout.WvOffset, 8 * 8 * 4},
			{"Wo", layout.WoOffset, 8 * 8 * 4},
			{"AttnOutputNorm", layout.AttnOutputNormWeightOffset, 8 * 4},
			{"AttnOutputNormBias", layout.AttnOutputNormBiasOffset, 8 * 4},
			{"FFNIntermediate", layout.FFNIntermediateOffset, 8 * 16 * 4},
			{"FFNDown", layout.FFNDownOffset, 8 * 16 * 4},
			{"FFNOutputNorm", layout.FFNOutputNormWeightOffset, 8 * 4},
			{"FFNOutputNormBias", layout.FFNOutputNormBiasOffset, 8 * 4},
		}
		var prevEnd int64 = -1
		for _, o := range offsets {
			require.GreaterOrEqualf(t, o.off, int64(0), "%s should be present in this fixture", o.name)
			assert.GreaterOrEqualf(t, o.off, prevEnd, "%s starts before the previous tensor ends", o.name)
			prevEnd = o.off + o.size
		}
		assert.Equal(t, layout.TotalBytes, prevEnd, "TotalBytes should equal the end of the last tensor")
	})

	t.Run("tensors absent from this fixture (K/V/FFN-intermediate biases) are -1", func(t *testing.T) {
		assert.Equal(t, int64(-1), layout.WkBiasOffset)
		assert.Equal(t, int64(-1), layout.WvBiasOffset)
		assert.Equal(t, int64(-1), layout.WoBiasOffset)
		assert.Equal(t, int64(-1), layout.FFNIntermediateBiasOffset)
		assert.Equal(t, int64(-1), layout.FFNDownBiasOffset)
	})

	t.Run("all weight matrices are laid out as FP32", func(t *testing.T) {
		assert.Equal(t, layout.WqQuant, layout.FFNDownQuant)
		assert.Equal(t, layout.WkQuant, layout.WvQuant)
	})

	t.Run("errors on an out-of-range layer index", func(t *testing.T) {
		_, err := computeEncoderLayerLayout(ext, 5, cfg)
		assert.ErrorContains(t, err, "attn_q.weight")
	})

	t.Run("derives headDim from hiddenDim/numHeads when unset", func(t *testing.T) {
		c := cfg
		c.HeadDim = 0
		l, err := computeEncoderLayerLayout(ext, 0, c)
		require.NoError(t, err)
		assert.Equal(t, 4, l.HeadDim)
	})

	t.Run("incomplete shape errors", func(t *testing.T) {
		for name, mutate := range map[string]func(*formats.ModelConfig){
			"no hidden dim":    func(c *formats.ModelConfig) { c.EmbeddingDim = 0 },
			"no heads":         func(c *formats.ModelConfig) { c.HeadCount = 0; c.HeadDim = 0 },
			"no intermediate":  func(c *formats.ModelConfig) { c.IntermediateDim = 0 },
			"indivisible dims": func(c *formats.ModelConfig) { c.HeadCount = 3; c.HeadDim = 0 },
		} {
			c := cfg
			mutate(&c)
			_, err := computeEncoderLayerLayout(ext, 0, c)
			assert.ErrorContains(t, err, "incomplete shape", name)
		}
	})

	t.Run("cfg LayerNormEPS overrides the default only when positive", func(t *testing.T) {
		c := cfg
		c.LayerNormEPS = 1e-5
		l, err := computeEncoderLayerLayout(ext, 0, c)
		require.NoError(t, err)
		assert.InDelta(t, 1e-5, l.LayerNormEPS, 1e-9)

		c.LayerNormEPS = 0
		l, err = computeEncoderLayerLayout(ext, 0, c)
		require.NoError(t, err)
		assert.InDelta(t, 1e-12, l.LayerNormEPS, 1e-15)
	})

	t.Run("a checkpoint without any block tensors is rejected", func(t *testing.T) {
		_, err := computeEncoderLayerLayout(classifierFixtureCheckpoint(t, 2, 4, false), 0, cfg)
		assert.ErrorContains(t, err, "not a valid BERT-family block")
	})
}

func TestPackEncoderLayerData(t *testing.T) {
	ext := bertFixtureCheckpoint(t)
	cfg := bertLayerCfg(ext)

	layout, err := computeEncoderLayerLayout(ext, 0, cfg)
	require.NoError(t, err)

	buf, err := packEncoderLayerData(ext, 0, layout)
	require.NoError(t, err)
	assert.Equal(t, int(layout.TotalBytes), len(buf))

	readF32 := func(off int64, i int) float32 {
		b := buf[off+int64(i)*4 : off+int64(i)*4+4]
		bits := uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24
		return math.Float32frombits(bits)
	}

	t.Run("Wq bytes match the fixture element-index pattern", func(t *testing.T) {
		for i := 0; i < 8*8; i++ {
			assert.Equal(t, float32(i), readF32(layout.WqOffset, i))
		}
	})

	t.Run("bias and norm vectors are copied to their own offsets", func(t *testing.T) {
		for i := 0; i < 8; i++ {
			assert.Equal(t, float32(i), readF32(layout.WqBiasOffset, i))
			assert.Equal(t, float32(i), readF32(layout.AttnOutputNormWeightOffset, i))
			assert.Equal(t, float32(i), readF32(layout.FFNOutputNormBiasOffset, i))
		}
	})

	t.Run("attention O-projection and FFN down-projection are packed from distinct tensors", func(t *testing.T) {
		assert.NotEqual(t, layout.WoOffset, layout.FFNDownOffset)
	})

	t.Run("a reserved tensor missing from the checkpoint errors", func(t *testing.T) {
		l := absentEncoderLayout()
		l.WkBiasOffset = 0
		l.TotalBytes = 32
		_, err := packEncoderLayerData(ext, 0, l)
		assert.ErrorContains(t, err, "not found")
	})

	t.Run("a tensor that overruns the packed buffer errors", func(t *testing.T) {
		l := absentEncoderLayout()
		l.WqOffset = 0
		l.TotalBytes = 4
		_, err := packEncoderLayerData(ext, 0, l)
		assert.ErrorContains(t, err, "overruns")
	})

	t.Run("unreserved tensors leave the buffer untouched", func(t *testing.T) {
		l := absentEncoderLayout()
		l.TotalBytes = 12
		out, err := packEncoderLayerData(ext, 0, l)
		require.NoError(t, err)
		assert.Equal(t, make([]byte, 12), out)
	})

	t.Run("a size-only tensor info surfaces the dequantize size mismatch", func(t *testing.T) {
		m := mocks.NewMockLayerWeightExtractor(t)
		m.EXPECT().GetTensorInfo("blk.0.attn_q.weight").Return(formats.TensorInfo{Name: "q", SizeInBytes: 8}, true)
		l := absentEncoderLayout()
		l.WqOffset = 0
		l.TotalBytes = 16
		_, err := packEncoderLayerData(m, 0, l)
		assert.ErrorContains(t, err, "size mismatch")
	})
}

func TestComputeEmbeddingLayout(t *testing.T) {
	ext := bertFixtureCheckpoint(t)
	baseCfg := func() formats.ModelConfig {
		cfg := ext.GetModelConfig()
		cfg.EmbeddingDim = 8
		cfg.VocabularySize = 100
		cfg.ContextLength = 32
		cfg.TypeVocabSize = 2
		return cfg
	}

	t.Run("lays out the BERT embedding section", func(t *testing.T) {
		layout, err := computeEmbeddingLayout(ext, baseCfg())
		require.NoError(t, err)

		assert.Equal(t, 8, layout.HiddenDim)
		assert.Equal(t, 100, layout.VocabSize)
		assert.Equal(t, 32, layout.MaxPositionEmbeddings)
		assert.Equal(t, 2, layout.TypeVocabSize)
		assert.Equal(t, int64(0), layout.WordEmbdOffset)
		assert.Equal(t, int64(100*8*4), layout.PositionEmbdOffset)
		assert.Greater(t, layout.TokenTypeEmbdOffset, layout.PositionEmbdOffset)
		assert.Greater(t, layout.EmbdNormWeightOffset, layout.TokenTypeEmbdOffset)
		assert.GreaterOrEqual(t, layout.EmbdNormBiasOffset, int64(0))
		assert.Equal(t, int64(-1), layout.PoolerDenseWeightOffset)
		assert.Equal(t, int64(-1), layout.PoolerDenseBiasOffset)
		assert.Equal(t, int64(-1), layout.RelEmbeddingsOffset)
	})

	t.Run("a zero hidden dim errors", func(t *testing.T) {
		cfg := baseCfg()
		cfg.EmbeddingDim = 0
		_, err := computeEmbeddingLayout(ext, cfg)
		assert.ErrorContains(t, err, "incomplete embedding shape")
	})

	t.Run("a zero vocab size errors", func(t *testing.T) {
		cfg := baseCfg()
		cfg.VocabularySize = 0
		_, err := computeEmbeddingLayout(ext, cfg)
		assert.ErrorContains(t, err, "incomplete embedding shape")
	})

	t.Run("a checkpoint without a word embedding errors", func(t *testing.T) {
		_, err := computeEmbeddingLayout(classifierFixtureCheckpoint(t, 2, 4, false), baseCfg())
		assert.ErrorContains(t, err, "no word/token embedding")
	})

	t.Run("an unset TypeVocabSize defaults to 2", func(t *testing.T) {
		cfg := baseCfg()
		cfg.TypeVocabSize = 0
		layout, err := computeEmbeddingLayout(ext, cfg)
		require.NoError(t, err)
		assert.Equal(t, 2, layout.TypeVocabSize)
	})

	t.Run("relative attention reserves the rel_embd table and its norm", func(t *testing.T) {
		cfg := baseCfg()
		cfg.RelativeAttention = true
		cfg.PositionBuckets = 4
		cfg.NormRelEmbeddings = true
		layout, err := computeEmbeddingLayout(ext, cfg)
		require.NoError(t, err)
		assert.Equal(t, 4, layout.PositionBuckets)
		assert.GreaterOrEqual(t, layout.RelEmbeddingsOffset, int64(0))
		assert.Greater(t, layout.RelEmbdNormWeightOffset, layout.RelEmbeddingsOffset)
		assert.Equal(t, int64(-1), layout.RelEmbdNormBiasOffset, "bias tensor is absent in this fixture")
	})

	t.Run("relative attention without PositionBuckets falls back to the context length", func(t *testing.T) {
		cfg := baseCfg()
		cfg.RelativeAttention = true
		layout, err := computeEmbeddingLayout(ext, cfg)
		require.NoError(t, err)
		assert.Equal(t, 32, layout.PositionBuckets)
		assert.Equal(t, int64(-1), layout.RelEmbdNormWeightOffset)
	})

	t.Run("cfg LayerNormEPS is applied when positive", func(t *testing.T) {
		cfg := baseCfg()
		cfg.LayerNormEPS = 1e-5
		layout, err := computeEmbeddingLayout(ext, cfg)
		require.NoError(t, err)
		assert.InDelta(t, 1e-5, layout.LayerNormEPS, 1e-9)
	})
}

func TestPackEmbeddingData(t *testing.T) {
	ext := bertFixtureCheckpoint(t)
	cfg := ext.GetModelConfig()
	cfg.EmbeddingDim = 8
	cfg.VocabularySize = 100
	cfg.ContextLength = 32
	cfg.TypeVocabSize = 2
	layout, err := computeEmbeddingLayout(ext, cfg)
	require.NoError(t, err)

	t.Run("packs every reserved table into a buffer of TotalBytes", func(t *testing.T) {
		buf, err := packEmbeddingData(ext, layout)
		require.NoError(t, err)
		require.Equal(t, int(layout.TotalBytes), len(buf))

		got := bytesToF32Slice(buf[layout.WordEmbdOffset : layout.WordEmbdOffset+16])
		assert.Equal(t, []float32{0, 1, 2, 3}, got)
		gotNorm := bytesToF32Slice(buf[layout.EmbdNormWeightOffset : layout.EmbdNormWeightOffset+8*4])
		assert.Equal(t, []float32{0, 1, 2, 3, 4, 5, 6, 7}, gotNorm)
	})

	t.Run("a reserved tensor missing from the checkpoint errors", func(t *testing.T) {
		l := absentEmbeddingLayout()
		l.PoolerDenseBiasOffset = 0
		l.TotalBytes = 64
		_, err := packEmbeddingData(ext, l)
		assert.ErrorContains(t, err, "not found")
	})

	t.Run("a tensor that overruns the packed buffer errors", func(t *testing.T) {
		l := absentEmbeddingLayout()
		l.WordEmbdOffset = 0
		l.TotalBytes = 8
		_, err := packEmbeddingData(ext, l)
		assert.ErrorContains(t, err, "overruns")
	})

	t.Run("a layout with nothing reserved packs zeros", func(t *testing.T) {
		l := absentEmbeddingLayout()
		l.TotalBytes = 8
		buf, err := packEmbeddingData(ext, l)
		require.NoError(t, err)
		assert.Equal(t, make([]byte, 8), buf)
	})
}
