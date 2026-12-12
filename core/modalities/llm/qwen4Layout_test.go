package llm

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

func TestQwen4LayerName(t *testing.T) {
	t.Run("prefixes the language model's layer", func(t *testing.T) {
		assert.Equal(t, "model.language_model.layers.7.mlp.gate.weight", qwen4LayerName(7, "mlp.gate.weight"))
	})
}

func TestQwen4BlockScale(t *testing.T) {
	t.Run("scales every element by its 128x128 block", func(t *testing.T) {
		rows, cols := 130, 129
		v := make([]float32, rows*cols)
		for i := range v {
			v[i] = 1
		}
		require.NoError(t, qwen4BlockScale(v, rows, cols, []float32{1, 2, 3, 4}, []uint64{2, 2}))
		assert.Equal(t, float32(1), v[0])
		assert.Equal(t, float32(2), v[128])
		assert.Equal(t, float32(3), v[128*cols])
		assert.Equal(t, float32(4), v[129*cols+128])
	})
	t.Run("refuses a scale of the wrong shape", func(t *testing.T) {
		assert.Error(t, qwen4BlockScale(make([]float32, 4), 2, 2, []float32{1, 2}, []uint64{1, 2}))
	})
}

func TestQwen4PermuteHeadRows(t *testing.T) {
	t.Run("moves grouped head blocks to tiled order after the offset rows", func(t *testing.T) {
		// one column, one row per head, 2 k-heads with 2 v-heads each, after one untouched row
		v := []float32{9, 0, 1, 2, 3}
		qwen4PermuteHeadRows(v, 1, 1, 1, 2, 2)
		assert.Equal(t, []float32{9, 0, 2, 1, 3}, v)
	})
}

func TestQwen4PermuteHeadCols(t *testing.T) {
	t.Run("moves grouped head columns to tiled order in every row", func(t *testing.T) {
		v := []float32{0, 1, 2, 3, 10, 11, 12, 13}
		qwen4PermuteHeadCols(v, 2, 4, 1, 2, 2)
		assert.Equal(t, []float32{0, 2, 1, 3, 10, 12, 11, 13}, v)
	})
}

func TestQwen4ConvTaps(t *testing.T) {
	t.Run("spreads the dilated PLE kernel", func(t *testing.T) {
		cfg := formats.ModelConfig{SSMConvKernel: 4, Qwen4: &formats.Qwen4Config{PLEConvKernel: 4, NgramSize: 3}}
		assert.Equal(t, 10, qwen4ConvTaps(cfg))
	})
	t.Run("keeps a wider DeltaNet kernel", func(t *testing.T) {
		cfg := formats.ModelConfig{SSMConvKernel: 12, Qwen4: &formats.Qwen4Config{PLEConvKernel: 4, NgramSize: 3}}
		assert.Equal(t, 12, qwen4ConvTaps(cfg))
	})
}

func TestQwen4SpreadTaps(t *testing.T) {
	t.Run("a dilated kernel keeps its last tap last", func(t *testing.T) {
		got := qwen4SpreadTaps([]float32{1, 2, 3}, 1, 3, 2, 6)
		assert.Equal(t, []float32{0, 1, 0, 2, 0, 3}, got)
	})
	t.Run("a plain kernel is zero-padded in front, per channel", func(t *testing.T) {
		got := qwen4SpreadTaps([]float32{1, 2, 3, 4}, 2, 2, 1, 3)
		assert.Equal(t, []float32{0, 1, 2, 0, 3, 4}, got)
	})
}

func TestQwen4Scaled(t *testing.T) {
	t.Run("multiplies what the loader reads", func(t *testing.T) {
		v, err := qwen4Scaled(func() ([]float32, error) { return []float32{1, -2}, nil }, 0.25)()
		require.NoError(t, err)
		assert.Equal(t, []float32{0.25, -0.5}, v)
	})
	t.Run("passes the loader's error on", func(t *testing.T) {
		boom := errors.New("boom")
		_, err := qwen4Scaled(func() ([]float32, error) { return nil, boom }, 2)()
		assert.ErrorIs(t, err, boom)
	})
}

func TestQwen4GEMMStore(t *testing.T) {
	t.Run("Q4_K when asked for and the shape allows", func(t *testing.T) {
		assert.Equal(t, qwen4Q4K, qwen4GEMMStore("Q4_K", 512, 2048))
	})
	t.Run("Q8_0 when the shape does not allow Q4_K", func(t *testing.T) {
		assert.Equal(t, qwen4Q8, qwen4GEMMStore("q4_k", 32, 2048))
	})
	t.Run("Q8_0 by default", func(t *testing.T) {
		assert.Equal(t, qwen4Q8, qwen4GEMMStore("", 512, 2048))
	})
}

func TestQwen4EntryBytes(t *testing.T) {
	t.Run("sizes every store", func(t *testing.T) {
		assert.Equal(t, int64(1024), qwen4EntryBytes(qwen4Entry{n: 256, store: qwen4F32}))
		assert.Equal(t, formats.Q8_0BytesForElemCount(256), qwen4EntryBytes(qwen4Entry{n: 256, store: qwen4Q8}))
		assert.Equal(t, formats.Q4_KBytesForElemCount(256), qwen4EntryBytes(qwen4Entry{n: 256, store: qwen4Q4K}))
	})
}

func TestQwen4EntryQuant(t *testing.T) {
	t.Run("names the backend format of every store", func(t *testing.T) {
		assert.Equal(t, backend.QUANT_FP_32, qwen4EntryQuant(qwen4Entry{store: qwen4F32}))
		assert.Equal(t, backend.QUANT_Q_8_0, qwen4EntryQuant(qwen4Entry{store: qwen4Q8}))
		assert.Equal(t, backend.QUANT_Q_4_K, qwen4EntryQuant(qwen4Entry{store: qwen4Q4K}))
	})
}

func TestQwen4Offsets(t *testing.T) {
	t.Run("aligns every entry", func(t *testing.T) {
		offs, total := qwen4Offsets([]qwen4Entry{{n: 3, store: qwen4F32}, {n: 65, store: qwen4F32}})
		assert.Equal(t, []int64{0, inklingAlign}, offs)
		assert.Equal(t, int64(inklingAlign+(260+inklingAlign-1)/inklingAlign*inklingAlign), total)
	})
}

func TestQwen4GraphConfig(t *testing.T) {
	t.Run("carries the architecture facts", func(t *testing.T) {
		cfg := formats.ModelConfig{
			EmbeddingDim: 2048, HeadCount: 16, KVHeadCount: 2, HeadDim: 256, RopeTheta: 1e7,
			SSMTimeStepRank: 32, SSMGroupCount: 16, SSMStateSize: 128, SSMConvKernel: 4,
			RoutedExperts: 256, RoutedExpertsUsed: 8, RoutedExpertFF: 512, SharedExpertFF: 512, RMSNormEPS: 1e-6,
			LayerIsLinearAttn: []bool{true, false}, LayerRotaryDims: []uint32{64, 64},
			Qwen4: &formats.Qwen4Config{HCCount: 4, HCLowRank: 256, PLELayers: []int{1}, PLEEmbedDim: 2048,
				PLEConvKernel: 4, NgramSize: 3, IndexerHeads: 4, IndexerHeadDim: 128, IndexerBudget: 2048, IndexerCompress: 4},
		}
		c := qwen4GraphConfig(cfg)
		assert.Equal(t, 2048, c.HiddenDim)
		assert.Equal(t, 4, c.Streams)
		assert.Equal(t, 256, c.LowRank)
		assert.Equal(t, 64, c.RotaryDim)
		assert.Equal(t, 32, c.NumVHeads)
		assert.Equal(t, 16, c.NumKHeads)
		assert.Equal(t, 10, c.ConvTaps)
		assert.Equal(t, []int{1}, c.PLELayers)
		assert.Equal(t, [4]int{4, 128, 2048, 4}, [4]int{c.IndexerHeads, c.IndexerHeadDim, c.IndexerBudget, c.IndexerCompress})
	})
}

func TestQwen4Slice(t *testing.T) {
	load := func() ([]float32, error) { return []float32{1, 2, 3, 4, 5}, nil }

	t.Run("keeps the range", func(t *testing.T) {
		v, err := qwen4Slice(load, 1, 4)()
		require.NoError(t, err)
		assert.Equal(t, []float32{2, 3, 4}, v)
	})

	t.Run("a range past the values is an error", func(t *testing.T) {
		_, err := qwen4Slice(load, 3, 6)()
		require.Error(t, err)
	})

	t.Run("a failing load passes its error on", func(t *testing.T) {
		_, err := qwen4Slice(func() ([]float32, error) { return nil, assert.AnError }, 0, 1)()
		require.ErrorIs(t, err, assert.AnError)
	})
}

func TestQwen4Read(t *testing.T) {
	f := newFakeQwen4Checkpoint()
	name := qwen4LayerName(1, "self_attn.q_norm.weight")

	t.Run("reads an fp32 tensor", func(t *testing.T) {
		v, err := qwen4Read(f, name, 32)
		require.NoError(t, err)
		assert.Equal(t, f.values(name), v)
	})

	t.Run("a missing tensor is an error", func(t *testing.T) {
		_, err := qwen4Read(f, "nope", 1)
		require.Error(t, err)
	})

	t.Run("a tensor of another size is an error", func(t *testing.T) {
		_, err := qwen4Read(f, name, 31)
		require.Error(t, err)
	})

	t.Run("FP8 is scaled by its block scales", func(t *testing.T) {
		g := newFakeQwen4Checkpoint()
		g.tensors["w.weight"] = formats.TensorInfo{Name: "w.weight", Dims: []uint64{2, 2}, Type: safetensors.TYPE_F_8_E_4_M_3, Data: []byte{0x38, 0x40, 0xb8, 0x00}}
		g.put("w.weight_scale_inv", 1)
		g.tensors["w.weight_scale_inv"] = formats.TensorInfo{Name: "w.weight_scale_inv", Dims: []uint64{1, 1}, Data: formats.Float32SliceToBytes([]float32{3})}
		v, err := qwen4Read(g, "w.weight", 4)
		require.NoError(t, err)
		assert.Equal(t, []float32{3, 6, -3, 0}, v)
	})
}

func TestQwen4LayerPlan(t *testing.T) {
	f := newFakeQwen4Checkpoint()
	roles := func(l int) map[string]bool {
		plan, err := qwen4LayerPlan(f, l, f.cfg, "q8_0")
		require.NoError(t, err)
		out := map[string]bool{}
		for _, e := range plan {
			assert.False(t, out[e.role], "role %s twice", e.role)
			out[e.role] = true
		}
		return out
	}

	t.Run("a linear layer holds the DeltaNet, its PLE and the output mixer", func(t *testing.T) {
		r := roles(0)
		for _, want := range []string{"ssm_qkv", "ssm_conv", "ple_key", "ple_conv", "out_hc_down", "shexp_gate_inp"} {
			assert.True(t, r[want], want)
		}
		assert.False(t, r["attn_q"])
	})

	t.Run("a full-attention layer holds the attention and the split indexer", func(t *testing.T) {
		r := roles(1)
		for _, want := range []string{"attn_q", "attn_output", "idx_q", "idx_k", "idx_q_norm", "idx_k_norm"} {
			assert.True(t, r[want], want)
		}
		assert.False(t, r["ssm_qkv"] || r["out_hc_down"] || r["ple_key"])
	})

	t.Run("a config without the Qwen4 section is an error", func(t *testing.T) {
		cfg := f.cfg
		cfg.Qwen4 = nil
		_, err := qwen4LayerPlan(f, 0, cfg, "q8_0")
		require.Error(t, err)
	})
}

func TestComputeQwen4LayerLayout(t *testing.T) {
	f := newFakeQwen4Checkpoint()

	t.Run("places every role of the plan inside the blob", func(t *testing.T) {
		lay, err := computeQwen4LayerLayout(f, 1, f.cfg, "q8_0")
		require.NoError(t, err)
		plan, err := qwen4LayerPlan(f, 1, f.cfg, "q8_0")
		require.NoError(t, err)
		_, total := qwen4Offsets(plan)
		assert.Equal(t, total, lay.TotalBytes)
		assert.Len(t, lay.Extra, len(plan))
		assert.False(t, lay.IsLinearAttn)
		assert.Equal(t, 16, lay.RotaryDim)
		for _, e := range plan {
			assert.Less(t, lay.ExtraOffset(e.role), lay.TotalBytes, e.role)
		}
	})

	t.Run("marks a linear layer", func(t *testing.T) {
		lay, err := computeQwen4LayerLayout(f, 0, f.cfg, "q8_0")
		require.NoError(t, err)
		assert.True(t, lay.IsLinearAttn)
	})
}

func TestPackQwen4LayerData(t *testing.T) {
	f := newFakeQwen4Checkpoint()
	lay, err := computeQwen4LayerLayout(f, 1, f.cfg, "q8_0")
	require.NoError(t, err)

	t.Run("an fp32 role lands at its offset unchanged", func(t *testing.T) {
		blob, err := packQwen4LayerData(f, 1, f.cfg, lay, "q8_0")
		require.NoError(t, err)
		require.Len(t, blob, int(lay.TotalBytes))
		off := lay.ExtraOffset("idx_k_norm")
		want := formats.Float32SliceToBytes(f.values(qwen4LayerName(1, "self_attn.indexer.k_layernorm.weight")))
		assert.Equal(t, want, blob[off:off+int64(len(want))])
	})

	t.Run("a layout of another size is an error", func(t *testing.T) {
		l := lay
		l.TotalBytes++
		_, err := packQwen4LayerData(f, 1, f.cfg, l, "q8_0")
		require.Error(t, err)
	})

	t.Run("a missing tensor names its role", func(t *testing.T) {
		g := newFakeQwen4Checkpoint()
		delete(g.tensors, qwen4LayerName(1, "self_attn.indexer.index_qk_proj.weight"))
		_, err := packQwen4LayerData(g, 1, g.cfg, lay, "q8_0")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "idx_q")
	})
}
