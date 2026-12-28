package gguf

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats"
)

// q4eLoad is a loader of fixed values.
func q4eLoad(v ...float32) func() ([]float32, error) {
	return func() ([]float32, error) { return append([]float32(nil), v...), nil }
}

// q4eView is a view over a first file of the given tensors and metadata.
func q4eView(t *testing.T, meta map[string]any, tensors ...syntheticTensor) *Qwen4Exp {
	t.Helper()
	if meta == nil {
		meta = map[string]any{}
	}
	meta["general.architecture"] = qwen4ExpArch
	r := parseSynthetic(t, meta, tensors)
	return &Qwen4Exp{main: r, cfg: formats.ModelConfig{RoutedExperts: 2, EmbeddingDim: 32, VocabularySize: 2}, tensors: map[string]func() (formats.TensorInfo, error){}}
}

func TestIsQwen4Exp(t *testing.T) {
	t.Run("tells the architecture apart", func(t *testing.T) {
		assert.True(t, IsQwen4Exp(parseSynthetic(t, map[string]any{"general.architecture": "qwen4exp"}, nil)))
		assert.False(t, IsQwen4Exp(parseSynthetic(t, map[string]any{"general.architecture": "qwen35moe"}, nil)))
	})
}

func TestOpenQwen4Exp(t *testing.T) {
	t.Run("refuses another architecture", func(t *testing.T) {
		_, err := OpenQwen4Exp(parseSynthetic(t, map[string]any{"general.architecture": "llama"}, nil))
		assert.ErrorContains(t, err, "not the qwen4exp architecture")
	})
	t.Run("refuses metadata without the model shape", func(t *testing.T) {
		_, err := OpenQwen4Exp(parseSynthetic(t, map[string]any{"general.architecture": "qwen4exp"}, nil))
		assert.ErrorContains(t, err, "metadata")
	})
}

func TestQwen4ExpConfig(t *testing.T) {
	meta := func() map[string]any {
		return map[string]any{
			"general.architecture": "qwen4exp", "tokenizer.ggml.tokens": []string{"a", "b", "c"},
			"qwen4exp.block_count": uint32(3), "qwen4exp.nextn_predict_layers": uint32(1),
			"qwen4exp.embedding_length": uint32(32), "qwen4exp.attention.key_length": uint32(16),
			"qwen4exp.rope.dimension_count": uint32(4), "qwen4exp.ssm.time_step_rank": uint32(4),
			"qwen4exp.ssm.group_count": uint32(2), "qwen4exp.attention.recurrent_layers": []bool{true, false, true},
			"qwen4exp.attention.compress_ratios": []uint32{0, 4, 0}, "qwen4exp.ple.layers": []uint32{1},
			"qwen4exp.ple.eos_token_id": uint32(2), "qwen4exp.ple.ngram_size": uint32(3),
			"qwen4exp.ple.heads_per_ngram": uint32(2), "qwen4exp.embedding_length_per_layer_input": uint32(8),
		}
	}
	t.Run("reads the model without the MTP block", func(t *testing.T) {
		cfg, err := qwen4ExpConfig(parseSynthetic(t, meta(), nil))
		require.NoError(t, err)
		assert.Equal(t, "qwen4", cfg.Architecture)
		assert.Equal(t, uint32(2), cfg.BlockCount)
		assert.Equal(t, []bool{true, false}, cfg.LayerIsLinearAttn)
		assert.Equal(t, []bool{true, true}, cfg.LayerIsMoE)
		assert.Equal(t, float32(0.25), cfg.PartialRotaryFactor)
		assert.Equal(t, 4, cfg.Qwen4.IndexerCompress)
		assert.Equal(t, 32, cfg.Qwen4.PLEEmbedDim)
		assert.Equal(t, []int{1}, cfg.Qwen4.PLELayers)
		assert.Equal(t, uint32(3), cfg.VocabularySize)
		assert.Equal(t, float32(1e-6), cfg.RMSNormEPS)
	})
	t.Run("refuses a per-layer embedding past the last layer", func(t *testing.T) {
		m := meta()
		m["qwen4exp.ple.layers"] = []uint32{2}
		_, err := qwen4ExpConfig(parseSynthetic(t, m, nil))
		assert.ErrorContains(t, err, "outside")
	})
	t.Run("takes a compression ratio only once", func(t *testing.T) {
		m := meta()
		m["qwen4exp.attention.compress_ratios"] = []uint32{4, 8}
		_, err := qwen4ExpConfig(parseSynthetic(t, m, nil))
		assert.ErrorContains(t, err, "another layer by 4")
	})
	t.Run("refuses an indexer without a compression ratio", func(t *testing.T) {
		m := meta()
		m["qwen4exp.attention.compress_ratios"] = []uint32{0, 0}
		m["qwen4exp.attention.indexer.head_count"] = uint32(2)
		_, err := qwen4ExpConfig(parseSynthetic(t, m, nil))
		assert.ErrorContains(t, err, "no compression ratio")
	})
	t.Run("refuses value heads that do not group", func(t *testing.T) {
		m := meta()
		m["qwen4exp.ssm.time_step_rank"] = uint32(3)
		_, err := qwen4ExpConfig(parseSynthetic(t, m, nil))
		assert.ErrorContains(t, err, "metadata")
	})
}

func TestQwen4Exp_build(t *testing.T) {
	t.Run("names every missing source", func(t *testing.T) {
		r := parseSynthetic(t, map[string]any{"general.architecture": "qwen4exp"}, nil)
		q := &Qwen4Exp{main: r, cfg: formats.ModelConfig{EmbeddingDim: 4, VocabularySize: 2, SSMGroupCount: 1, Qwen4: &formats.Qwen4Config{HCCount: 1, HCLowRank: 1}},
			tensors: map[string]func() (formats.TensorInfo, error){}}
		err := q.build()
		assert.ErrorContains(t, err, "output_hc_norm.weight is missing")
		assert.ErrorContains(t, err, "token_embd.weight is missing")
	})
}

func TestFwht(t *testing.T) {
	t.Run("is its own inverse up to the length", func(t *testing.T) {
		x := []float32{1, 2, 3, 4}
		fwht(x)
		assert.Equal(t, []float32{10, -2, -4, 0}, x)
		fwht(x)
		assert.Equal(t, []float32{4, 8, 12, 16}, x)
	})
}

func TestUnfoldRows(t *testing.T) {
	t.Run("undoes W_f = W D H block by block", func(t *testing.T) {
		w := []float32{1, 2, 3, 4, 5, 6, 7, 8}
		signs := []float32{1, -1, -1, 1}
		f := append([]float32(nil), w...)
		for r := 0; r < 2; r++ { // fold: W D, then H per block of 2, normalized
			row := f[4*r : 4*r+4]
			for i := range row {
				row[i] *= signs[i]
			}
			for b := 0; b < 4; b += 2 {
				fwht(row[b : b+2])
			}
			for i := range row {
				row[i] /= float32(math.Sqrt2)
			}
		}
		unfoldRows(f, 4, 2, signs)
		assert.InDeltaSlice(t, w, f, 1e-5)
	})
}

func TestElems(t *testing.T) {
	t.Run("multiplies the dims", func(t *testing.T) {
		assert.Equal(t, 24, elems([]uint64{2, 3, 4}))
		assert.Equal(t, 1, elems(nil))
	})
}

func TestQwen4Exp_need(t *testing.T) {
	q := q4eView(t, nil, syntheticTensor{Name: "a", Dims: []uint64{4, 2}, Type: 0, Data: f32Bytes(make([]float32, 8)...)})
	t.Run("accepts the right count and any type", func(t *testing.T) {
		assert.NoError(t, q.need("a", 0, 8))
	})
	t.Run("refuses a missing tensor, a wrong type or count", func(t *testing.T) {
		assert.ErrorContains(t, q.need("b", 0, 8), "missing")
		assert.ErrorContains(t, q.need("a", 8, 8), "ggml type")
		assert.ErrorContains(t, q.need("a", 0, 9), "holds 8")
	})
	t.Run("refuses a fold without a fitting sign vector", func(t *testing.T) {
		q.rot = &formats.Hadamard{Folded: map[string]bool{"a": true}, Blocks: map[string]int{"a": 4}, Signs: map[int][]float32{}}
		t.Cleanup(func() { q.rot = nil })
		assert.ErrorContains(t, q.need("a", 0, 8), "sign vector")
	})
}

func TestQwen4Exp_stored(t *testing.T) {
	q := q4eView(t, nil, syntheticTensor{Name: "a", Dims: []uint64{2, 1}, Type: 0, Data: f32Bytes(3, 1)})
	t.Run("keeps the type and the bytes", func(t *testing.T) {
		ti, err := q.stored("a")()
		require.NoError(t, err)
		assert.Equal(t, uint32(0), ti.Type)
		assert.Equal(t, f32Bytes(3, 1), ti.Data)
	})
	t.Run("refuses a folded tensor, which nobody would turn back", func(t *testing.T) {
		q.rot = &formats.Hadamard{Folded: map[string]bool{"a": true}}
		t.Cleanup(func() { q.rot = nil })
		_, err := q.stored("a")()
		assert.ErrorContains(t, err, "folded")
	})
}

func TestQwen4Exp_Reader(t *testing.T) {
	t.Run("is the parsed file", func(t *testing.T) {
		q := q4eView(t, nil)
		assert.Same(t, q.main, q.Reader())
	})
}

func TestQwen4Exp_Tiered(t *testing.T) {
	stack := func(typ uint32, size int) *Qwen4Exp {
		return q4eView(t, nil, syntheticTensor{Name: "blk.0.ffn_down_exps.weight", Dims: []uint64{512, 1, 1}, Type: typ, Data: make([]byte, size)})
	}
	t.Run("ternary stacks are", func(t *testing.T) {
		assert.True(t, stack(formats.GGML_TYPE_T3_2, 108).Tiered())
	})
	t.Run("ordinary stacks are not", func(t *testing.T) {
		assert.False(t, stack(0, 2048).Tiered())
	})
}

func TestQwen4Exp_dense(t *testing.T) {
	q := q4eView(t, nil, syntheticTensor{Name: "a", Dims: []uint64{2, 1}, Type: 0, Data: f32Bytes(3, 1)})
	t.Run("reads the stored values", func(t *testing.T) {
		v, err := q.dense("a")()
		require.NoError(t, err)
		assert.Equal(t, []float32{3, 1}, v)
	})
	t.Run("undoes the fold of a folded weight", func(t *testing.T) {
		q.rot = &formats.Hadamard{Folded: map[string]bool{"a": true}, Blocks: map[string]int{"a": 2}, Signs: map[int][]float32{2: {1, -1}}}
		t.Cleanup(func() { q.rot = nil })
		v, err := q.dense("a")()
		require.NoError(t, err)
		assert.InDeltaSlice(t, []float32{4 / math.Sqrt2, -2 / math.Sqrt2}, v, 1e-6)
	})
}

func TestQwen4Exp_f32(t *testing.T) {
	q := &Qwen4Exp{}
	t.Run("makes an fp32 tensor of the dims", func(t *testing.T) {
		ti, err := q.f32(q4eLoad(1, 2), 2, 1)()
		require.NoError(t, err)
		assert.Equal(t, []uint64{2, 1}, ti.Dims)
		assert.Equal(t, f32Bytes(1, 2), ti.Data)
	})
	t.Run("refuses values that do not fill the dims", func(t *testing.T) {
		_, err := q.f32(q4eLoad(1, 2), 3)()
		assert.Error(t, err)
	})
}

func TestQwen4Exp_minusOne(t *testing.T) {
	t.Run("subtracts the conversion's one", func(t *testing.T) {
		v, err := (&Qwen4Exp{}).minusOne(q4eLoad(1, 1.5))()
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 0.5}, v)
	})
}

func TestQwen4Exp_aLog(t *testing.T) {
	t.Run("inverts A = -exp(A_log)", func(t *testing.T) {
		v, err := (&Qwen4Exp{}).aLog(q4eLoad(-1, float32(-math.E)))()
		require.NoError(t, err)
		assert.InDeltaSlice(t, []float32{0, 1}, v, 1e-6)
	})
}

func TestQwen4Exp_rows(t *testing.T) {
	t.Run("keeps a row range", func(t *testing.T) {
		v, err := (&Qwen4Exp{}).rows(q4eLoad(1, 2, 3, 4, 5, 6), 2, 1, 3)()
		require.NoError(t, err)
		assert.Equal(t, []float32{3, 4, 5, 6}, v)
	})
}

func TestQwen4Exp_concat(t *testing.T) {
	t.Run("stacks the rows", func(t *testing.T) {
		v, err := (&Qwen4Exp{}).concat(q4eLoad(1), q4eLoad(2, 3))()
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3}, v)
	})
}

func TestQwen4Exp_untile(t *testing.T) {
	t.Run("moves tiled head blocks back to grouped order behind an offset", func(t *testing.T) {
		// 1 leading row, then 2 key groups x 2 repeats of one row each, tiled: j*nk+kh = [k0j0, k1j0, k0j1, k1j1]
		v, err := (&Qwen4Exp{}).untile(q4eLoad(9, 0, 1, 2, 3), 1, 1, 1, 2, 2)()
		require.NoError(t, err)
		// grouped kh*rep+j = [k0j0, k0j1, k1j0, k1j1] = tiled [0, 2, 1, 3]
		assert.Equal(t, []float32{9, 0, 2, 1, 3}, v)
	})
}

func TestQwen4Exp_untileCols(t *testing.T) {
	t.Run("moves tiled head columns back in every row", func(t *testing.T) {
		v, err := (&Qwen4Exp{}).untileCols(q4eLoad(0, 1, 2, 3, 4, 5, 6, 7), 2, 4, 1, 2, 2)()
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 2, 1, 3, 4, 6, 5, 7}, v)
	})
}

func TestMetadataInt64s(t *testing.T) {
	r := parseSynthetic(t, map[string]any{"a": []int64{1 << 40, -3}, "s": "x", "f": []float32{1}}, nil)
	t.Run("reads 64-bit integers", func(t *testing.T) {
		v, err := metadataInt64s(r, "a")
		require.NoError(t, err)
		assert.Equal(t, []int64{1 << 40, -3}, v)
	})
	t.Run("refuses a missing key, a scalar or floats", func(t *testing.T) {
		for _, k := range []string{"none", "s", "f"} {
			_, err := metadataInt64s(r, k)
			assert.Error(t, err, k)
		}
	})
}

func TestQwen4Exp_pleTable(t *testing.T) {
	meta := map[string]any{"qwen4exp.ple.layer_multipliers": []int64{3}, "qwen4exp.ple.head_vocab_sizes": []int64{5}, "qwen4exp.ple.head_offsets": []int64{0}}
	table := syntheticTensor{Name: "per_layer_token_embd.weight", Dims: []uint64{32, 2}, Type: 8, Data: make([]byte, 68)}
	t.Run("serves the hash constants, a unit scale and the Q8_0 table", func(t *testing.T) {
		q := q4eView(t, meta, table)
		require.NoError(t, q.pleTable("p."))
		ti, ok := q.GetTensorInfo("p.layer_multipliers")
		require.True(t, ok)
		assert.Equal(t, uint32(28), ti.Type)
		assert.Equal(t, int64(3), int64(binary.LittleEndian.Uint64(ti.Data)))
		ti, ok = q.GetTensorInfo("p.ngram_embedding.weight_scale")
		require.True(t, ok)
		assert.Equal(t, f32Bytes(1), ti.Data)
		ti, ok = q.GetTensorInfo("p.ngram_embedding.shard_0.weight")
		require.True(t, ok)
		assert.Equal(t, []uint64{2, 32}, ti.Dims, "rows first, as the safetensors shards")
		assert.Equal(t, uint32(8), ti.Type)
	})
	t.Run("serves a table of any type as stored", func(t *testing.T) {
		table.Type, table.Data = 0, make([]byte, 256)
		q := q4eView(t, meta, table)
		require.NoError(t, q.pleTable("p."))
		ti, ok := q.GetTensorInfo("p.ngram_embedding.shard_0.weight")
		require.True(t, ok)
		assert.Equal(t, uint32(0), ti.Type)
		assert.Len(t, ti.Data, 256)
	})
}

func TestQwen4Exp_GetTensorInfo(t *testing.T) {
	q := &Qwen4Exp{tensors: map[string]func() (formats.TensorInfo, error){
		"ok":  func() (formats.TensorInfo, error) { return formats.TensorInfo{Dims: []uint64{1}}, nil },
		"bad": func() (formats.TensorInfo, error) { return formats.TensorInfo{}, assert.AnError },
	}}
	t.Run("builds a known tensor under its name", func(t *testing.T) {
		ti, ok := q.GetTensorInfo("ok")
		assert.True(t, ok)
		assert.Equal(t, "ok", ti.Name)
	})
	t.Run("an unknown or unbuildable tensor is missing", func(t *testing.T) {
		_, ok := q.GetTensorInfo("none")
		assert.False(t, ok)
		_, ok = q.GetTensorInfo("bad")
		assert.False(t, ok)
	})
}

func TestQwen4Exp_ExpertRotation(t *testing.T) {
	t.Run("only when the experts are folded", func(t *testing.T) {
		q := &Qwen4Exp{}
		assert.Nil(t, q.ExpertRotation())
		q.rot = &formats.Hadamard{Block: 4, Widths: []int{4}, Signs: map[int][]float32{4: {1, 1, 1, 1}}, Folded: map[string]bool{"blk.0.attn_q.weight": true}}
		assert.Nil(t, q.ExpertRotation())
		q.rot.Folded["blk.0.ffn_down_exps.weight"] = true
		r := q.ExpertRotation()
		require.NotNil(t, r)
		assert.Equal(t, 4, r.Block)
		assert.Equal(t, []int{4}, r.Widths)
	})
}

// q4eExperts is layer 0 of 2 experts: expert 0 in the lo stacks, expert 1 in the hi stacks, each matrix one T3_2 row
// (one 108-byte block) whose first byte names it.
func q4eExperts() []syntheticTensor {
	stack := func(name string, b byte) syntheticTensor {
		row := make([]byte, 108)
		row[0] = b
		return syntheticTensor{Name: name, Dims: []uint64{512, 1, 1}, Type: 67, Data: row}
	}
	maps := func(name string, v ...float32) syntheticTensor {
		return syntheticTensor{Name: name, Dims: []uint64{2}, Type: 0, Data: f32Bytes(v...)}
	}
	return []syntheticTensor{
		stack("blk.0.ffn_gate_exps.weight", 1), stack("blk.0.ffn_up_exps.weight", 2), stack("blk.0.ffn_down_exps.weight", 3),
		stack("blk.0.ffn_gate_exps_hi.weight", 4), stack("blk.0.ffn_up_exps_hi.weight", 5), stack("blk.0.ffn_down_exps_hi.weight", 6),
		maps("blk.0.ffn_gu_map_lo.weight", 0, -1), maps("blk.0.ffn_gu_map_hi.weight", -1, 0),
		maps("blk.0.ffn_down_map_lo.weight", 0, -1), maps("blk.0.ffn_down_map_hi.weight", -1, 0),
	}
}

func TestQwen4Exp_Expert(t *testing.T) {
	q := q4eView(t, nil, q4eExperts()...)
	t.Run("finds each expert's matrices in its stack", func(t *testing.T) {
		x, err := q.Expert(0, 0)
		require.NoError(t, err)
		assert.Equal(t, [3]byte{1, 2, 3}, [3]byte{x.Gate[0], x.Up[0], x.Down[0]})
		assert.Len(t, x.Gate, 108)
		assert.Equal(t, uint32(67), x.GateUpType)
		x, err = q.Expert(0, 1)
		require.NoError(t, err)
		assert.Equal(t, [3]byte{4, 5, 6}, [3]byte{x.Gate[0], x.Up[0], x.Down[0]})
	})
	t.Run("refuses a layer without stacks", func(t *testing.T) {
		_, err := q.Expert(1, 0)
		assert.Error(t, err)
	})
}

func TestQwen4Exp_expertMatrix(t *testing.T) {
	q := q4eView(t, nil, q4eExperts()...)
	t.Run("returns the type and the row's bytes", func(t *testing.T) {
		typ, b, err := q.expertMatrix(0, 1, "down", "down")
		require.NoError(t, err)
		assert.Equal(t, uint32(67), typ)
		assert.Equal(t, byte(6), b[0])
		assert.Len(t, b, 108)
	})
}

func TestQwen4Exp_expertRow(t *testing.T) {
	t.Run("reads the map, and a layer without maps keeps every expert in lo", func(t *testing.T) {
		q := q4eView(t, nil, q4eExperts()...)
		r, err := q.expertRow(0, 1, "gu", "hi")
		require.NoError(t, err)
		assert.Equal(t, 0, r)
		r, err = q.expertRow(0, 1, "gu", "lo")
		require.NoError(t, err)
		assert.Equal(t, -1, r)
		r, err = q.expertRow(5, 1, "gu", "lo")
		require.NoError(t, err)
		assert.Equal(t, 1, r)
		r, err = q.expertRow(5, 1, "gu", "hi")
		require.NoError(t, err)
		assert.Equal(t, -1, r)
	})
	t.Run("refuses a fractional entry", func(t *testing.T) {
		q := q4eView(t, nil, syntheticTensor{Name: "blk.0.ffn_gu_map_lo.weight", Dims: []uint64{2}, Type: 0, Data: f32Bytes(0.5, 1)})
		_, err := q.expertRow(0, 0, "gu", "lo")
		assert.Error(t, err)
	})
}

// q4eU27 is one U27_1 row of 128 values whose codes are all zero and whose scale is d (fp16 bits).
func q4eU27(d uint16) []byte {
	b := make([]byte, 80)
	binary.LittleEndian.PutUint16(b, d)
	return b
}

func TestQwen4Exp_tokenEmbd(t *testing.T) {
	t.Run("serves the U27_1 embedding as Q8_0 of the same scale", func(t *testing.T) {
		q := q4eView(t, nil, syntheticTensor{Name: "token_embd.weight", Dims: []uint64{128, 1}, Type: 66, Data: q4eU27(0x3C00)})
		ti, err := q.tokenEmbd()
		require.NoError(t, err)
		assert.Equal(t, uint32(8), ti.Type)
		require.Len(t, ti.Data, 4*34)
		for b := 0; b < 4; b++ {
			assert.Equal(t, uint16(0x3C00), binary.LittleEndian.Uint16(ti.Data[34*b:]))
		}
	})
}

func TestQwen4Exp_output(t *testing.T) {
	perm := make([]byte, 8)
	binary.LittleEndian.PutUint32(perm, 1)
	binary.LittleEndian.PutUint32(perm[4:], 0)
	hi := make([]byte, 108)
	binary.LittleEndian.PutUint16(hi, 0x4000)
	tensors := []syntheticTensor{
		{Name: "output_hi.weight", Dims: []uint64{128, 1}, Type: 68, Data: hi},
		{Name: "output_lo.weight", Dims: []uint64{128, 1}, Type: 66, Data: q4eU27(0x3C00)},
		{Name: "output_inv_perm", Dims: []uint64{2}, Type: 26, Data: perm},
	}
	t.Run("stacks hi over lo and orders the rows by the vocabulary", func(t *testing.T) {
		q := q4eView(t, nil, tensors...)
		q.cfg.EmbeddingDim = 128
		ti, err := q.output()
		require.NoError(t, err)
		assert.Equal(t, []uint64{128, 2}, ti.Dims)
		assert.Equal(t, uint16(0x3C00), binary.LittleEndian.Uint16(ti.Data), "token 0 is the lo row")
		assert.Equal(t, uint16(0x4000), binary.LittleEndian.Uint16(ti.Data[4*34:]), "token 1 is the hi row")
	})
	t.Run("refuses a permutation outside the vocabulary", func(t *testing.T) {
		binary.LittleEndian.PutUint32(perm, 7)
		q := q4eView(t, nil, tensors...)
		q.cfg.EmbeddingDim = 128
		_, err := q.output()
		assert.ErrorContains(t, err, "outside the vocabulary")
	})
}
