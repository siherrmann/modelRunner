package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
	"math/rand"
	"strings"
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
	for name, c := range map[string]struct {
		key  string
		val  any
		want string
	}{
		"refuses broken Hadamard metadata":          {"prism.hadamard.transform", "dct", `unsupported transform "dct"`},
		"refuses an inverse-rotated embedding":      {"prism.hadamard.inverse_weight_names", []string{"token_embd.weight"}, "inverse-rotated token embedding"},
		"refuses a per-layer embedding without EOS": {"qwen4exp.ple.eos_token_id", nil, "no ple.eos_token_id"},
	} {
		t.Run(name, func(t *testing.T) {
			m := newQ4eModel("blk.1.attn_output.weight")
			if c.val == nil {
				delete(m.meta, c.key)
			} else {
				m.meta[c.key] = c.val
			}
			_, err := OpenQwen4Exp(parseSynthetic(t, m.meta, m.gguf))
			assert.ErrorContains(t, err, c.want)
		})
	}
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
	for name, folded := range map[string][]string{
		"undoes the conversion of every tensor": nil,
		"undoes the conversion and the fold of every tensor": {
			"blk.1.attn_output.weight", "blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight", "blk.1.indexer.q_proj.weight", "blk.0.ffn_gate_inp.weight",
		},
	} {
		t.Run(name, func(t *testing.T) {
			m := newQ4eModel(folded...)
			r := parseSynthetic(t, m.meta, m.gguf)
			q, err := OpenQwen4Exp(r)
			require.NoError(t, err)
			assert.False(t, q.Tiered())
			for name, want := range m.want {
				ti, ok := q.GetTensorInfo(name)
				require.True(t, ok, name)
				assert.Equal(t, want.dims, ti.Dims, name)
				require.Equal(t, uint32(0), ti.Type, name)
				got := make([]float32, len(ti.Data)/4)
				require.NoError(t, formats.DequantizeTensor(ti, formats.Float32SliceToBytes(got)))
				assert.InDeltaSlice(t, want.vals, got, 1e-5, name)
			}
			for _, name := range []string{"token_embd.weight", "output.weight", "blk.0.ffn_gate_exps.weight", "blk.1.ffn_down_exps.weight"} {
				ti, ok := q.GetTensorInfo(name)
				require.True(t, ok, name)
				assert.Equal(t, r.Tensors()[name].Data, ti.Data, "%s is served as stored", name)
			}
		})
	}
	t.Run("names the source that is missing, whichever it is", func(t *testing.T) {
		m := newQ4eModel()
		for _, x := range m.gguf {
			_, err := OpenQwen4Exp(parseSynthetic(t, m.meta, m.without([]string{x.Name})))
			assert.ErrorContains(t, err, x.Name)
		}
	})
	t.Run("names missing hash constants of the per-layer embedding", func(t *testing.T) {
		m := newQ4eModel()
		delete(m.meta, "qwen4exp.ple.head_offsets")
		_, err := OpenQwen4Exp(parseSynthetic(t, m.meta, m.gguf))
		assert.ErrorContains(t, err, "qwen4exp.ple.head_offsets is missing")
	})
	t.Run("checks every ternary expert", func(t *testing.T) {
		m := newQ4eModel()
		var plain []string
		var stacks []syntheticTensor
		for l := 0; l < 2; l++ {
			for i, proj := range []string{"gate", "up", "down"} {
				name := fmt.Sprintf("blk.%d.ffn_%s_exps.weight", l, proj)
				plain = append(plain, name)
				data := make([]byte, 2*108)
				data[108] = byte(10*l + i + 1) // names the matrix of expert 1
				stacks = append(stacks, syntheticTensor{Name: name, Dims: []uint64{512, 1, 2}, Type: formats.GGML_TYPE_T3_2, Data: data})
			}
		}
		q, err := OpenQwen4Exp(parseSynthetic(t, m.meta, m.without(plain, stacks...)))
		require.NoError(t, err)
		assert.True(t, q.Tiered())
		x, err := q.Expert(1, 1)
		require.NoError(t, err)
		assert.Equal(t, [3]byte{11, 12, 13}, [3]byte{x.Gate[0], x.Up[0], x.Down[0]})
		_, ok := q.GetTensorInfo("blk.0.ffn_gate_exps.weight")
		assert.False(t, ok, "ternary experts are read one by one")

		stacks[4].Dims, stacks[4].Data = []uint64{512, 1, 1}, stacks[4].Data[:108]
		_, err = OpenQwen4Exp(parseSynthetic(t, m.meta, m.without(plain, stacks...)))
		assert.ErrorContains(t, err, "layer 1 expert 1: blk.1.ffn_up_exps.weight has no row 1")
	})
	t.Run("puts a split head back into vocabulary order", func(t *testing.T) {
		m := newQ4eModel()
		hi := make([]byte, 108) // one block of 128 values: 4 rows
		binary.LittleEndian.PutUint16(hi, 0x4000)
		perm := make([]byte, 4*q4eV)
		for v := 0; v < q4eV; v++ {
			binary.LittleEndian.PutUint32(perm[4*v:], uint32((v*3)%q4eV))
		}
		q, err := OpenQwen4Exp(parseSynthetic(t, m.meta, m.without([]string{"output.weight"},
			syntheticTensor{Name: "output_hi.weight", Dims: []uint64{q4eH, 4}, Type: formats.GGML_TYPE_U81_1, Data: hi},
			syntheticTensor{Name: "output_lo.weight", Dims: []uint64{q4eH, 4}, Type: formats.GGML_TYPE_U27_1, Data: q4eU27(0x3C00)},
			syntheticTensor{Name: "output_inv_perm", Dims: []uint64{q4eV}, Type: 26, Data: perm})))
		require.NoError(t, err)
		ti, ok := q.GetTensorInfo("output.weight")
		require.True(t, ok)
		assert.Equal(t, []uint64{q4eH, q4eV}, ti.Dims)
		for v := 0; v < q4eV; v++ {
			want := uint16(0x3C00)
			if (v*3)%q4eV < 4 {
				want = 0x4000
			}
			assert.Equal(t, want, binary.LittleEndian.Uint16(ti.Data[34*v:]), "token %d", v)
		}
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
	t.Run("reports a type it cannot decode", func(t *testing.T) {
		q := q4eView(t, nil, syntheticTensor{Name: "q2", Dims: []uint64{256}, Type: 10, Data: make([]byte, 84)})
		_, err := q.dense("q2")()
		assert.ErrorContains(t, err, "q2: unsupported quantization type 10")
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
	t.Run("passes the error of the source on", func(t *testing.T) {
		_, err := (&Qwen4Exp{}).f32(q4eFail, 1)()
		assert.ErrorIs(t, err, assert.AnError)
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
	t.Run("passes the error of the source on", func(t *testing.T) {
		_, err := (&Qwen4Exp{}).rows(q4eFail, 1, 0, 1)()
		assert.ErrorIs(t, err, assert.AnError)
	})
}

func TestQwen4Exp_concat(t *testing.T) {
	t.Run("stacks the rows", func(t *testing.T) {
		v, err := (&Qwen4Exp{}).concat(q4eLoad(1), q4eLoad(2, 3))()
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3}, v)
	})
	t.Run("passes the error of the source on", func(t *testing.T) {
		_, err := (&Qwen4Exp{}).concat(q4eFail, q4eLoad(1))()
		assert.ErrorIs(t, err, assert.AnError)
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
	t.Run("passes the error of the source on", func(t *testing.T) {
		_, err := (&Qwen4Exp{}).untile(q4eFail, 1, 1, 0, 1, 1)()
		assert.ErrorIs(t, err, assert.AnError)
	})
}

func TestQwen4Exp_untileCols(t *testing.T) {
	t.Run("moves tiled head columns back in every row", func(t *testing.T) {
		v, err := (&Qwen4Exp{}).untileCols(q4eLoad(0, 1, 2, 3, 4, 5, 6, 7), 2, 4, 1, 2, 2)()
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 2, 1, 3, 4, 6, 5, 7}, v)
	})
	t.Run("passes the error of the source on", func(t *testing.T) {
		_, err := (&Qwen4Exp{}).untileCols(q4eFail, 1, 1, 1, 1, 1)()
		assert.ErrorIs(t, err, assert.AnError)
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
	t.Run("widens every integer type", func(t *testing.T) {
		r := &Reader{metadata: map[string]MetadataValue{"m": {Type: 9, Value: []any{uint64(1 << 63), int32(-2), uint32(1<<32 - 1)}}}}
		v, err := metadataInt64s(r, "m")
		require.NoError(t, err)
		assert.Equal(t, []int64{math.MinInt64, -2, 1<<32 - 1}, v)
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
	t.Run("refuses a missing table", func(t *testing.T) {
		assert.ErrorContains(t, q4eView(t, meta).pleTable("p."), "no per_layer_token_embd.weight matrix")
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
	t.Run("refuses an expert without its up matrix", func(t *testing.T) {
		x := q4eExperts()
		_, err := q4eView(t, nil, append(x[:1:1], x[2:]...)...).Expert(0, 0)
		assert.ErrorContains(t, err, "blk.0.ffn_up_exps.weight has no row 0")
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
	t.Run("reports an expert that is in no stack", func(t *testing.T) {
		x := q4eExperts()
		x[8].Data = f32Bytes(-1, -1) // blk.0.ffn_down_map_lo.weight
		_, _, err := q4eView(t, nil, x...).expertMatrix(0, 0, "down", "down")
		assert.ErrorContains(t, err, "layer 0 expert 0: no stack holds its down matrix")
	})
	t.Run("reports a broken map", func(t *testing.T) {
		x := q4eExperts()
		x[6].Data = f32Bytes(0.5, -1) // blk.0.ffn_gu_map_lo.weight
		_, _, err := q4eView(t, nil, x...).expertMatrix(0, 0, "gate", "gu")
		assert.ErrorContains(t, err, "blk.0.ffn_gu_map_lo.weight entry 0 is 0.5")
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
	t.Run("refuses a map of another length", func(t *testing.T) {
		q := q4eView(t, nil, syntheticTensor{Name: "blk.0.ffn_gu_map_lo.weight", Dims: []uint64{3}, Data: f32Bytes(0, 1, 2)})
		_, err := q.expertRow(0, 0, "gu", "lo")
		assert.ErrorContains(t, err, "is not 2 fp32 entries")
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
	t.Run("serves another type as stored", func(t *testing.T) {
		q := q4eView(t, nil, syntheticTensor{Name: "token_embd.weight", Dims: []uint64{2, 1}, Data: f32Bytes(1, 2)})
		ti, err := q.tokenEmbd()
		require.NoError(t, err)
		assert.Equal(t, uint32(0), ti.Type)
		assert.Equal(t, f32Bytes(1, 2), ti.Data)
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
	t.Run("refuses halves that do not fit the head", func(t *testing.T) {
		binary.LittleEndian.PutUint32(perm, 1)
		for want, change := range map[string]func(q *Qwen4Exp){
			"output_hi.weight is not an unfolded [64, rows] matrix": func(q *Qwen4Exp) { q.cfg.EmbeddingDim = 64 },
			"output_lo.weight is not an unfolded [128, rows] matrix": func(q *Qwen4Exp) {
				q.rot = &formats.Hadamard{Folded: map[string]bool{"output_lo.weight": true}}
			},
			"hold 2 rows, the vocabulary has 3": func(q *Qwen4Exp) { q.cfg.VocabularySize = 3 },
		} {
			q := q4eView(t, nil, tensors...)
			q.cfg.EmbeddingDim = 128
			change(q)
			_, err := q.output()
			assert.ErrorContains(t, err, want)
		}
	})
	t.Run("refuses a half of an ordinary type", func(t *testing.T) {
		q := q4eView(t, nil, syntheticTensor{Name: "output_hi.weight", Dims: []uint64{128, 1}, Data: make([]byte, 512)}, tensors[1], tensors[2])
		q.cfg.EmbeddingDim = 128
		_, err := q.output()
		assert.ErrorContains(t, err, "output_hi.weight: ")
	})
}

// q4eModel is a small qwen4exp checkpoint in both forms: want holds the tensors under their Hugging Face names, meta and gguf the file that
// the conversion writes for them.
type q4eModel struct {
	want map[string]q4eTensor
	meta map[string]any
	gguf []syntheticTensor
}

type q4eTensor struct {
	dims []uint64
	vals []float32
}

const (
	q4eH, q4eS, q4eLR    = 32, 2, 3 // hidden width, residual streams, mixing rank
	q4eNK, q4eNV, q4eHD  = 2, 4, 8  // key heads, value heads, head width of the linear attention
	q4eNH, q4eKV, q4eAHD = 2, 1, 16 // heads, KV heads, head width of the full attention
	q4eK, q4eIH, q4eIHD  = 4, 2, 4  // convolution taps; indexer heads and head width
	q4eE, q4eSFF, q4eFF  = 2, 12, 8 // experts, shared and routed expert width
	q4eV, q4ePLE, q4ePK  = 8, 32, 3 // vocabulary, per-layer embedding width and taps
)

// newQ4eModel converts a random checkpoint of two layers (0: linear attention, 1: full attention with a per-layer embedding) plus the
// unused prediction block. folded names the GGUF weights to fold.
func newQ4eModel(folded ...string) *q4eModel {
	rng := rand.New(rand.NewSource(1))
	signs := make([]float32, q4eH)
	signValues := make([]int32, q4eH)
	for i := range signs {
		signValues[i] = int32(1 - 2*rng.Intn(2))
		signs[i] = float32(signValues[i])
	}
	m := &q4eModel{want: map[string]q4eTensor{}, meta: map[string]any{
		"general.architecture": "qwen4exp", "tokenizer.ggml.tokens": []string{"a", "b", "c", "d", "e", "f", "g", "h"},
		"qwen4exp.block_count": uint32(3), "qwen4exp.nextn_predict_layers": uint32(1), "qwen4exp.embedding_length": uint32(q4eH),
		"qwen4exp.attention.head_count": uint32(q4eNH), "qwen4exp.attention.head_count_kv": uint32(q4eKV), "qwen4exp.attention.key_length": uint32(q4eAHD),
		"qwen4exp.rope.dimension_count": uint32(4), "qwen4exp.attention.recurrent_layers": []bool{true, false, true},
		"qwen4exp.ssm.group_count": uint32(q4eNK), "qwen4exp.ssm.time_step_rank": uint32(q4eNV), "qwen4exp.ssm.state_size": uint32(q4eHD),
		"qwen4exp.ssm.inner_size": uint32(q4eNV * q4eHD), "qwen4exp.ssm.conv_kernel": uint32(q4eK),
		"qwen4exp.hyper_connection.count": uint32(q4eS), "qwen4exp.hyper_connection.low_rank": uint32(q4eLR),
		"qwen4exp.expert_count": uint32(q4eE), "qwen4exp.expert_feed_forward_length": uint32(q4eFF), "qwen4exp.expert_shared_feed_forward_length": uint32(q4eSFF),
		"qwen4exp.attention.compress_ratios": []uint32{0, 4, 0}, "qwen4exp.attention.indexer.head_count": uint32(q4eIH), "qwen4exp.attention.indexer.key_length": uint32(q4eIHD),
		"qwen4exp.ple.layers": []uint32{1}, "qwen4exp.ple.eos_token_id": uint32(2), "qwen4exp.ple.ngram_size": uint32(3), "qwen4exp.ple.heads_per_ngram": uint32(2),
		"qwen4exp.embedding_length_per_layer_input": uint32(q4ePLE / 4), "qwen4exp.ple.conv_kernel": uint32(q4ePK),
		"qwen4exp.ple.layer_multipliers": []int64{3, 5}, "qwen4exp.ple.head_vocab_sizes": []int64{7}, "qwen4exp.ple.head_offsets": []int64{0},
	}}
	fold := map[string]bool{}
	if len(folded) > 0 {
		m.meta["prism.hadamard.block_size"], m.meta["prism.hadamard.weight_names"] = uint32(8), folded
		m.meta["prism.hadamard.sign_widths"], m.meta["prism.hadamard.sign_values"] = []uint32{q4eH}, signValues
		for _, n := range folded {
			fold[n] = true
		}
	}
	// hf invents a tensor of the checkpoint, rows first
	hf := func(name string, dims ...int) []float32 {
		x := q4eTensor{}
		n := 1
		for _, d := range dims {
			x.dims = append(x.dims, uint64(d))
			n *= d
		}
		for i := 0; i < n; i++ {
			x.vals = append(x.vals, float32(rng.Intn(256)-128)/64)
		}
		if name != "" {
			m.want[name] = x
		}
		return append([]float32(nil), x.vals...)
	}
	// file writes a tensor of the file, cols wide; a folded one as W H D: W_f[r][j] = sum_i W[r][i] signs[i] H[i][j]
	file := func(name string, cols int, v []float32) {
		if fold[name] {
			f := make([]float32, len(v))
			for i, x := range v {
				r, c := i/cols, i%cols
				for j := c / 8 * 8; j < c/8*8+8; j++ {
					h := float32(1 / math.Sqrt(8))
					if bits.OnesCount(uint(c%8&(j%8)))%2 == 1 {
						h = -h
					}
					f[r*cols+j] += x * signs[c] * h
				}
			}
			v = f
		}
		m.gguf = append(m.gguf, syntheticTensor{Name: name, Dims: []uint64{uint64(cols), uint64(len(v) / cols)}, Data: f32Bytes(v...)})
	}
	plusOne := func(v []float32) []float32 {
		for i := range v {
			v[i]++
		}
		return v
	}
	// tile reorders the value heads (blocks of n values) from kh*rep+j to j*nk+kh
	tile := func(v []float32, n int) []float32 {
		out := make([]float32, len(v))
		const rep = q4eNV / q4eNK
		for kh := 0; kh < q4eNK; kh++ {
			for j := 0; j < rep; j++ {
				copy(out[(j*q4eNK+kh)*n:(j*q4eNK+kh+1)*n], v[(kh*rep+j)*n:])
			}
		}
		return out
	}
	const HS, keyDim, valDim = q4eH * q4eS, q4eNK * q4eHD, q4eNV * q4eHD
	const convDim = 2*keyDim + valDim
	mixer := func(hfName, norm, down, up string, inject bool) {
		file(norm, HS, plusOne(hf(hfName+".hc_norm.weight", HS)))
		d := hf(hfName+".input_mix_weight_down.weight", q4eLR, HS)
		if inject {
			d = append(d, hf(hfName+".block_inject_weight.weight", q4eS, HS)...)
		}
		file(down, HS, d)
		file(up, q4eLR, hf(hfName+".input_mix_weight_up.weight", HS, q4eLR))
	}
	for l := 0; l < 2; l++ {
		p, b := fmt.Sprintf("model.language_model.layers.%d.", l), fmt.Sprintf("blk.%d.", l)
		mixer(p+"attn_hyper_connection", b+"hc_attn_norm.weight", b+"hc_attn_down_inject.weight", b+"hc_attn_up.weight", true)
		mixer(p+"mlp_hyper_connection", b+"hc_ffn_norm.weight", b+"hc_ffn_down_inject.weight", b+"hc_ffn_up.weight", true)
		file(b+"ffn_gate_inp.weight", q4eH, hf(p+"mlp.gate.weight", q4eE, q4eH))
		file(b+"ffn_gate_shexp.weight", q4eH, hf(p+"mlp.shared_expert.gate_proj.weight", q4eSFF, q4eH))
		file(b+"ffn_up_shexp.weight", q4eH, hf(p+"mlp.shared_expert.up_proj.weight", q4eSFF, q4eH))
		file(b+"ffn_down_shexp.weight", q4eSFF, hf(p+"mlp.shared_expert.down_proj.weight", q4eH, q4eSFF))
		file(b+"ffn_gate_inp_shexp.weight", q4eH, hf(p+"mlp.shared_expert_gate.weight", 1, q4eH))
		for _, proj := range []string{"gate", "up", "down"} {
			file(b+"ffn_"+proj+"_exps.weight", q4eH, hf("", q4eE*q4eH*q4eFF))
		}
	}
	const lin, full, ple = "model.language_model.layers.0.linear_attn.", "model.language_model.layers.1.self_attn.", "model.language_model.layers.1.ple."
	qkv, z := hf(lin+"in_proj_qkv.weight", convDim, q4eH), hf(lin+"in_proj_z.weight", valDim, q4eH)
	merged := append(qkv[:2*keyDim*q4eH:2*keyDim*q4eH], tile(qkv[2*keyDim*q4eH:], q4eHD*q4eH)...)
	file("blk.0.attn_qkv_gate.weight", q4eH, append(merged, tile(z, q4eHD*q4eH)...))
	beta, alpha := hf(lin+"in_proj_b.weight", q4eNV, q4eH), hf(lin+"in_proj_a.weight", q4eNV, q4eH)
	file("blk.0.ssm_beta_alpha.weight", q4eH, append(tile(beta, q4eH), tile(alpha, q4eH)...))
	conv := hf(lin+"conv1d.weight", convDim, 1, q4eK)
	file("blk.0.ssm_conv1d.weight", q4eK, append(conv[:2*keyDim*q4eK:2*keyDim*q4eK], tile(conv[2*keyDim*q4eK:], q4eHD*q4eK)...))
	a := tile(hf(lin+"A_log", q4eNV), 1)
	for i := range a {
		a[i] = float32(-math.Exp(float64(a[i])))
	}
	file("blk.0.ssm_a", q4eNV, a)
	file("blk.0.ssm_dt.bias", q4eNV, tile(hf(lin+"dt_bias", q4eNV), 1))
	file("blk.0.ssm_norm.weight", q4eHD, hf(lin+"norm.weight", q4eHD))
	out := hf(lin+"out_proj.weight", q4eH, valDim)
	for r := 0; r < q4eH; r++ {
		copy(out[r*valDim:], tile(out[r*valDim:(r+1)*valDim], q4eHD))
	}
	file("blk.0.ssm_out.weight", valDim, out)

	file("blk.1.attn_q.weight", q4eH, hf(full+"q_proj.weight", 2*q4eNH*q4eAHD, q4eH))
	file("blk.1.attn_k.weight", q4eH, hf(full+"k_proj.weight", q4eKV*q4eAHD, q4eH))
	file("blk.1.attn_v.weight", q4eH, hf(full+"v_proj.weight", q4eKV*q4eAHD, q4eH))
	file("blk.1.attn_output.weight", q4eNH*q4eAHD, hf(full+"o_proj.weight", q4eH, q4eNH*q4eAHD))
	file("blk.1.attn_q_norm.weight", q4eAHD, plusOne(hf(full+"q_norm.weight", q4eAHD)))
	file("blk.1.attn_k_norm.weight", q4eAHD, plusOne(hf(full+"k_norm.weight", q4eAHD)))
	qk := hf(full+"indexer.index_qk_proj.weight", (q4eIH+1)*q4eIHD, q4eH)
	file("blk.1.indexer.q_proj.weight", q4eH, qk[:q4eIH*q4eIHD*q4eH])
	file("blk.1.indexer.k_proj.weight", q4eH, qk[q4eIH*q4eIHD*q4eH:])
	file("blk.1.indexer.q_norm.weight", q4eIHD, plusOne(hf(full+"indexer.q_layernorm.weight", q4eIHD)))
	file("blk.1.indexer.k_norm.weight", q4eIHD, plusOne(hf(full+"indexer.k_layernorm.weight", q4eIHD)))

	file("blk.1.ple_key.weight", q4ePLE, hf(ple+"key_proj.weight", HS, q4ePLE))
	file("blk.1.ple_value.weight", q4ePLE, hf(ple+"value_proj.weight", q4eH, q4ePLE))
	for _, n := range []string{"norm_key", "norm_query", "norm_conv"} {
		file("blk.1.ple_"+n+".weight", HS, plusOne(hf(ple+n+".weight", HS)))
	}
	file("blk.1.ple_conv1d.weight", q4ePK, hf(ple+"conv1d.weight", HS, 1, q4ePK))
	file("per_layer_token_embd.weight", q4ePLE/4, hf(ple+"ple_embedding.ngram_embedding.shard_0.weight", 7, q4ePLE/4))

	mixer("model.language_model.hyper_connection_mixer", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false)
	file("token_embd.weight", q4eH, hf("", q4eV*q4eH))
	file("output.weight", q4eH, hf("", q4eV*q4eH))
	return m
}

// without returns the tensors of the file but for the named ones, and adds more.
func (m *q4eModel) without(names []string, more ...syntheticTensor) []syntheticTensor {
	var out []syntheticTensor
	for _, x := range m.gguf {
		if !strings.Contains(" "+strings.Join(names, " ")+" ", " "+x.Name+" ") {
			out = append(out, x)
		}
	}
	return append(out, more...)
}

func TestQwen4Exp_GetModelConfig(t *testing.T) {
	t.Run("is the config of the metadata", func(t *testing.T) {
		m := newQ4eModel()
		r := parseSynthetic(t, m.meta, m.gguf)
		q, err := OpenQwen4Exp(r)
		require.NoError(t, err)
		want, err := qwen4ExpConfig(r)
		require.NoError(t, err)
		assert.Equal(t, want, q.GetModelConfig())
		assert.Equal(t, uint32(q4eV), q.GetModelConfig().VocabularySize)
	})
}

func TestQwen4Exp_ExtractLayerWeights(t *testing.T) {
	t.Run("points to the access by name", func(t *testing.T) {
		_, err := (&Qwen4Exp{}).ExtractLayerWeights(0)
		assert.ErrorContains(t, err, "GetTensorInfo")
	})
}

func TestQwen4Exp_GetNonLayerWeights(t *testing.T) {
	t.Run("there are none", func(t *testing.T) {
		w, err := (&Qwen4Exp{}).GetNonLayerWeights()
		require.NoError(t, err)
		assert.Empty(t, w)
	})
}

func TestQwen4Exp_ReleasePageCache(t *testing.T) {
	t.Run("leaves a checkpoint in memory readable", func(t *testing.T) {
		q := q4eView(t, nil, syntheticTensor{Name: "a", Dims: []uint64{2}, Data: f32Bytes(1, 2)})
		require.NoError(t, q.ReleasePageCache())
		v, err := q.dense("a")()
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2}, v)
	})
}

// q4eFail is a loader that fails.
func q4eFail() ([]float32, error) { return nil, assert.AnError }
