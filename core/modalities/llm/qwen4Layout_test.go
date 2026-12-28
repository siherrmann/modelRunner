package llm

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/media/text"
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

func TestQwen4Offsets(t *testing.T) {
	t.Run("aligns every entry", func(t *testing.T) {
		offs, total := qwen4Offsets([]qwen4Entry{{n: 3, deviceWeight: newDeviceWeight(0, 3)}, {n: 65, deviceWeight: newDeviceWeight(0, 65)}})
		assert.Equal(t, []int64{0, blobAlign}, offs)
		assert.Equal(t, int64(blobAlign+(260+blobAlign-1)/blobAlign*blobAlign), total)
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
	t.Run("generations", testQwen4GraphConfigGenerations)
	t.Run("an image in the prompt", testQwen4GraphConfigImage)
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
		plan, err := qwen4LayerPlan(f, l, f.cfg, weightQuant{})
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
		_, err := qwen4LayerPlan(f, 0, cfg, weightQuant{})
		require.Error(t, err)
	})
}

func TestComputeQwen4LayerLayout(t *testing.T) {
	f := newFakeQwen4Checkpoint()

	t.Run("places every role of the plan inside the blob", func(t *testing.T) {
		lay, err := computeQwen4LayerLayout(f, 1, f.cfg, weightQuant{})
		require.NoError(t, err)
		plan, err := qwen4LayerPlan(f, 1, f.cfg, weightQuant{})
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
		lay, err := computeQwen4LayerLayout(f, 0, f.cfg, weightQuant{})
		require.NoError(t, err)
		assert.True(t, lay.IsLinearAttn)
	})
}

func TestPackQwen4LayerData(t *testing.T) {
	f := newFakeQwen4Checkpoint()
	lay, err := computeQwen4LayerLayout(f, 1, f.cfg, weightQuant{})
	require.NoError(t, err)

	t.Run("an fp32 role lands at its offset unchanged", func(t *testing.T) {
		blob, err := packQwen4LayerData(f, 1, f.cfg, lay, weightQuant{})
		require.NoError(t, err)
		require.Len(t, blob, int(lay.TotalBytes))
		off := lay.ExtraOffset("idx_k_norm")
		want := formats.Float32SliceToBytes(f.values(qwen4LayerName(1, "self_attn.indexer.k_layernorm.weight")))
		assert.Equal(t, want, blob[off:off+int64(len(want))])
	})

	t.Run("a layout of another size is an error", func(t *testing.T) {
		l := lay
		l.TotalBytes++
		_, err := packQwen4LayerData(f, 1, f.cfg, l, weightQuant{})
		require.Error(t, err)
	})

	t.Run("a missing tensor names its role", func(t *testing.T) {
		g := newFakeQwen4Checkpoint()
		delete(g.tensors, qwen4LayerName(1, "self_attn.indexer.index_qk_proj.weight"))
		_, err := packQwen4LayerData(g, 1, g.cfg, lay, weightQuant{})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "idx_q")
	})
}

// A toy Qwen 4 checkpoint with the real topology and tensor formats, and a float64 forward pass written from the architecture definition
// (llama.cpp's qwen4exp.cpp) that shares no code with the engine.
const (
	q4S, q4Rank                  = 4, 32
	q4Heads, q4KV, q4HD, q4Rot   = 2, 1, 128, 32
	q4KH, q4VH, q4Conv           = 2, 4, 4
	q4E, q4K, q4SharedI          = 8, 4, 32
	q4IdxHeads, q4IdxDim         = 2, 32
	q4Block, q4TopK              = 4, 16
	q4PLELayer, q4NGram, q4PerN  = 1, 3, 2
	q4RowDim, q4TableRows, q4EOS = 32, 64, 7
	q4Layers, q4Vocab            = 8, 32
	q4ImagePad                   = 9
)

// q4Sections are the T and H frequencies of the 16 the toy rotates.
var q4Sections = [2]int{6, 5}

var (
	q4Linear  = []bool{true, true, false, false, true, true, false, true}
	q4Mult    = []uint64{23703573157769, 20109073645365, 8052911324071}
	q4Offsets = []uint64{0, 13, 24, 41}
	q4Vocabs  = []uint64{13, 11, 17, 23}
)

// q4Format is a variant of the toy checkpoint: its widths and the ggml types of the experts and the n-gram table. The down experts of odd
// layers have the format of downOdd, as real files mix them.
type q4Format struct {
	h, expI                      int
	gateUp, down, downOdd, table uint32
	ternary                      bool // TernaryNet formats, split stacks and head, rotated inputs
}

var (
	q4Q41 = q4Format{h: 64, expI: 32, gateUp: 3, down: 3, downOdd: 3, table: 3}
	q4KM  = q4Format{h: 256, expI: 256, gateUp: 12, down: 12, downOdd: 14, table: 6} // a "Q4_K_M" file
	q4T   = q4Format{h: 512, expI: 512, table: 8, ternary: true}                     // like T-Qwen4-35B-A3B
)

// q4Turned is the block of the Hadamard rotation of every weight that has one in a rotated toy checkpoint; 0 = the default block.
var q4Turned = map[string]uint32{
	"hc_attn_up": 32, "hc_ffn_up": 32, "output_hc_up": 32, "attn_q": 128, "attn_k": 128, "attn_v": 128, "indexer.q_proj": 128, "indexer.k_proj": 128,
	"attn_qkv_gate": 256, "ssm_beta_alpha": 256, "attn_output": 128, "ssm_out": 256, "ffn_gate_exps": 0, "ffn_up_exps": 0, "ffn_down_exps": 0,
	"ffn_gate_shexp": 0, "ffn_up_shexp": 0, "ffn_down_shexp": 32,
}

const q4DefaultBlock = 64

// q4Dense are the projections the runner keeps as Q8_0, whatever the checkpoint has.
var q4Dense = []string{"hc_attn_down_inject", "hc_ffn_down_inject", "hc_attn_up", "hc_ffn_up", "output_hc_down", "output_hc_up", "attn_q", "attn_k", "attn_v",
	"attn_output", "indexer.q_proj", "indexer.k_proj", "attn_qkv_gate", "ssm_out", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ple_key", "ple_value"}

// q4Role is a tensor name without its layer and suffix.
func q4Role(name string) string {
	role := strings.TrimSuffix(name, ".weight")
	if rest, ok := strings.CutPrefix(role, "blk."); ok {
		_, role, _ = strings.Cut(rest, ".")
	}
	return role
}

// q4Unrotate turns weights stored for rotated inputs (H*(signs*x) in blocks) back into weights for x.
func q4Unrotate(w ncMat, signs []int32, block int) {
	for r := range w.rows {
		row := w.v[r*w.cols : (r+1)*w.cols]
		for b := 0; b < w.cols; b += block {
			in := slices.Clone(row[b : b+block])
			for i := range in {
				var sum float64
				for j, v := range in {
					if bits.OnesCount(uint(i&j))%2 == 1 {
						v = -v
					}
					sum += v
				}
				row[b+i] = sum / math.Sqrt(float64(block)) * float64(signs[b+i])
			}
		}
	}
}

// q4Rounded passes weights through Q8_0.
func q4Rounded(t *testing.T, v []float64) {
	t.Helper()
	raw, q8 := make([]float32, len(v)), make([]byte, len(v)/32*34)
	for i := range v {
		raw[i] = float32(v[i])
	}
	require.NoError(t, formats.QuantizeF32ToQ8_0Bytes(sliceAsBytes(raw), q8))
	require.NoError(t, formats.DequantizeQ8_0ToF32Bytes(q8, sliceAsBytes(raw)))
	for i := range v {
		v[i] = float64(raw[i])
	}
}

// q4Random draws n values of about the wanted spread in a ggml type: random blocks with scales that give it.
func q4Random(t *testing.T, rng *rand.Rand, typ uint32, n int, scale, offset float64) (v []float64, data []byte) {
	t.Helper()
	v = make([]float64, n)
	block := map[uint32][2]int{3: {32, 20}, 6: {32, 22}, 7: {32, 24}, 8: {32, 34}, 12: {256, 144}, 14: {256, 210}, 64: {128, 40}, 66: {128, 80}, 67: {512, 108}, 68: {128, 108}}[typ]
	if block[0] == 0 {
		for i := range v {
			f := float32(rng.NormFloat64()*scale + offset)
			switch typ {
			case 0:
				data = binary.LittleEndian.AppendUint32(data, math.Float32bits(f))
			case 1:
				h := f32ToHalf(f)
				f, data = halfToF32(h), binary.LittleEndian.AppendUint16(data, h)
			case bf16:
				b := uint16(math.Float32bits(f) >> 16)
				f, data = math.Float32frombits(uint32(b)<<16), binary.LittleEndian.AppendUint16(data, b)
			default:
				require.Fail(t, "no such type", typ)
			}
			v[i] = float64(f)
		}
		return v, data
	}
	require.Zero(t, n%block[0])
	data = make([]byte, n/block[0]*block[1])
	rng.Read(data)
	for b := 0; b < len(data); b += block[1] {
		s := scale * (0.8 + 0.4*rng.Float64())
		half := func(at int, x float64) { binary.LittleEndian.PutUint16(data[b+at:], f32ToHalf(float32(x))) }
		switch typ {
		case 3:
			half(0, s*3.4/16)
			half(2, -s*3.4/16*7.5)
		case 6:
			half(0, s/9)
		case 7:
			half(0, s*3.4/32)
			half(2, -s*3.4/32*15.5)
		case 8:
			half(0, s*3.4/255)
		case 12:
			half(0, s/300)
			half(2, s/40)
		case 14:
			half(208, s/1300)
		case formats.GGML_TYPE_P5_1:
			half(38, s/1.4)
		case formats.GGML_TYPE_U27_1:
			half(0, s/8)
		case formats.GGML_TYPE_U81_1:
			half(0, s/23)
		case formats.GGML_TYPE_T3_2:
			for i := range 4 {
				data[b+i] = byte(328 + 32*math.Log2(s/0.8))
			}
		}
	}
	raw := make([]float32, n)
	require.NoError(t, formats.DequantizeTensor(formats.TensorInfo{Type: typ, Data: data}, sliceAsBytes(raw)))
	for i := range v {
		v[i] = float64(raw[i])
	}
	return v, data
}

type q4Model struct {
	h, expI int   // hidden and expert width
	hd      int   // width of a DeltaNet head
	stored  int64 // bytes of all routed experts
	t       map[string]ncMat
	image   q4Image // in the prompt, the zero value is none
}

func writeTinyQwen4GGUF(t *testing.T, seed int64, format q4Format) (string, *q4Model) {
	t.Helper()
	rng := rand.New(rand.NewSource(seed))
	q4H, q4ExpI := format.h, format.expI
	q4D := q4H / 2
	m := &q4Model{h: q4H, hd: q4D, expI: q4ExpI, t: map[string]ncMat{}}
	var tensors []ncTensor
	signWidths, signs, signsOf := []uint32{32, 256, 512, 1024}, []int32{}, map[int][]int32{}
	for _, w := range signWidths {
		for range w {
			signs = append(signs, int32(1-2*rng.Intn(2)))
		}
		signsOf[int(w)] = signs[len(signs)-int(w):]
	}
	var turned []string
	var turnedBlocks []uint32
	turn := func(name string, stored ...string) { // the reference works in the ordinary basis
		block, ok := q4Turned[q4Role(name)]
		if !format.ternary || !ok {
			return
		}
		for _, s := range stored {
			turned, turnedBlocks = append(turned, s), append(turnedBlocks, block)
		}
		if block == 0 {
			block = q4DefaultBlock
		}
		q4Unrotate(m.t[name], signsOf[m.t[name].cols], int(block))
	}
	put := func(name string, cols, rows int, typ uint32, scale, offset float64) {
		if format.ternary && typ > 1 && name != "per_layer_token_embd.weight" {
			typ = formats.GGML_TYPE_U27_1
		}
		v, data := q4Random(t, rng, typ, rows*cols, scale, offset)
		dims := []uint64{uint64(cols)}
		if rows > 1 {
			dims = append(dims, uint64(rows))
		}
		m.t[name] = ncMat{rows: rows, cols: cols, v: v}
		tensors = append(tensors, ncTensor{Name: name, Dims: dims, Type: typ, Data: data})
		turn(name, name)
		if role := q4Role(name); slices.Contains(q4Dense, role) {
			if strings.HasSuffix(role, "_inject") {
				v = v[:q4Rank*cols] // the rest stays fp32
			}
			q4Rounded(t, v)
		}
	}
	floats := func(name string, v ...float32) {
		tensors = append(tensors, ncTensor{Name: name, Dims: []uint64{uint64(len(v))}, Data: slices.Clone(sliceAsBytes(v))})
	}
	// split stores the experts of a stack by precision; without a map all of them are ternary
	split := func(name, maps string, cols, rows int, fine func(e int) bool) {
		stack := ncMat{rows: rows * q4E, cols: cols}
		types := map[bool]uint32{false: formats.GGML_TYPE_T3_2, true: formats.GGML_TYPE_P5_1}
		data, count := map[bool][]byte{}, map[bool]int{}
		place := map[bool][]float32{}
		for e := range q4E {
			hi := fine(e)
			v, d := q4Random(t, rng, types[hi], rows*cols, 0.12, 0)
			stack.v, data[hi] = append(stack.v, v...), append(data[hi], d...)
			place[hi], place[!hi] = append(place[hi], float32(count[hi])), append(place[!hi], -1)
			count[hi]++
		}
		m.t[name] = stack
		tensors = append(tensors, ncTensor{Name: name, Dims: []uint64{uint64(cols), uint64(rows), uint64(count[false])}, Type: types[false], Data: data[false]})
		stored := []string{name}
		if count[true] > 0 {
			stored = append(stored, strings.Replace(name, "_exps", "_exps_hi", 1))
			tensors = append(tensors, ncTensor{Name: stored[1], Dims: []uint64{uint64(cols), uint64(rows), uint64(count[true])}, Type: formats.GGML_TYPE_P5_1, Data: data[true]})
			if maps != "" {
				floats(maps+"_lo.weight", place[false]...)
				floats(maps+"_hi.weight", place[true]...)
			}
		}
		turn(name, stored...)
	}
	experts := func(name string, cols, rows int, typ uint32) {
		put(name, cols, rows*q4E, typ, 0.12, 0)
		tensors[len(tensors)-1].Dims = []uint64{uint64(cols), uint64(rows), q4E}
	}

	wide := q4H * q4S
	put("token_embd.weight", q4H, q4Vocab, 3, 0.8, 0)
	if format.ternary {
		const hiRows = 5
		hi, hiData := q4Random(t, rng, formats.GGML_TYPE_U81_1, hiRows*q4H, 0.2, 0)
		lo, loData := q4Random(t, rng, formats.GGML_TYPE_U27_1, (q4Vocab-hiRows)*q4H, 0.2, 0)
		all, head, rowOf := append(hi, lo...), []float64{}, []byte{}
		for _, r := range rng.Perm(q4Vocab) {
			head, rowOf = append(head, all[r*q4H:(r+1)*q4H]...), binary.LittleEndian.AppendUint32(rowOf, uint32(r))
		}
		m.t["output.weight"] = ncMat{rows: q4Vocab, cols: q4H, v: head}
		tensors = append(tensors, ncTensor{Name: "output_hi.weight", Dims: []uint64{uint64(q4H), hiRows}, Type: formats.GGML_TYPE_U81_1, Data: hiData},
			ncTensor{Name: "output_lo.weight", Dims: []uint64{uint64(q4H), q4Vocab - hiRows}, Type: formats.GGML_TYPE_U27_1, Data: loData},
			ncTensor{Name: "output_inv_perm", Dims: []uint64{q4Vocab}, Type: 26, Data: rowOf})
	} else {
		put("output.weight", q4H, q4Vocab, 3, 0.2, 0)
	}
	put("per_layer_token_embd.weight", q4RowDim, q4TableRows, format.table, 0.5, 0)
	put("output_hc_norm.weight", wide, 1, 0, 0.1, 1)
	put("output_hc_down.weight", wide, q4Rank, 30, 0.2, 0)
	put("output_hc_up.weight", q4Rank, wide, 30, 0.3, 0)
	recurrent := make([]bool, q4Layers)
	for l := range q4Linear {
		recurrent[l] = q4Linear[l]
		p := fmt.Sprintf("blk.%d.", l)
		for _, part := range []string{"hc_attn", "hc_ffn"} {
			put(p+part+"_norm.weight", wide, 1, 0, 0.1, 1)
			put(p+part+"_down_inject.weight", wide, q4Rank+q4S, 3, 0.2, 0)
			put(p+part+"_up.weight", q4Rank, wide, 3, 0.3, 0)
		}
		if q4Linear[l] {
			conv := (2*q4KH + q4VH) * q4D
			put(p+"attn_qkv_gate.weight", q4H, conv+q4VH*q4D, 3, 0.15, 0)
			put(p+"ssm_beta_alpha.weight", q4H, 2*q4VH, 3, 0.15, 0)
			put(p+"ssm_conv1d.weight", q4Conv, conv, 0, 0.4, 0.1)
			put(p+"ssm_a", q4VH, 1, 0, 0.2, -1)
			put(p+"ssm_dt.bias", q4VH, 1, 0, 0.3, -2)
			put(p+"ssm_norm.weight", q4D, 1, 0, 0.1, 1)
			put(p+"ssm_out.weight", q4VH*q4D, q4H, 8, 0.1, 0)
		} else {
			put(p+"attn_q.weight", q4H, 2*q4Heads*q4HD, 3, 0.15, 0)
			put(p+"attn_k.weight", q4H, q4KV*q4HD, 8, 0.15, 0)
			put(p+"attn_v.weight", q4H, q4KV*q4HD, 8, 0.15, 0)
			put(p+"attn_output.weight", q4Heads*q4HD, q4H, 3, 0.1, 0)
			put(p+"attn_q_norm.weight", q4HD, 1, 0, 0.1, 1.2)
			put(p+"attn_k_norm.weight", q4HD, 1, 0, 0.1, 1.2)
			put(p+"indexer.k_proj.weight", q4H, q4IdxDim, 30, 0.2, 0)
			put(p+"indexer.q_proj.weight", q4H, q4IdxHeads*q4IdxDim, 30, 0.2, 0)
			put(p+"indexer.k_norm.weight", q4IdxDim, 1, 0, 0.1, 1)
			put(p+"indexer.q_norm.weight", q4IdxDim, 1, 0, 0.1, 1)
		}
		put(p+"ffn_gate_inp.weight", q4H, q4E, 0, 0.3, 0)
		put(p+"ffn_gate_inp_shexp.weight", q4H, 1, 0, 0.2, 0)
		if format.ternary {
			gateUp := func(e int) bool { return l > 0 && e%3 == 0 } // layer 0 has them all in one stack
			maps := ""
			split(p+"ffn_gate_exps.weight", maps, q4H, q4ExpI, gateUp)
			if l > 0 {
				maps = p + "ffn_gu_map"
			}
			split(p+"ffn_up_exps.weight", maps, q4H, q4ExpI, gateUp)
			split(p+"ffn_down_exps.weight", p+"ffn_down_map", q4ExpI, q4H, func(e int) bool { return e%4 == 1 })
		} else {
			experts(p+"ffn_gate_exps.weight", q4H, q4ExpI, format.gateUp)
			experts(p+"ffn_up_exps.weight", q4H, q4ExpI, format.gateUp)
			down := format.down
			if l%2 == 1 {
				down = format.downOdd
			}
			experts(p+"ffn_down_exps.weight", q4ExpI, q4H, down)
		}
		put(p+"ffn_gate_shexp.weight", q4H, q4SharedI, 7, 0.12, 0)
		put(p+"ffn_up_shexp.weight", q4H, q4SharedI, 7, 0.12, 0)
		put(p+"ffn_down_shexp.weight", q4SharedI, q4H, 8, 0.12, 0)
		if l == q4PLELayer {
			const emb = (q4NGram - 1) * q4PerN * q4RowDim
			put(p+"ple_key.weight", emb, wide, 3, 0.2, 0)
			put(p+"ple_value.weight", emb, q4H, 3, 0.2, 0)
			put(p+"ple_norm_key.weight", wide, 1, 0, 0.1, 1)
			put(p+"ple_norm_query.weight", wide, 1, 0, 0.1, 1)
			put(p+"ple_norm_conv.weight", wide, 1, 0, 0.1, 1)
			put(p+"ple_conv1d.weight", q4Conv, wide, 1, 0.4, 0)
		}
	}

	tokens, scores := make([]string, q4Vocab), make([]float32, q4Vocab)
	for i := range tokens {
		tokens[i] = tfDecode([]int{i})
	}
	pre := "qwen4exp."
	meta := map[string]any{
		"general.architecture":                    "qwen4exp",
		pre + "context_length":                    uint32(1024),
		pre + "embedding_length":                  uint32(q4H),
		pre + "embedding_length_per_layer_input":  uint32(q4RowDim),
		pre + "block_count":                       uint32(q4Layers),
		pre + "attention.head_count":              uint32(q4Heads),
		pre + "attention.head_count_kv":           uint32(q4KV),
		pre + "attention.key_length":              uint32(q4HD),
		pre + "attention.value_length":            uint32(q4HD),
		pre + "attention.layer_norm_rms_epsilon":  float32(1e-6),
		pre + "attention.recurrent_layers":        recurrent,
		pre + "attention.indexer.head_count":      uint32(q4IdxHeads),
		pre + "attention.indexer.key_length":      uint32(q4IdxDim),
		pre + "attention.indexer.top_k":           uint32(q4TopK),
		pre + "attention.compress_ratios":         []uint32{0, 0, q4Block, q4Block},
		pre + "rope.dimension_count":              uint32(q4Rot),
		pre + "rope.freq_base":                    float32(10000),
		pre + "expert_count":                      uint32(q4E),
		pre + "expert_used_count":                 uint32(q4K),
		pre + "expert_feed_forward_length":        uint32(q4ExpI),
		pre + "expert_shared_feed_forward_length": uint32(q4SharedI),
		pre + "ssm.conv_kernel":                   uint32(q4Conv),
		pre + "ssm.state_size":                    uint32(q4D),
		pre + "ssm.group_count":                   uint32(q4KH),
		pre + "ssm.time_step_rank":                uint32(q4VH),
		pre + "ssm.inner_size":                    uint32(q4VH * q4D),
		pre + "hyper_connection.count":            uint32(q4S),
		pre + "hyper_connection.low_rank":         uint32(q4Rank),
		pre + "ple.layers":                        []uint32{q4PLELayer},
		pre + "ple.ngram_size":                    uint32(q4NGram),
		pre + "ple.heads_per_ngram":               uint32(q4PerN),
		pre + "ple.conv_kernel":                   uint32(q4Conv),
		pre + "ple.eos_token_id":                  uint32(q4EOS),
		pre + "ple.layer_multipliers":             q4Mult,
		pre + "ple.head_offsets":                  q4Offsets,
		pre + "ple.head_vocab_sizes":              q4Vocabs,
		"tokenizer.ggml.tokens":                   tokens,
		"tokenizer.ggml.scores":                   scores,
		"tokenizer.ggml.model":                    "llama",
		"tokenizer.ggml.eos_token_id":             uint32(100),
		"tokenizer.ggml.bos_token_id":             uint32(0),
		"tokenizer.ggml.eog_token_ids":            []uint32{100},
		"general.alignment":                       uint64(32),
	}
	if format.ternary {
		for k, v := range map[string]any{"version": uint32(3), "block_size": uint32(q4DefaultBlock), "transform": "normalized-sylvester-walsh-hadamard", "axis": "input-last-dimension",
			"sign_mode": "explicit", "sign_widths": signWidths, "sign_values": signs, "weight_names": turned, "block_sizes": turnedBlocks} {
			meta["prism.hadamard."+k] = v
		}
	}
	for _, x := range tensors {
		if strings.Contains(x.Name, "_exps") {
			m.stored += int64(len(x.Data))
		}
	}
	path := filepath.Join(t.TempDir(), "tiny-qwen4.gguf")
	require.NoError(t, os.WriteFile(path, createTestGGUF(t, meta, tensors), 0644))
	return path, m
}

// writeTinyQwen4Safetensors writes a toy as a Hugging Face checkpoint with FP8 experts and an FP8 table in two parts, which replace its own.
func writeTinyQwen4Safetensors(t *testing.T, seed int64) (string, *q4Model) {
	t.Helper()
	const h, hd, expI, prefix = 256, 128, 256, "model.language_model."
	_, m := writeTinyQwen4GGUF(t, seed, q4KM)
	rng := rand.New(rand.NewSource(seed))
	var entries []safetensors.Entry
	// put stores values of the toy under the name the family uses. value: they have an axis of value heads, blocks of size values from first on, which
	// Hugging Face orders by their key heads.
	put := func(name string, v []float64, shape ...int64) {
		data := make([]float32, len(v))
		for i := range v {
			data[i] = float32(v[i])
		}
		entries = append(entries, safetensors.Entry{Name: name, DType: "F32", Shape: shape, Data: sliceAsBytes(data)})
	}
	grouped := func(v []float64, first, size int) []float64 {
		out := slices.Clone(v)
		for kh := range q4KH {
			for j := range q4VH / q4KH {
				copy(out[first+(kh*q4VH/q4KH+j)*size:], v[first+(j*q4KH+kh)*size:][:size])
			}
		}
		return out
	}
	gamma := func(name, from string) { // the family stores norms around 0
		v := slices.Clone(m.t[from].v)
		for i := range v {
			v[i]--
		}
		put(name, v, int64(len(v)))
	}
	fp8 := func(name string, rows, cols int64, scale func(r, c int) float64) (v []float64) {
		data := make([]byte, rows*cols)
		for i := range data {
			data[i] = byte(rng.Intn(2)<<7 | rng.Intn(0x39)) // up to 1.125
			v = append(v, float64(safetensors.F8E4M3ToFloat32(data[i]))*scale(i/int(cols), i%int(cols)))
		}
		entries = append(entries, safetensors.Entry{Name: name, DType: "F8_E4M3", Shape: []int64{rows, cols}, Data: data})
		return v
	}
	ints := func(name string, v []uint64) {
		entries = append(entries, safetensors.Entry{Name: name, DType: "I64", Shape: []int64{int64(len(v))}, Data: sliceAsBytes(v)})
	}
	const wide = h * q4S
	put("lm_head.weight", m.t["output.weight"].v, q4Vocab, h)
	put(prefix+"embed_tokens.weight", m.t["token_embd.weight"].v, q4Vocab, h)
	hyper := func(p, from, down string) {
		gamma(p+"hc_norm.weight", from+"_norm.weight")
		put(p+"input_mix_weight_down.weight", m.t[from+down].v[:q4Rank*wide], q4Rank, wide)
		put(p+"input_mix_weight_up.weight", m.t[from+"_up.weight"].v, wide, q4Rank)
	}
	hyper(prefix+"hyper_connection_mixer.", "output_hc", "_down.weight")
	kinds := []string{}
	for l, linear := range q4Linear {
		p, b := fmt.Sprintf("%slayers.%d.", prefix, l), fmt.Sprintf("blk.%d.", l)
		of := func(name string) []float64 { return m.t[b+name].v }
		for part, from := range map[string]string{"attn": "hc_attn", "mlp": "hc_ffn"} {
			hyper(p+part+"_hyper_connection.", b+from, "_down_inject.weight")
			put(p+part+"_hyper_connection.block_inject_weight.weight", of(from + "_down_inject.weight")[q4Rank*wide:], q4S, wide)
		}
		if linear {
			const key, conv, value = q4KH * hd, (2*q4KH + q4VH) * hd, q4VH * hd
			kinds = append(kinds, "linear_attention")
			p := p + "linear_attn."
			put(p+"in_proj_qkv.weight", grouped(of("attn_qkv_gate.weight")[:conv*h], 2*key*h, hd*h), conv, h)
			put(p+"in_proj_z.weight", grouped(of("attn_qkv_gate.weight")[conv*h:], 0, hd*h), value, h)
			put(p+"in_proj_b.weight", grouped(of("ssm_beta_alpha.weight")[:q4VH*h], 0, h), q4VH, h)
			put(p+"in_proj_a.weight", grouped(of("ssm_beta_alpha.weight")[q4VH*h:], 0, h), q4VH, h)
			put(p+"conv1d.weight", grouped(of("ssm_conv1d.weight"), 2*key*q4Conv, hd*q4Conv), conv, 1, q4Conv)
			a := grouped(of("ssm_a"), 0, 1)
			for i := range a {
				a[i] = math.Log(-a[i])
			}
			put(p+"A_log", a, q4VH)
			put(p+"dt_bias", grouped(of("ssm_dt.bias"), 0, 1), q4VH)
			put(p+"norm.weight", of("ssm_norm.weight"), hd)
			var out []float64
			for r := range h {
				out = append(out, grouped(of("ssm_out.weight")[r*value:(r+1)*value], 0, hd)...)
			}
			put(p+"out_proj.weight", out, h, value)
		} else {
			kinds = append(kinds, "full_attention")
			p := p + "self_attn."
			put(p+"q_proj.weight", of("attn_q.weight"), 2*q4Heads*q4HD, h)
			put(p+"k_proj.weight", of("attn_k.weight"), q4KV*q4HD, h)
			put(p+"v_proj.weight", of("attn_v.weight"), q4KV*q4HD, h)
			put(p+"o_proj.weight", of("attn_output.weight"), h, q4Heads*q4HD)
			gamma(p+"q_norm.weight", b+"attn_q_norm.weight")
			gamma(p+"k_norm.weight", b+"attn_k_norm.weight")
			put(p+"indexer.index_qk_proj.weight", slices.Concat(of("indexer.q_proj.weight"), of("indexer.k_proj.weight")), (q4IdxHeads+1)*q4IdxDim, h)
			gamma(p+"indexer.q_layernorm.weight", b+"indexer.q_norm.weight")
			gamma(p+"indexer.k_layernorm.weight", b+"indexer.k_norm.weight")
		}
		put(p+"mlp.gate.weight", of("ffn_gate_inp.weight"), q4E, h)
		put(p+"mlp.shared_expert_gate.weight", of("ffn_gate_inp_shexp.weight"), 1, h)
		put(p+"mlp.shared_expert.gate_proj.weight", of("ffn_gate_shexp.weight"), q4SharedI, h)
		put(p+"mlp.shared_expert.up_proj.weight", of("ffn_up_shexp.weight"), q4SharedI, h)
		put(p+"mlp.shared_expert.down_proj.weight", of("ffn_down_shexp.weight"), h, q4SharedI)
		for _, part := range []string{"gate", "up", "down"} {
			var stack []float64
			for e := range q4E {
				name := fmt.Sprintf("%smlp.experts.%d.%s_proj.weight", p, e, part)
				scale := []float32{0.3, 0.4, 0.35, 0.45}
				stack = append(stack, fp8(name, 256, 256, func(r, c int) float64 { return float64(scale[r/128*2+c/128]) })...)
				entries = append(entries, safetensors.Entry{Name: name + "_scale_inv", DType: "F32", Shape: []int64{2, 2}, Data: sliceAsBytes(scale)})
			}
			m.t[b+"ffn_"+part+"_exps.weight"] = ncMat{rows: q4E * 256, cols: 256, v: stack}
		}
		if l == q4PLELayer {
			p := p + "ple."
			const emb = (q4NGram - 1) * q4PerN * q4RowDim
			put(p+"key_proj.weight", of("ple_key.weight"), wide, emb)
			put(p+"value_proj.weight", of("ple_value.weight"), h, emb)
			for _, norm := range []string{"key", "query", "conv"} {
				gamma(p+"norm_"+norm+".weight", b+"ple_norm_"+norm+".weight")
			}
			put(p+"conv1d.weight", of("ple_conv1d.weight"), wide, 1, q4Conv)
			p += "ple_embedding."
			ints(p+"layer_multipliers", q4Mult)
			ints(p+"ngram_heads_offsets", q4Offsets)
			ints(p+"ngram_heads_vocab_sizes", q4Vocabs)
			put(p+"ngram_embedding.weight_scale", []float64{1.5}, 1)
			var table []float64
			for shard := range 2 {
				table = append(table, fp8(fmt.Sprintf("%sngram_embedding.shard_%d.weight", p, shard), q4TableRows/2, q4RowDim, func(int, int) float64 { return 1.5 })...)
			}
			m.t["per_layer_token_embd.weight"] = ncMat{rows: q4TableRows, cols: q4RowDim, v: table}
		}
	}
	vocab := map[string]int{}
	for i := range q4Vocab {
		vocab[tfDecode([]int{i})] = i
	}
	dir := t.TempDir()
	for name, content := range map[string]any{
		"config.json": map[string]any{"model_type": "qwen4_moe", "text_config": map[string]any{
			"hidden_size": h, "num_hidden_layers": q4Layers, "layer_types": kinds, "num_attention_heads": q4Heads, "num_key_value_heads": q4KV, "head_dim": q4HD,
			"hc_count": q4S, "hc_lowrank": q4Rank, "indexer_budget": q4TopK, "indexer_compress_ratio": q4Block, "indexer_head_dim": q4IdxDim, "indexer_n_heads": q4IdxHeads,
			"linear_conv_kernel_dim": q4Conv, "linear_key_head_dim": hd, "linear_value_head_dim": hd, "linear_num_key_heads": q4KH, "linear_num_value_heads": q4VH,
			"max_position_embeddings": 1024, "moe_intermediate_size": expI, "shared_expert_intermediate_size": q4SharedI, "num_experts": q4E, "num_experts_per_tok": q4K,
			"rms_norm_eps": 1e-6, "vocab_size": q4Vocab, "partial_rotary_factor": float64(q4Rot) / q4HD, "eos_token_id": q4EOS, "ngram_size": q4NGram, "heads_per_ngram": q4PerN,
			"ple_embed_dim": (q4NGram - 1) * q4PerN * q4RowDim, "ple_conv_kernel_size": q4Conv, "ple_layer_ids": []int{q4PLELayer + 1}, "rope_parameters": map[string]any{"rope_theta": 10000}}},
		"tokenizer.json":         map[string]any{"model": map[string]any{"vocab": vocab}},
		"generation_config.json": map[string]any{"eos_token_id": 100},
	} {
		data, err := json.Marshal(content)
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(filepath.Join(dir, name), data, 0o644))
	}
	m.stored = q4Layers * q4E * 3 * h * expI
	path := filepath.Join(dir, "model.safetensors")
	require.NoError(t, safetensors.WriteFile(path, entries))
	return path, m
}

// q4StreamNorm normalises every stream of a [S*H] vector on its own.
func q4StreamNorm(x, w []float64) []float64 {
	var out []float64
	q4H := len(x) / q4S
	for s := 0; s < q4S; s++ {
		out = append(out, rmsnorm(x[s*q4H:(s+1)*q4H], w[s*q4H:(s+1)*q4H], 1e-6)...)
	}
	return out
}

// q4Rotate rotates by a three-axis position: the frequencies go T H W T H W ... until H and W have theirs, the rest is T.
func q4Rotate(v []float64, axes [3]int) {
	for d := 0; d < q4Rot/2; d++ {
		pos := axes[0]
		if d%3 == 1 && d/3 < q4Sections[1] {
			pos = axes[1]
		} else if d%3 == 2 && d/3 < q4Rot/2-q4Sections[0]-q4Sections[1] {
			pos = axes[2]
		}
		c, s := math.Cos(float64(pos)*math.Pow(10000, -2*float64(d)/q4Rot)), math.Sin(float64(pos)*math.Pow(10000, -2*float64(d)/q4Rot))
		a, b := v[d], v[d+q4Rot/2]
		v[d], v[d+q4Rot/2] = a*c-b*s, a*s+b*c
	}
}

// mix is the hyper-connection in front of a block: its input and the weight each stream gives the block's output.
func (m *q4Model) mix(res []float64, norm, down, up string) (mixed, inject []float64) {
	xn := q4StreamNorm(res, m.t[norm].v)
	v := m.t[down].mul(xn)
	lo := make([]float64, q4Rank)
	for i := range lo {
		lo[i] = silu(v[i] / q4S)
	}
	for _, x := range v[q4Rank:] {
		inject = append(inject, 2*ncSigmoid(x/q4S))
	}
	gate := m.t[up].mul(lo)
	mixed = make([]float64, m.h)
	for i, x := range xn {
		mixed[i%m.h] += x * ncSigmoid(gate[i]) / q4S
	}
	return mixed, inject
}

// ngram adds the n-gram embedding of all positions to the streams.
func (m *q4Model) ngram(p string, toks []int, res [][]float64) {
	table := m.t["per_layer_token_embd.weight"]
	convIn, w := make([][]float64, len(toks)), m.t[p+"ple_conv1d.weight"]
	gated := make([][]float64, len(toks))
	for i := range toks {
		var ctx [q4NGram]uint64
		cut := false
		for j := range ctx {
			tok := q4EOS
			if i-j >= 0 {
				tok = toks[i-j]
			}
			if j > 0 {
				cut = cut || tok == q4EOS
				if cut {
					tok = q4EOS
				}
			}
			ctx[j] = uint64(tok)
		}
		var emb []float64
		for n := 2; n <= q4NGram; n++ {
			var h uint64
			for j := 0; j < n; j++ {
				h ^= ctx[j] * q4Mult[j]
			}
			for k := (n - 2) * q4PerN; k < (n-1)*q4PerN; k++ {
				row := int(h%q4Vocabs[k] + q4Offsets[k])
				emb = append(emb, table.v[row*q4RowDim:(row+1)*q4RowDim]...)
			}
		}
		key := q4StreamNorm(m.t[p+"ple_key.weight"].mul(emb), m.t[p+"ple_norm_key.weight"].v)
		query := q4StreamNorm(res[i], m.t[p+"ple_norm_query.weight"].v)
		value := m.t[p+"ple_value.weight"].mul(emb)
		for s := 0; s < q4S; s++ {
			var dot float64
			for d := s * m.h; d < (s+1)*m.h; d++ {
				dot += key[d] * query[d]
			}
			dot /= math.Sqrt(float64(m.h))
			g := ncSigmoid(math.Copysign(math.Sqrt(math.Max(math.Abs(dot), 1e-6)), dot))
			for _, v := range value {
				gated[i] = append(gated[i], v*g)
			}
		}
		convIn[i] = q4StreamNorm(gated[i], m.t[p+"ple_norm_conv.weight"].v)
	}
	for i := range toks {
		for c := range res[i] {
			var sum float64
			for k := 0; k < q4Conv; k++ {
				if at := i - (q4Conv-1-k)*q4NGram; at >= 0 {
					sum += w.v[c*q4Conv+k] * convIn[at][c]
				}
			}
			res[i][c] += gated[i][c] + silu(sum)
		}
	}
}

func (m *q4Model) deltaNet(p string, x [][]float64) [][]float64 {
	key, conv := q4KH*m.hd, (2*q4KH+q4VH)*m.hd
	n := len(x)
	raw, out := make([][]float64, n), make([][]float64, n)
	state := make([]float64, q4VH*m.hd*m.hd) // [head][key dim][value dim]
	w, a, dt, norm := m.t[p+"ssm_conv1d.weight"], m.t[p+"ssm_a"].v, m.t[p+"ssm_dt.bias"].v, m.t[p+"ssm_norm.weight"].v
	l2 := func(v []float64) {
		var ss float64
		for _, f := range v {
			ss += f * f
		}
		for i := range v {
			v[i] /= math.Sqrt(ss + 1e-6)
		}
	}
	for i := range x {
		raw[i] = m.t[p+"attn_qkv_gate.weight"].mul(x[i])
		ba := m.t[p+"ssm_beta_alpha.weight"].mul(x[i])
		mixed := make([]float64, conv)
		for c := range mixed {
			for k := 0; k < q4Conv; k++ {
				if at := i - (q4Conv - 1 - k); at >= 0 {
					mixed[c] += w.v[c*q4Conv+k] * raw[at][c]
				}
			}
			mixed[c] = silu(mixed[c])
		}
		for h := 0; h < q4KH; h++ {
			l2(mixed[h*m.hd : (h+1)*m.hd])
			l2(mixed[key+h*m.hd : key+(h+1)*m.hd])
		}
		var all []float64
		for h := 0; h < q4VH; h++ {
			kh := h % q4KH
			q, k, v := mixed[kh*m.hd:(kh+1)*m.hd], mixed[key+kh*m.hd:key+(kh+1)*m.hd], mixed[2*key+h*m.hd:2*key+(h+1)*m.hd]
			st := state[h*m.hd*m.hd : (h+1)*m.hd*m.hd]
			decay := math.Exp(a[h] * math.Log1p(math.Exp(ba[q4VH+h]+dt[h])))
			beta := ncSigmoid(ba[h])
			read := make([]float64, m.hd)
			for r := range k {
				for c := range v {
					st[r*m.hd+c] *= decay
					read[c] += k[r] * st[r*m.hd+c]
				}
			}
			ans := make([]float64, m.hd)
			for r := range k {
				for c := range v {
					st[r*m.hd+c] += beta * k[r] * (v[c] - read[c])
					ans[c] += q[r] / math.Sqrt(float64(m.hd)) * st[r*m.hd+c]
				}
			}
			ans = rmsnorm(ans, norm, 1e-6)
			for c := range ans {
				ans[c] *= ncSigmoid(raw[i][conv+h*m.hd+c])
			}
			all = append(all, ans...)
		}
		out[i] = m.t[p+"ssm_out.weight"].mul(all)
	}
	return out
}

// q4Image is an image in the prompt of the reference: the embeddings that take the place of the tokens from first on, width of them per row.
type q4Image struct {
	first, width int
	embeds       [][]float64
}

// at is the three-axis position of token i: an image occupies as many positions as its longer side.
func (m *q4Model) at(i int) [3]int {
	im := m.image
	k := i - im.first
	switch {
	case len(im.embeds) == 0 || k < 0:
		return [3]int{i, i, i}
	case k < len(im.embeds):
		return [3]int{im.first, im.first + k/im.width, im.first + k%im.width}
	}
	i += max(im.width, len(im.embeds)/im.width) - len(im.embeds)
	return [3]int{i, i, i}
}

func (m *q4Model) attention(p string, x [][]float64, sparse bool) [][]float64 {
	n := len(x)
	q, gate, k, v, out := make([][]float64, n), make([][]float64, n), make([][]float64, n), make([][]float64, n), make([][]float64, n)
	iq, ik := make([][]float64, n), make([][]float64, n)
	for i := range x {
		raw := m.t[p+"attn_q.weight"].mul(x[i])
		k[i], v[i] = m.t[p+"attn_k.weight"].mul(x[i]), m.t[p+"attn_v.weight"].mul(x[i])
		k[i] = rmsnorm(k[i], m.t[p+"attn_k_norm.weight"].v, 1e-6)
		q4Rotate(k[i], m.at(i))
		for h := 0; h < q4Heads; h++ {
			hq := rmsnorm(raw[2*h*q4HD:(2*h+1)*q4HD], m.t[p+"attn_q_norm.weight"].v, 1e-6)
			q4Rotate(hq, m.at(i))
			q[i], gate[i] = append(q[i], hq...), append(gate[i], raw[(2*h+1)*q4HD:(2*h+2)*q4HD]...)
		}
		ik[i] = m.t[p+"indexer.k_proj.weight"].mul(x[i])
		iraw := m.t[p+"indexer.q_proj.weight"].mul(x[i])
		for h := 0; h < q4IdxHeads; h++ {
			hq := rmsnorm(iraw[h*q4IdxDim:(h+1)*q4IdxDim], m.t[p+"indexer.q_norm.weight"].v, 1e-6)
			q4Rotate(hq, m.at(i))
			iq[i] = append(iq[i], hq...)
		}
	}
	var blocks [][]float64
	for b := 0; (b+1)*q4Block <= n; b++ {
		mean := make([]float64, q4IdxDim)
		for j := 0; j < q4Block; j++ {
			for d := range mean {
				mean[d] += ik[b*q4Block+j][d] / q4Block
			}
		}
		mean = rmsnorm(mean, m.t[p+"indexer.k_norm.weight"].v, 1e-6)
		q4Rotate(mean, m.at(b*q4Block))
		blocks = append(blocks, mean)
	}
	for i := range x {
		visible := (i + 1) / q4Block
		keep := make([]bool, i+1)
		for j := range keep {
			keep[j] = !sparse || j >= visible*q4Block
		}
		if sparse {
			score, order := make([]float64, visible), make([]int, visible)
			for b := range score {
				order[b] = b
				for h := 0; h < q4IdxHeads; h++ {
					var dot float64
					for d := 0; d < q4IdxDim; d++ {
						dot += iq[i][h*q4IdxDim+d] * blocks[b][d]
					}
					score[b] += math.Max(dot, 0) / math.Sqrt(q4IdxDim)
				}
			}
			sort.SliceStable(order, func(a, b int) bool { return score[order[a]] > score[order[b]] })
			for _, b := range order[:min(visible, q4TopK/q4Block)] {
				for j := 0; j < q4Block; j++ {
					keep[b*q4Block+j] = true
				}
			}
		}
		var all []float64
		for h := 0; h < q4Heads; h++ {
			sc, mx := make([]float64, i+1), math.Inf(-1)
			for j := range sc {
				for d := 0; d < q4HD; d++ {
					sc[j] += q[i][h*q4HD+d] * k[j][d] / math.Sqrt(q4HD)
				}
				if keep[j] {
					mx = math.Max(mx, sc[j])
				}
			}
			acc, den := make([]float64, q4HD), 0.0
			for j := range sc {
				if !keep[j] {
					continue
				}
				w := math.Exp(sc[j] - mx)
				den += w
				for d := range acc {
					acc[d] += w * v[j][d]
				}
			}
			for d := range acc {
				acc[d] = acc[d] / den * ncSigmoid(gate[i][h*q4HD+d])
			}
			all = append(all, acc...)
		}
		out[i] = m.t[p+"attn_output.weight"].mul(all)
	}
	return out
}

func (m *q4Model) experts(p string, x []float64) []float64 {
	swiglu := func(g, u, d ncMat) []float64 {
		gv, uv := g.mul(x), u.mul(x)
		for i := range gv {
			gv[i] = silu(gv[i]) * uv[i]
		}
		return d.mul(gv)
	}
	unit := func(name string, e int) ncMat {
		w := m.t[p+name]
		rows := w.rows / q4E
		return ncMat{rows: rows, cols: w.cols, v: w.v[e*rows*w.cols : (e+1)*rows*w.cols]}
	}
	logits, order := m.t[p+"ffn_gate_inp.weight"].mul(x), make([]int, q4E)
	for e := range order {
		order[e] = e
	}
	sort.SliceStable(order, func(a, b int) bool { return logits[order[a]] > logits[order[b]] })
	var tot float64
	for _, e := range order[:q4K] {
		tot += math.Exp(logits[e])
	}
	out := swiglu(m.t[p+"ffn_gate_shexp.weight"], m.t[p+"ffn_up_shexp.weight"], m.t[p+"ffn_down_shexp.weight"])
	g := ncSigmoid(m.t[p+"ffn_gate_inp_shexp.weight"].mul(x)[0])
	for i := range out {
		out[i] *= g
	}
	for _, e := range order[:q4K] {
		for i, y := range swiglu(unit("ffn_gate_exps.weight", e), unit("ffn_up_exps.weight", e), unit("ffn_down_exps.weight", e)) {
			out[i] += math.Exp(logits[e]) / tot * y
		}
	}
	return out
}

// forward returns the logits at every position.
func (m *q4Model) forward(toks []int, sparse bool) [][]float64 {
	res := make([][]float64, len(toks))
	for i, tk := range toks {
		emb := m.t["token_embd.weight"].v[tk*m.h : (tk+1)*m.h]
		if k := i - m.image.first; k >= 0 && k < len(m.image.embeds) {
			emb = m.image.embeds[k]
		}
		for s := 0; s < q4S; s++ {
			res[i] = append(res[i], emb...)
		}
	}
	block := func(p, part string, run func(x [][]float64) [][]float64) {
		mixed, inject := make([][]float64, len(toks)), make([][]float64, len(toks))
		for i := range res {
			mixed[i], inject[i] = m.mix(res[i], p+part+"_norm.weight", p+part+"_down_inject.weight", p+part+"_up.weight")
		}
		for i, y := range run(mixed) {
			for c := range res[i] {
				res[i][c] += inject[i][c/m.h] * y[c%m.h]
			}
		}
	}
	for l, linear := range q4Linear {
		p := fmt.Sprintf("blk.%d.", l)
		if l == q4PLELayer {
			m.ngram(p, toks, res)
		}
		block(p, "hc_attn", func(x [][]float64) [][]float64 {
			if linear {
				return m.deltaNet(p, x)
			}
			return m.attention(p, x, sparse)
		})
		block(p, "hc_ffn", func(x [][]float64) [][]float64 {
			out := make([][]float64, len(x))
			for i := range x {
				out[i] = m.experts(p, x[i])
			}
			return out
		})
	}
	out := make([][]float64, len(toks))
	for i := range res {
		mixed, _ := m.mix(res[i], "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight")
		out[i] = m.t["output.weight"].mul(mixed)
	}
	return out
}

// greedy continues prompt by n tokens and returns the lead each chosen token had over the second best one.
func (m *q4Model) greedy(prompt []int, n int, sparse bool) (out []int, leads []float64) {
	toks := append([]int(nil), prompt...)
	for len(out) < n {
		lg := m.forward(toks, sparse)[len(toks)-1]
		order := make([]int, len(lg))
		for i := range order {
			order[i] = i
		}
		sort.Slice(order, func(a, b int) bool { return lg[order[a]] > lg[order[b]] })
		leads = append(leads, lg[order[0]]-lg[order[1]])
		toks, out = append(toks, order[0]), append(out, order[0])
	}
	return out, leads
}

func q4Prompts() (prompts [][]int) {
	rng := rand.New(rand.NewSource(99))
	for _, n := range []int{3, 10, 17, 45} {
		p := make([]int, n)
		for i := range p {
			p[i] = 3 + rng.Intn(q4Vocab-3)
		}
		if n > 3 {
			p[n-3] = q4EOS // an EOS cuts the n-grams behind it
		}
		prompts = append(prompts, p)
	}
	return prompts
}

// q4Lead is the lead the reference's choice needs before the engine has to agree: it follows the reference to 1e-6 per logit.
const q4Lead = 1e-4

const q4NewTokens = 12

// q4Want are the tokens the reference continues a prompt with, as far as each led clearly.
func q4Want(t *testing.T, m *q4Model, prompt []int) []int {
	ids, leads := m.greedy(prompt, q4NewTokens, true)
	n := 0
	for n < q4NewTokens && leads[n] > q4Lead {
		n++
	}
	assert.Greater(t, n, q4NewTokens/3)
	return ids[:n]
}

// q4Fixture is a checkpoint and, once their computation is done, the reference answers to the prompts.
type q4Fixture struct {
	prompts [][]int
	path    string
	experts int64
	want    func() [][]int
}

func newQ4Fixture(t *testing.T, path string, model *q4Model, prompts [][]int) q4Fixture {
	want := make([][]int, len(prompts))
	var wg sync.WaitGroup
	for i, p := range prompts {
		wg.Go(func() { want[i] = q4Want(t, model, p) })
	}
	return q4Fixture{prompts, path, model.stored, func() [][]int { wg.Wait(); return want }}
}

// testQwen4GraphConfigGenerations runs whole generations: they are the only observable of most of the configuration.
func testQwen4GraphConfigGenerations(t *testing.T) {
	fixtures := map[string]q4Fixture{} // the references take most of the time, so those of all formats are computed at once
	for name, format := range map[string]q4Format{"Q4_1": q4Q41, "Q4_K_M": q4KM, "ternary": q4T} {
		path, model := writeTinyQwen4GGUF(t, 5, format)
		prompts := q4Prompts()
		if format.ternary {
			prompts = prompts[:2] // its blocks need a wide model, which makes the reference slow
		}
		fixtures[name] = newQ4Fixture(t, path, model, prompts)
	}
	path, model := writeTinyQwen4Safetensors(t, 5)
	fixtures["FP8 safetensors"] = newQ4Fixture(t, path, model, q4Prompts())
	for name, f := range fixtures {
		for _, platform := range tfSupportedPlatforms(t) {
			check := func(t *testing.T, got []string) {
				t.Helper()
				for i, want := range f.want() {
					assert.True(t, hasTokenPrefix(got[i], want), "prompt %d: want %q, got %q", i, tfDecode(want), got[i])
				}
			}
			load := func(t *testing.T, experts ExpertOptions) *ModelRunner {
				return loadMultiLayer(t, f.path, RunnerOptions{Platform: platform, KVQuant: "fp32", KVBudgetBytes: 64 << 20, Experts: experts})
			}
			for place, experts := range map[string]ExpertOptions{
				"by_the_rule": {}, "hot_warm": {VRAMBytes: f.experts / 3}, "warm": {VRAMBytes: -1}, "cold": {VRAMBytes: -1, HostBytes: f.experts / 2},
			} {
				t.Run(name+"/"+platform.String()+"/experts_"+place, func(t *testing.T) {
					check(t, tfRun(t, load(t, experts), f.prompts, q4NewTokens))
				})
			}
			t.Run(name+"/"+platform.String()+"/several rows", func(t *testing.T) {
				batch := make([][]int32, len(f.prompts))
				for i, p := range f.prompts {
					batch[i] = toInt32(p)
				}
				got, err := load(t, ExpertOptions{}).GenerateBatched(context.Background(), batch, text.SamplingConfig{TopP: 1}, q4NewTokens, nil, nil, nil)
				require.NoError(t, err)
				check(t, got)
			})
			t.Run(name+"/"+platform.String()+"/drafts of a learner", func(t *testing.T) {
				mr := load(t, ExpertOptions{})
				mr.AttachBrain(newStubBrain(t))
				mr.SpeculativeBrain, mr.DraftTokens = true, 8
				check(t, tfRun(t, mr, f.prompts, q4NewTokens))
			})
		}
	}
}

// testQwen4GraphConfigImage checks answers to a prompt with an image, alone and next to a text row, whose positions run differently.
func testQwen4GraphConfigImage(t *testing.T) {
	path, model := writeTinyQwen4GGUF(t, 5, q4Q41)
	const tiles = 5 * 3
	words := func(p []int) []int { // the placeholder only stands for the image
		for i, tok := range p {
			if tok == q4ImagePad {
				p[i]++
			}
		}
		return p
	}
	textRow := words(q4Prompts()[3])
	prompt := slices.Concat(textRow[:6], slices.Repeat([]int{q4ImagePad}, tiles), words(q4Prompts()[1]))
	rng := rand.New(rand.NewSource(11))
	flat, seen := []float32{}, *model
	seen.image = q4Image{first: 6, width: 3}
	for range tiles {
		row := make([]float64, model.h)
		for d := range row {
			flat = append(flat, float32(rng.NormFloat64()*0.5))
			row[d] = float64(flat[len(flat)-1])
		}
		seen.image.embeds = append(seen.image.embeds, row)
	}
	wantImage, wantText := q4Want(t, &seen, prompt), q4Want(t, model, textRow)
	blind, _ := model.greedy(prompt, q4NewTokens, true)
	require.False(t, hasTokenPrefix(tfDecode(blind), wantImage), "the image has to matter")
	for _, platform := range tfSupportedPlatforms(t) {
		t.Run(platform.String(), func(t *testing.T) {
			mr := loadMultiLayer(t, path, RunnerOptions{Platform: platform, KVQuant: "fp32", KVBudgetBytes: 64 << 20})
			embeds, err := mr.Gpuer.Driver.Alloc(int64(len(flat)) * 4)
			require.NoError(t, err)
			defer mr.Gpuer.Driver.Free(embeds)
			require.NoError(t, mr.Gpuer.Driver.MemcpyH2D(embeds, sliceAsBytes(flat)))
			vis := RowVisual{Embeds: embeds, NumTokens: tiles, MRoPEPositionDelta: int32(seen.at(len(prompt))[0] - len(prompt))}
			for i := range prompt {
				p := seen.at(i)
				vis.MRoPETPos, vis.MRoPEHPos, vis.MRoPEWPos = append(vis.MRoPETPos, int32(p[0])), append(vis.MRoPEHPos, int32(p[1])), append(vis.MRoPEWPos, int32(p[2]))
			}
			ask := func(prompts [][]int32, vis []RowVisual) []string {
				got, err := mr.GenerateBatched(context.Background(), prompts, text.SamplingConfig{TopP: 1}, q4NewTokens, nil, nil,
					&BatchedExtras{ImageTokenID: q4ImagePad, RowVisual: vis, MRoPESections: q4Sections})
				require.NoError(t, err)
				return got
			}
			alone := ask([][]int32{toInt32(prompt)}, []RowVisual{vis})
			both := ask([][]int32{toInt32(textRow), toInt32(prompt)}, []RowVisual{{}, vis})
			assert.True(t, hasTokenPrefix(alone[0], wantImage), "want %q, got %q", tfDecode(wantImage), alone[0])
			assert.True(t, hasTokenPrefix(both[1], wantImage), "want %q, got %q", tfDecode(wantImage), both[1])
			assert.True(t, hasTokenPrefix(both[0], wantText), "want %q, got %q", tfDecode(wantText), both[0])
		})
	}
}
