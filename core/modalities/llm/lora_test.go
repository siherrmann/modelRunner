package llm

import (
	"fmt"
	"math/rand"
	"slices"
	"strconv"
	"testing"

	"github.com/siherrmann/gpuer"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/mocks"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
)

// loraMatrix is a matrix of an adapter file filled by next.
func loraMatrix(rows, cols int, next func(i int) float32) *adapter.Tensor {
	m := &adapter.Tensor{Shape: []int{rows, cols}, Data: make([]float32, rows*cols)}
	for i := range m.Data {
		m.Data[i] = next(i)
	}
	return m
}

// randomAdapter is a reproducible adapter for one role of every layer that has it, or for all roles ("").
func randomAdapter(mr *ModelRunner, only string) *adapter.File {
	rng := rand.New(rand.NewSource(3))
	next := func(int) float32 { return float32(rng.NormFloat64()) * 0.1 }
	f := &adapter.File{Meta: map[string]string{"rank": strconv.Itoa(mr.loraRank), "alpha": strconv.Itoa(2 * mr.loraRank)}, Tensors: map[string]*adapter.Tensor{}}
	for l, layout := range mr.layouts {
		for _, role := range LoRARoles {
			slot, ok := layout.LoRA[role]
			if !ok || (only != "" && only != role) {
				continue
			}
			base := fmt.Sprintf("blk.%d.%s", l, role)
			f.Tensors[base+".lora_A"], f.Tensors[base+".lora_B"] = loraMatrix(mr.loraRank, slot.In, next), loraMatrix(slot.Out, mr.loraRank, next)
		}
	}
	return f
}

// loraFile is an adapter of rank 1 with zero matrices for the projections bases, each 2 wide.
func loraFile(bases ...string) *adapter.File {
	f := &adapter.File{Meta: map[string]string{"rank": "1", "alpha": "1"}, Tensors: map[string]*adapter.Tensor{}}
	zero := func(int) float32 { return 0 }
	for _, base := range bases {
		f.Tensors[base+".lora_A"], f.Tensors[base+".lora_B"] = loraMatrix(1, 2, zero), loraMatrix(2, 1, zero)
	}
	return f
}

// loraExtractor serves the shapes of a checkpoint; every other tensor is missing.
func loraExtractor(t *testing.T, dims map[string][]uint64) *mocks.MockLayerWeightExtractor {
	ext := mocks.NewMockLayerWeightExtractor(t)
	ext.EXPECT().GetTensorInfo(mock.Anything).RunAndReturn(func(name string) (formats.TensorInfo, bool) {
		d, ok := dims[name]
		return formats.TensorInfo{Name: name, Dims: d}, ok
	}).Maybe()
	return ext
}

func TestPlanLoRA(t *testing.T) {
	ext := loraExtractor(t, map[string][]uint64{"blk.0.attn_q.weight": {8, 16}, "blk.1.attn_q.weight": {8, 16}, "blk.1.ffn_up.weight": {8, 100}})
	t.Run("rank 0 plans nothing", func(t *testing.T) {
		floats, widest, err := planLoRA(ext, formats.ModelConfig{}, make([]gkvcache.TransformerWeightsLayout, 2), 0, nil, 0)
		require.NoError(t, err)
		assert.Zero(t, floats)
		assert.Zero(t, widest)
	})
	t.Run("gives every projection aligned slots", func(t *testing.T) {
		layouts := make([]gkvcache.TransformerWeightsLayout, 2)
		floats, widest, err := planLoRA(ext, formats.ModelConfig{}, layouts, 4, nil, 0)
		require.NoError(t, err)
		assert.Equal(t, map[string]gkvcache.LoRASlot{"attn_q": {AOff: 0, BOff: 64, In: 8, Out: 16}}, layouts[0].LoRA)
		assert.Equal(t, map[string]gkvcache.LoRASlot{"attn_q": {AOff: 128, BOff: 192, In: 8, Out: 16}, "ffn_up": {AOff: 256, BOff: 320, In: 8, Out: 100}}, layouts[1].LoRA)
		assert.Equal(t, uint64(320+448), floats)
		assert.Equal(t, 100, widest)
	})
	t.Run("keeps to the targets and the first layer", func(t *testing.T) {
		layouts := make([]gkvcache.TransformerWeightsLayout, 2)
		_, _, err := planLoRA(ext, formats.ModelConfig{}, layouts, 4, []string{"attn"}, 1)
		require.NoError(t, err)
		assert.Empty(t, layouts[0].LoRA)
		assert.Equal(t, 4, layouts[0].LoRARank)
		assert.Len(t, layouts[1].LoRA, 1)
	})
	t.Run("a checkpoint without such projections is an error", func(t *testing.T) {
		_, _, err := planLoRA(loraExtractor(t, nil), formats.ModelConfig{}, make([]gkvcache.TransformerWeightsLayout, 1), 4, nil, 0)
		assert.ErrorContains(t, err, "no")
	})
}

func TestAdaptedShape(t *testing.T) {
	ext := loraExtractor(t, map[string][]uint64{
		"blk.3.attn_q.weight": {8, 16}, "blk.3.ffn_up.weight": {8, 16, 2}, qwen4LayerName(3, "linear_attn.out_proj.weight"): {8, 32},
	})
	t.Run("a GGUF tensor counts the input first", func(t *testing.T) {
		in, out, ok := adaptedShape(ext, formats.ModelConfig{}, 3, "attn_q")
		assert.Equal(t, []any{8, 16, true}, []any{in, out, ok})
	})
	t.Run("a Qwen 4 tensor has its own name and counts the output first", func(t *testing.T) {
		in, out, ok := adaptedShape(ext, formats.ModelConfig{Qwen4: &formats.Qwen4Config{}}, 3, "ssm_out")
		assert.Equal(t, []any{32, 8, true}, []any{in, out, ok})
	})
	t.Run("a missing or a stacked tensor has none", func(t *testing.T) {
		for _, role := range []string{"attn_k", "ffn_up"} {
			_, _, ok := adaptedShape(ext, formats.ModelConfig{}, 3, role)
			assert.False(t, ok, role)
		}
	})
}

func TestInStoredOrder(t *testing.T) {
	// 2 key heads and 4 value heads of width 1: the value heads 0 1 2 3 are stored as 0 2 1 3
	cfg := formats.ModelConfig{SSMGroupCount: 2, SSMTimeStepRank: 4, SSMStateSize: 1, Qwen4: &formats.Qwen4Config{}}
	t.Run("the outputs of the value heads move", func(t *testing.T) {
		b := []float32{0, 1, 2, 3}
		_, stored := inStoredOrder(cfg, "attn_gate", 1, nil, b)
		assert.Equal(t, []float32{0, 2, 1, 3}, stored)
		assert.Equal(t, []float32{0, 1, 2, 3}, b, "the adapter keeps its order")
	})
	t.Run("queries and keys in front of them stay", func(t *testing.T) {
		_, stored := inStoredOrder(cfg, "attn_qkv", 1, nil, []float32{10, 11, 12, 13, 0, 1, 2, 3})
		assert.Equal(t, []float32{10, 11, 12, 13, 0, 2, 1, 3}, stored)
	})
	t.Run("the output projection reads them", func(t *testing.T) {
		stored, _ := inStoredOrder(cfg, "ssm_out", 2, []float32{0, 1, 2, 3, 4, 5, 6, 7}, nil)
		assert.Equal(t, []float32{0, 2, 1, 3, 4, 6, 5, 7}, stored)
	})
	t.Run("any other role and model stay", func(t *testing.T) {
		a, b := []float32{0, 1, 2, 3}, []float32{0, 1, 2, 3}
		sa, sb := inStoredOrder(cfg, "ffn_up_shexp", 1, a, b)
		assert.Equal(t, [][]float32{a, b}, [][]float32{sa, sb})
		cfg.Qwen4 = nil
		_, sb = inStoredOrder(cfg, "attn_gate", 1, a, b)
		assert.Equal(t, b, sb)
	})
}

func TestModelRunner_SetAdapter(t *testing.T) {
	t.Run("an adapter of Qwen 4 equals the weights it is merged into", func(t *testing.T) {
		path, model := writeTinyQwen4GGUF(t, 5, q4Q41)
		mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 64 << 20, LoRARank: 4})
		f := randomAdapter(mr, "")
		require.NoError(t, mr.SetAdapter(f, "random"))
		assert.Equal(t, "random", mr.ActiveAdapter())
		prompt := q4Prompts()[2]
		before := q4Want(t, model, prompt)
		q4Merge(t, model, f)
		want := q4Want(t, model, prompt)
		require.NotEqual(t, before, want, "the adapter has to matter")
		got := tfRun(t, mr, [][]int{prompt}, q4NewTokens)[0]
		assert.True(t, hasTokenPrefix(got, want), "want %q, got %q", tfDecode(want), got)
		require.NoError(t, mr.ClearAdapter())
		got = tfRun(t, mr, [][]int{prompt}, q4NewTokens)[0]
		assert.True(t, hasTokenPrefix(got, before), "want %q, got %q", tfDecode(before), got)
	})
	t.Run("refuses an adapter the model has no room for", func(t *testing.T) {
		path, _ := writeTinyQwen4GGUF(t, 5, q4Q41)
		mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 64 << 20, LoRARank: 1})
		assert.ErrorContains(t, mr.SetAdapter(&adapter.File{Meta: map[string]string{"rank": "2"}}, "x"), "rank 2")
		assert.ErrorContains(t, mr.SetAdapter(loraFile(), "x"), "no tensors")
		assert.ErrorContains(t, mr.SetAdapter(loraFile("blk.99.attn_q"), "x"), "does not name a block")
		assert.ErrorContains(t, mr.SetAdapter(loraFile("blk.0.router"), "x"), "no router projection")
		assert.ErrorContains(t, mr.SetAdapter(loraFile("blk.0.ffn_up_shexp"), "x"), "in the model")
		assert.ErrorContains(t, (&ModelRunner{}).SetAdapter(loraFile(), "x"), "without adapter support")
	})
}

// q4Merge adds an adapter in the checkpoint's order to the weights of the reference, which lie in the order of the GGUF: queries, keys, values and
// gate of a DeltaNet layer in one matrix, the value heads tiled.
func q4Merge(t *testing.T, m *q4Model, f *adapter.File) {
	pairs, err := f.Pairs()
	require.NoError(t, err)
	require.NotEmpty(t, pairs)
	rep, key, value := q4VH/q4KH, q4KH*m.hd, q4VH*m.hd
	tiled := func(i int) int { // where unit i of the value heads lies
		head := i / m.hd
		return (head%rep*q4KH+head/rep)*m.hd + i%m.hd
	}
	same := func(i int) int { return i }
	for _, p := range pairs {
		layer, role, ok := parseLoRABase(p.Base)
		require.True(t, ok, p.Base)
		name, row, col := p.Base, same, same
		switch role {
		case "attn_qkv":
			name = fmt.Sprintf("blk.%d.attn_qkv_gate", layer)
			row = func(i int) int {
				if i < 2*key {
					return i
				}
				return 2*key + tiled(i-2*key)
			}
		case "attn_gate":
			name = fmt.Sprintf("blk.%d.attn_qkv_gate", layer)
			row = func(i int) int { return 2*key + value + tiled(i) }
		case "ssm_out":
			col = tiled
		}
		w, ok := m.t[name+".weight"]
		require.True(t, ok, name)
		rank, in := f.Rank(), p.A.Shape[1]
		for r := range p.B.Shape[0] {
			for c := range in {
				for k := range rank {
					w.v[row(r)*w.cols+col(c)] += float64(f.Scale()) * float64(p.B.Data[r*rank+k]) * float64(p.A.Data[k*in+c])
				}
			}
		}
	}
}

func TestParseLoRABase(t *testing.T) {
	t.Run("splits the layer and the role", func(t *testing.T) {
		l, role, ok := parseLoRABase("blk.12.attn_q")
		assert.Equal(t, []any{12, "attn_q", true}, []any{l, role, ok})
	})
	t.Run("refuses other names", func(t *testing.T) {
		for _, s := range []string{"layer.1.attn_q", "blk.1", "blk.x.attn_q"} {
			_, _, ok := parseLoRABase(s)
			assert.False(t, ok, s)
		}
	})
}

func TestRoleTargeted(t *testing.T) {
	t.Run("no target means all", func(t *testing.T) {
		assert.True(t, roleTargeted("attn_q", nil))
	})
	t.Run("a target is a part of the name", func(t *testing.T) {
		assert.True(t, roleTargeted("attn_q", []string{"", " attn "}))
		assert.False(t, roleTargeted("ffn_up", []string{"attn"}))
	})
}

func TestRolesOf(t *testing.T) {
	t.Run("lists every role once in order", func(t *testing.T) {
		roles, err := RolesOf(loraFile("blk.1.ffn_up", "blk.0.attn_q", "blk.2.attn_q"))
		require.NoError(t, err)
		assert.Equal(t, []string{"attn_q", "ffn_up"}, roles)
	})
}

func TestMinLayerOf(t *testing.T) {
	t.Run("is the lowest adapted layer", func(t *testing.T) {
		l, err := MinLayerOf(loraFile("blk.7.ffn_up", "blk.3.attn_q"))
		require.NoError(t, err)
		assert.Equal(t, 3, l)
	})
	t.Run("an empty adapter starts at 0", func(t *testing.T) {
		l, err := MinLayerOf(loraFile())
		require.NoError(t, err)
		assert.Zero(t, l)
	})
}

// loraPoolRunner has the first n floats of an adapter pool, all set to one.
func loraPoolRunner(t *testing.T, n int) (mr *ModelRunner, read func() []float32) {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	pool, err := g.Driver.Alloc(int64(n) * 4)
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Driver.Free(pool) })
	ones := slices.Repeat([]float32{1}, n)
	require.NoError(t, g.Driver.MemcpyH2D(pool, loraFloatBytes(ones)))
	return &ModelRunner{Gpuer: g, loraPool: pool, loraRank: 2}, func() []float32 {
		got := make([]float32, n)
		require.NoError(t, g.Driver.MemcpyD2H(loraFloatBytes(got), pool))
		return got
	}
}

func TestModelRunner_LoRARank(t *testing.T) {
	t.Run("the rank it was loaded with", func(t *testing.T) { assert.Equal(t, 3, (&ModelRunner{loraRank: 3}).LoRARank()) })
}

func TestModelRunner_ActiveAdapter(t *testing.T) {
	t.Run("none, then the installed one", func(t *testing.T) {
		mr := &ModelRunner{}
		assert.Empty(t, mr.ActiveAdapter())
		mr.adapterID = "a"
		assert.Equal(t, "a", mr.ActiveAdapter())
	})
}

func TestLoraFloatBytes(t *testing.T) {
	t.Run("the bytes of the values", func(t *testing.T) {
		assert.Equal(t, []byte{0, 0, 128, 63, 0, 0, 0, 64}, loraFloatBytes([]float32{1, 2}))
	})
	t.Run("nothing", func(t *testing.T) { assert.Nil(t, loraFloatBytes(nil)) })
}

func TestModelRunner_loraZero(t *testing.T) {
	t.Run("only the range asked for", func(t *testing.T) {
		mr, read := loraPoolRunner(t, 6)
		require.NoError(t, mr.loraZero(1, 3))
		assert.Equal(t, []float32{1, 0, 0, 0, 1, 1}, read())
	})
	t.Run("more than one chunk", func(t *testing.T) {
		mr, read := loraPoolRunner(t, 1<<20+3)
		require.NoError(t, mr.loraZero(0, 1<<20+2))
		assert.Equal(t, []float32{0, 0, 1}, read()[1<<20:])
	})
}

func TestModelRunner_clearLoRALocked(t *testing.T) {
	t.Run("what the adapter wrote", func(t *testing.T) {
		mr, read := loraPoolRunner(t, 4)
		mr.loraDirty = []loraInstalled{{off: 0, n: 1}, {off: 2, n: 1}}
		require.NoError(t, mr.clearLoRALocked())
		assert.Equal(t, []float32{0, 1, 0, 1}, read())
		assert.Empty(t, mr.loraDirty)
	})
}

func TestModelRunner_ClearAdapter(t *testing.T) {
	t.Run("a model without adapters", func(t *testing.T) { assert.NoError(t, (&ModelRunner{}).ClearAdapter()) })
	t.Run("a closed model", func(t *testing.T) {
		mr, _ := loraPoolRunner(t, 1)
		mr.closed = true
		assert.ErrorContains(t, mr.ClearAdapter(), "closed")
	})
	t.Run("forgets the adapter", func(t *testing.T) {
		mr, read := loraPoolRunner(t, 1)
		mr.adapterID, mr.loraDirty = "a", []loraInstalled{{off: 0, n: 1}}
		require.NoError(t, mr.ClearAdapter())
		assert.Empty(t, mr.ActiveAdapter())
		assert.Equal(t, []float32{0}, read())
	})
}

func TestAllocLoRAPool(t *testing.T) {
	mr, _ := loraPoolRunner(t, 1)
	t.Run("no adapters, no pool", func(t *testing.T) {
		p, err := allocLoRAPool(mr.Gpuer.Driver, 0)
		require.NoError(t, err)
		assert.Nil(t, p)
	})
	t.Run("an empty adapter", func(t *testing.T) {
		p, err := allocLoRAPool(mr.Gpuer.Driver, 5)
		require.NoError(t, err)
		t.Cleanup(func() { _ = mr.Gpuer.Driver.Free(p) })
		got := slices.Repeat([]float32{1}, 5)
		require.NoError(t, mr.Gpuer.Driver.MemcpyD2H(loraFloatBytes(got), p))
		assert.Equal(t, make([]float32, 5), got)
	})
}
