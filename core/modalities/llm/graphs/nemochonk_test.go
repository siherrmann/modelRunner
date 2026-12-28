package graphs

import (
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

// The answers of the graph are checked against a reference in package llm (nemochonk_test.go); here it is about what is emitted where.

func nemoChonkTestConfig() NemoChonkConfig {
	return NemoChonkConfig{
		NemoChonk: formats.NemoChonk{LatentDim: 32, Updates: 3, Activation: 16, IndexEPS: 1e-6, LayerHasFFN: []bool{true, true, false}},
		HiddenDim: 64, Streams: 3, NHeads: 4, NKVHeads: 1, HeadDim: 64, DeltaHeads: 2, ConvKernel: 4, DenseInter: 96, SharedInter: 64,
		NumExperts: 24, TopK: 3, ExpertInter: 64, RouterScale: 3, Experts: make([]blocks.ExpertFormat, 3), IsMoE: []bool{false, true, false}, IsLinear: []bool{true, false, true},
		BatchB: 2, RowsPerSeq: 8, Sparse: TokenIndex{Heads: 4, KeyDim: 32, TopK: 20}, KVSlots: 128,
		DeltaStateOffsets: map[int]uint64{0: 5, 2: 6}, DeltaHistOffset: map[int]uint64{0: 7, 2: 8},
	}
}

func nemoChonkTestLayer(index int) *nemoChonkLayer {
	cfg := nemoChonkTestConfig()
	return newNemoChonkLayer(cfg, CreateNemoChonkScratch(cfg), nemoChonkTestLayouts()[index], 1<<20, index)
}

func nemoChonkTestLayouts() []gkvcache.TransformerWeightsLayout {
	extra := map[string]gkvcache.ExtraTensor{"attn_q.weight": {Offset: 1000, Quant: backend.QUANT_Q_8_0}, "hc_attn_mix.weight": {Offset: 2000}, "hc_attn_write.weight": {Offset: 3000},
		"hc_attn_read.weight": {Offset: 4000}, "attn_norm.weight": {Offset: 5000}, "output_norm.weight": {Offset: 6000}, "hc_head_read.weight": {Offset: 7000}}
	out := make([]gkvcache.TransformerWeightsLayout, 3)
	for i := range out {
		out[i] = gkvcache.TransformerWeightsLayout{Extra: extra, RMSNormEPS: 1e-5, IsLinearAttn: i != 1}
	}
	return out
}

// count is how often code occurs in ops.
func count(ops []gprogram.VMOpCode, code gprogram.VMOpCode) (n int) {
	for _, op := range ops {
		if op == code {
			n++
		}
	}
	return n
}

// codes are the opcodes that emit adds.
func codes(t *testing.T, emit emitter) (out []gprogram.VMOpCode) {
	t.Helper()
	for _, op := range emittedOps(t, emit) {
		out = append(out, gprogram.VMOpCode(op.OpCode))
	}
	return out
}

func TestNemoChonkConfig_rows(t *testing.T) {
	t.Run("sequences times rows, at least one", func(t *testing.T) {
		assert.Equal(t, 16, nemoChonkTestConfig().rows())
		assert.Equal(t, 1, NemoChonkConfig{}.rows())
	})
}

func TestNemoChonkConfig_Delta(t *testing.T) {
	t.Run("the widths of the packed matrices", func(t *testing.T) {
		d := nemoChonkTestConfig().Delta()
		assert.Equal(t, 2*(128+3*(128+64)), d.MixedDim())
		assert.Equal(t, 2*(1+3+64), d.ControlDim())
	})
}

func TestCreateNemoChonkScratch(t *testing.T) {
	cfg := nemoChonkTestConfig()
	s := CreateNemoChonkScratch(cfg)
	const rows = 16
	t.Run("what outlives a block is not shared", func(t *testing.T) {
		assert.Zero(t, s.HiddenIn)
		assert.GreaterOrEqual(t, s.in, s.streams+3*rows*64)
		for _, part := range []uint64{s.q, s.mixRaw, s.act} {
			assert.GreaterOrEqual(t, part, s.out+rows*64)
		}
	})
	t.Run("room for the largest part", func(t *testing.T) {
		assert.GreaterOrEqual(t, s.TotalFloats, max(s.delta+rows*128, s.moeScratch+gprogram.MoEScratchLayout(rows, 3).Floats))
	})
	t.Run("the selection needs more", func(t *testing.T) {
		cfg.Select, cfg.KVSlots = true, 4096
		assert.Greater(t, CreateNemoChonkScratch(cfg).TotalFloats, s.TotalFloats)
	})
}

func TestNemoChonkKVSpec(t *testing.T) {
	c := nemoChonkTestConfig()
	l := kvlayout.Build(NemoChonkKVSpec(c, 128, 2))
	t.Run("the attention layer and its index layer have regions", func(t *testing.T) {
		assert.Len(t, l.KOffsetMap, 2)
		assert.Equal(t, [2]int{1, 64}, [2]int{l.HeadsOf[1], l.DimOf[1]})
		assert.Equal(t, [2]int{1, 32}, [2]int{l.HeadsOf[4], l.DimOf[4]})
		assert.Equal(t, uint64(128*(64+32)), l.TotalKFloats)
	})
}

func TestNewNemoChonkLayer(t *testing.T) {
	t.Run("an attention layer knows its planes", func(t *testing.T) {
		n := nemoChonkTestLayer(1)
		assert.Equal(t, [4]uint64{0, 128 * 96, 128 * 64, 128*96 + 128*64}, [4]uint64{n.kOff, n.vOff, n.idxK, n.idxV})
	})
	t.Run("a recurrent one has none", func(t *testing.T) {
		n := nemoChonkTestLayer(0)
		assert.Zero(t, n.vOff)
	})
}

func TestNemoChonkLayer_weight(t *testing.T) {
	t.Run("the role's offset behind the layer base", func(t *testing.T) {
		assert.Equal(t, uint64(1<<20+1000), nemoChonkTestLayer(0).weight("attn_q.weight"))
	})
}

func TestNemoChonkLayer_gemm(t *testing.T) {
	t.Run("every row of the dispatch, in the format of its role", func(t *testing.T) {
		n := nemoChonkTestLayer(0)
		got := emittedOps(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return n.gemm(b, 1, "attn_q.weight", 2, 64, 256)
		})
		want := emittedOps(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return b.QuantizedGEMM(1, n.weight("attn_q.weight"), 2, 16, 64, 256, gprogram.QUANT_Q_8_0)
		})
		assert.Equal(t, want, got)
	})
}

func TestNemoChonkLayer_read(t *testing.T) {
	t.Run("the streams with weight and norm", func(t *testing.T) {
		n := nemoChonkTestLayer(0)
		got := emittedOps(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return n.read(b, "hc_attn_read.weight", "attn_norm.weight", 9)
		})
		want := emittedOps(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return b.StreamRead(n.s.streams, 1<<20+4000, 1<<20+5000, 9, 16, 3, 64, 1e-5)
		})
		assert.Equal(t, want, got)
	})
}

func TestNemoChonkLayer_write(t *testing.T) {
	t.Run("the block output into the streams", func(t *testing.T) {
		n := nemoChonkTestLayer(0)
		got := emittedOps(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder { return n.write(b, "hc_attn") })
		want := emittedOps(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return b.StreamWrite(n.s.out, 1<<20+2000, 1<<20+3000, n.s.streams, 16, 3, 64)
		})
		assert.Equal(t, want, got)
	})
}

func TestNemoChonkLayer_unit(t *testing.T) {
	t.Run("up, activation, down", func(t *testing.T) {
		got := codes(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return nemoChonkTestLayer(0).unit(b, "ffn_up.weight", "ffn_down.weight", 96, 3)
		})
		assert.Len(t, got, 3)
		assert.Equal(t, gprogram.OP_CLAMPED_SQUARE_RELU, got[1])
	})
}

func TestNemoChonkLayer_attention(t *testing.T) {
	emit := func(sparse bool) []gprogram.VMOpCode {
		return codes(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			n := nemoChonkTestLayer(1)
			n.cfg.Select = sparse
			return n.attention(b)
		})
	}
	t.Run("the index is stored in any case, and read by the sparse form only", func(t *testing.T) {
		for _, sparse := range []bool{false, true} {
			ops := emit(sparse)
			assert.Equal(t, 2, count(ops, gprogram.OP_KV_STORE), "K/V and index keys")
			assert.Equal(t, sparse, slices.Contains(ops, gprogram.OP_TOKEN_SELECT))
			assert.Equal(t, sparse, slices.Contains(ops, gprogram.OP_FLASH_ATTENTION_MASKED))
		}
	})
}

func TestNemoChonkLayer_deltaProduct(t *testing.T) {
	t.Run("state and history of the layer", func(t *testing.T) {
		n := nemoChonkTestLayer(2)
		ops := emittedOps(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder { return n.deltaProduct(b) })
		assert.Len(t, ops, 5)
		assert.Equal(t, uint32(gprogram.OP_DELTA_PRODUCT), ops[3].OpCode)
		assert.Equal(t, uint32(6), ops[3].Pad[1])
	})
}

func TestNemoChonkLayer_experts(t *testing.T) {
	t.Run("routed by the shortcut, in the latent space", func(t *testing.T) {
		n := nemoChonkTestLayer(1)
		ops := emittedOps(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder { return n.experts(b) })
		for _, op := range ops {
			switch gprogram.VMOpCode(op.OpCode) {
			case gprogram.OP_MOE_ROUTE:
				assert.Equal(t, n.s.shortcut, op.InBOffset)
			case gprogram.OP_MOE_UP:
				assert.Equal(t, [2]int32{32, 64}, [2]int32{op.DimM, op.DimN})
			case gprogram.OP_SCALE: // the selection mask leaves NaN bits in this memory
				assert.NotEqual(t, op.InAOffset, op.OutOffset)
			}
		}
	})
}

func TestNemoChonkStack(t *testing.T) {
	cfg := nemoChonkTestConfig()
	stack := func(layers int) Stack {
		return NemoChonkStack(cfg, CreateNemoChonkScratch(cfg), layers, nemoChonkTestLayouts(), nil, []uint64{1 << 20, 2 << 20, 3 << 20})
	}
	codesOf := func(s Stack) []gprogram.VMOpCode {
		return codes(t, func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder { return emitStack(t, s) })
	}
	t.Run("one mix per block, one read per block, shortcut and head", func(t *testing.T) {
		s := stack(3)
		assert.Equal(t, 3, s.NumLayers)
		assert.Equal(t, 3+2, count(codesOf(s), gprogram.OP_STREAM_WRITE))
		assert.Equal(t, 3+2+1+1, count(codesOf(s), gprogram.OP_STREAM_READ))
		assert.Equal(t, 1, count(codesOf(s), gprogram.OP_MOE_ROUTE))
	})
	t.Run("a stack cut short ends with the next read", func(t *testing.T) {
		s := stack(1)
		assert.Equal(t, 2, s.NumLayers)
		assert.Equal(t, 2, count(codesOf(s), gprogram.OP_STREAM_WRITE))
		assert.Equal(t, 3, count(codesOf(s), gprogram.OP_STREAM_READ))
	})
}

func TestNemoChonkLayer_remember(t *testing.T) {
	t.Run("K/V and index key of the layer", func(t *testing.T) {
		n := nemoChonkTestLayer(1)
		got := codes(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder { return n.remember(b) })
		assert.Equal(t, gprogram.OP_KV_STORE, got[len(got)-1])
		assert.Len(t, got, 6)
	})
}

func TestNemoChonkLayer_recurrenceInputs(t *testing.T) {
	t.Run("shared memory, or room of the layer's own", func(t *testing.T) {
		n := nemoChonkTestLayer(2)
		raw, ctrl := n.recurrenceInputs()
		assert.Equal(t, [2]uint64{n.s.mixRaw, n.s.ctrl}, [2]uint64{raw, ctrl})
		n.cfg.Keep = true
		n.s = CreateNemoChonkScratch(n.cfg)
		raw, ctrl = n.recurrenceInputs()
		assert.Equal(t, n.s.kept+2*n.cfg.keptFloats(), raw)
		assert.LessOrEqual(t, ctrl+uint64(n.cfg.rows()*n.cfg.Delta().ControlDim()), n.s.TotalFloats)
	})
}

func TestNemoChonkLayer_recur(t *testing.T) {
	t.Run("reads the projections and advances the state", func(t *testing.T) {
		n := nemoChonkTestLayer(2)
		ops := emittedOps(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder { return n.recur(b) })
		assert.Len(t, ops, 2)
		assert.Equal(t, n.s.mixRaw, ops[0].InAOffset)
	})
}

func TestNemoChonkConfig_keptFloats(t *testing.T) {
	t.Run("whole blocks of 64 that hold every row", func(t *testing.T) {
		c := nemoChonkTestConfig()
		assert.Zero(t, c.keptFloats()%64)
		assert.GreaterOrEqual(t, c.keptFloats(), uint64(16*(c.Delta().MixedDim()+c.Delta().ControlDim())))
	})
}

func TestNemoChonkConfig_taker(t *testing.T) {
	t.Run("one part behind the other", func(t *testing.T) {
		var cur uint64
		take := nemoChonkTestConfig().taker(&cur) // 16 rows
		assert.Equal(t, []uint64{0, 64, 192}, []uint64{take(3), take(8), take(1)})
	})
}

func TestNemoChonkScratch_blocks(t *testing.T) {
	t.Run("the parts share memory behind the given offset", func(t *testing.T) {
		var s NemoChonkScratch
		s.blocks(nemoChonkTestConfig(), 640)
		assert.Equal(t, [3]uint64{640, 640, 640}, [3]uint64{s.q, s.mixRaw, s.act})
	})
}
