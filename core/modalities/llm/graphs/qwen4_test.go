package graphs

import (
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

// q4Config is a small Qwen4 of four layers (full attention at layer 3, PLE at layer 1) for B sequences of rps rows.
func q4Config(B, rps int) Qwen4Config {
	return Qwen4Config{
		HiddenDim: 32, Streams: 4, LowRank: 8,
		NHeads: 4, NKVHeads: 2, HeadDim: 32, RotaryDim: 16, RopeTheta: 1e7,
		NumVHeads: 4, NumKHeads: 2, DeltaHeadDim: 16,
		NumExperts: 8, TopK: 2, ExpertInter: 16, SharedInter: 16, Experts: q4Experts(gprogram.QUANT_Q_4_1),
		PLELayers: []int{1}, PLEEmbedDim: 32, ConvTaps: 10,
		IndexerHeads: 2, IndexerHeadDim: 32, IndexerBudget: 16, IndexerCompress: 4,
		RMSNormEPS: 1e-6, LayerIsLinearAttn: []bool{true, true, true, false},
		FallbackQuant: gprogram.QUANT_FP_32, BatchB: B, RowsPerSeq: rps, KVSlots: 256,
	}
}

// q4Experts are experts of one format in each of the four layers.
func q4Experts(quant gprogram.VMQuantType) []blocks.ExpertFormat {
	return slices.Repeat([]blocks.ExpertFormat{{MatBytes: 1024, GateUp: quant, Down: quant}}, 4)
}

// q4Roles are every weight role the Qwen4 builder reads.
var q4Roles = []string{
	"attn_hc_norm", "attn_hc_down", "attn_hc_up", "attn_hc_inject", "mlp_hc_norm", "mlp_hc_down", "mlp_hc_up",
	"mlp_hc_inject", "out_hc_norm", "out_hc_down", "out_hc_up",
	"ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv",
	"attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "idx_q", "idx_k", "idx_q_norm", "idx_k_norm",
	"ssm_alpha", "ssm_beta", "ssm_qkv", "ssm_z", "ssm_conv", "ssm_a_dt_norm", "ssm_out",
	"ffn_gate_inp", "shexp_gate", "shexp_up", "shexp_down", "shexp_gate_inp",
}

// q4Layouts gives n layers every role, fp32, at distinct offsets, leaving out the roles in drop.
func q4Layouts(n int, drop ...string) []gkvcache.TransformerWeightsLayout {
	out := make([]gkvcache.TransformerWeightsLayout, n)
	for l := range out {
		extra := map[string]gkvcache.ExtraTensor{}
		for i, r := range q4Roles {
			extra[r] = gkvcache.ExtraTensor{Offset: int64(1024 * i), Quant: backend.QUANT_FP_32}
		}
		for _, r := range drop {
			delete(extra, r)
		}
		out[l] = gkvcache.TransformerWeightsLayout{RefKVLayer: l, Extra: extra}
	}
	return out
}

// q4Mem is the memory plan of c's dispatch with its MoE regions.
func q4Mem(c Qwen4Config) gengine.ActivationMemoryPlan {
	rows := c.rows()
	return gengine.CreateActivationMemoryPlan(c.HiddenDim, c.SharedInter, c.NHeads, c.NKVHeads, c.HeadDim, 0, rows).
		WithMoE(rows, c.NumExperts, c.TopK, c.ExpertInter, c.HiddenDim)
}

func TestQwen4Config_groupStride(t *testing.T) {
	t.Run("one score per group of the context", func(t *testing.T) {
		assert.Equal(t, 64, q4Config(1, 1).groupStride())
	})

	t.Run("never zero", func(t *testing.T) {
		c := q4Config(1, 1)
		c.KVSlots = 2
		assert.Equal(t, 1, c.groupStride())
	})
}

func TestQwen4Config_HasPLE(t *testing.T) {
	t.Run("only the PLE layers", func(t *testing.T) {
		c := q4Config(1, 1)
		assert.True(t, c.HasPLE(1))
		assert.False(t, c.HasPLE(0))
	})
}

func TestQwen4Config_pleIndex(t *testing.T) {
	t.Run("the place in PLELayers, -1 elsewhere", func(t *testing.T) {
		c := q4Config(1, 1)
		c.PLELayers = []int{1, 3}
		assert.Equal(t, 1, c.pleIndex(3))
		assert.Equal(t, -1, c.pleIndex(2))
	})
}

func TestQwen4Config_rows(t *testing.T) {
	t.Run("sequences times rows per sequence, at least one", func(t *testing.T) {
		assert.Equal(t, 6, q4Config(2, 3).rows())
		assert.Equal(t, 1, q4Config(0, 0).rows())
	})
}

func TestQwen4Config_poolBatch(t *testing.T) {
	t.Run("the pool batch when larger than the dispatch", func(t *testing.T) {
		c := q4Config(2, 1)
		assert.Equal(t, 2, c.poolBatch())
		c.PoolBatch = 5
		assert.Equal(t, 5, c.poolBatch())
	})
}

func TestQwen4Config_ConvDim(t *testing.T) {
	t.Run("Q, K and V side by side", func(t *testing.T) {
		assert.Equal(t, 2*2*16+4*16, q4Config(1, 1).ConvDim())
	})
}

func TestQwen4Config_StateFloats(t *testing.T) {
	t.Run("one square state per value head", func(t *testing.T) {
		assert.Equal(t, uint64(4*16*16), q4Config(1, 1).StateFloats())
	})
}

func TestQwen4Config_HistFloats(t *testing.T) {
	t.Run("every tap but the current one", func(t *testing.T) {
		assert.Equal(t, uint64(128*9), q4Config(1, 1).HistFloats())
	})
}

func TestQwen4KVSpec(t *testing.T) {
	c := q4Config(1, 1)
	l := kvlayout.Build(Qwen4KVSpec(c, 256, 2))

	t.Run("a full-attention layer and its index layer have regions, the linear ones none", func(t *testing.T) {
		assert.Len(t, l.KOffsetMap, 2)
		assert.Contains(t, l.KOffsetMap, 3)
		assert.Contains(t, l.KOffsetMap, 7)
	})

	t.Run("the index layer is one head of the index head dim", func(t *testing.T) {
		assert.Equal(t, [2]int{2, 32}, [2]int{l.HeadsOf[3], l.DimOf[3]})
		assert.Equal(t, [2]int{1, 32}, [2]int{l.HeadsOf[7], l.DimOf[7]})
		assert.Equal(t, uint64(256*(2*32+32)), l.TotalKFloats)
		assert.Equal(t, 2*l.PerSeqFloats, l.TotalFloats)
	})
}

func TestIndexedKVSpec(t *testing.T) {
	l := kvlayout.Build(indexedKVSpec([]bool{false, true}, 128, 1, 2, 16, 8))

	t.Run("layer L+l is the index layer of attention layer l", func(t *testing.T) {
		assert.Len(t, l.KOffsetMap, 2)
		assert.Equal(t, [2]int{2, 16}, [2]int{l.HeadsOf[0], l.DimOf[0]})
		assert.Equal(t, [2]int{1, 8}, [2]int{l.HeadsOf[2], l.DimOf[2]})
	})

	t.Run("a linear layer has neither", func(t *testing.T) {
		assert.NotContains(t, l.KOffsetMap, 1)
		assert.NotContains(t, l.KOffsetMap, 3)
	})
}

func TestQwen4StateLayout(t *testing.T) {
	c := q4Config(1, 1)
	sites, st, hi := Qwen4StateLayout(c, 2)

	t.Run("a state and a history per linear layer, a history per PLE layer", func(t *testing.T) {
		assert.Len(t, sites, 7)
		assert.Equal(t, 3*2*c.StateFloats(), st)
		assert.Equal(t, 4*2*c.HistFloats(), hi)
	})

	t.Run("every site of a pool starts where the previous one's regions end", func(t *testing.T) {
		var nextS, nextH uint64
		for _, s := range sites {
			if s.Hist {
				assert.Equal(t, nextH, s.Off)
				nextH += 2 * s.PerSeq
			} else {
				assert.Equal(t, nextS, s.Off)
				nextS += 2 * s.PerSeq
			}
		}
	})
}

func TestQwen4SiteOff(t *testing.T) {
	sites := []Qwen4StateSite{{Layer: 1, Hist: true, PLE: true, Off: 7}, {Layer: 1, Hist: true, Off: 9}}

	t.Run("finds the site of the kind", func(t *testing.T) {
		assert.Equal(t, uint64(7), qwen4SiteOff(sites, 1, true, true))
		assert.Equal(t, uint64(9), qwen4SiteOff(sites, 1, true, false))
	})

	t.Run("zero for a site the layer does not have", func(t *testing.T) {
		assert.Zero(t, qwen4SiteOff(sites, 2, false, false))
	})
}

func TestCreateQwen4Scratch(t *testing.T) {
	c := q4Config(2, 3)
	mem := q4Mem(c)
	s := CreateQwen4Scratch(c, mem)

	t.Run("lays out after the memory plan", func(t *testing.T) {
		assert.Equal(t, mem.HiddenIn, s.Hidden)
		assert.GreaterOrEqual(t, s.Hyper, uint64(mem.TotalAllocFloats))
	})

	t.Run("the QSA regions hold their rows", func(t *testing.T) {
		assert.GreaterOrEqual(t, s.IK-s.IQ, uint64(6*2*32))
		assert.GreaterOrEqual(t, s.Scores-s.IK, uint64(6*32))
		assert.GreaterOrEqual(t, s.Sel-s.Scores, uint64(6*64))
		assert.Greater(t, s.TotalFloats, s.Sel)
	})

	t.Run("no PLE regions without PLE layers", func(t *testing.T) {
		c := q4Config(1, 1)
		c.PLELayers = nil
		assert.Zero(t, CreateQwen4Scratch(c, q4Mem(c)).PLEEmb)
	})

	t.Run("a rotated expert input only with folded experts", func(t *testing.T) {
		assert.Zero(t, s.XRot)
		c := q4Config(2, 3)
		c.ExpertRotation = &blocks.ActivationRotation{Block: 16, SignOffsets: map[int]uint32{32: 0, 16: 32}}
		r := CreateQwen4Scratch(c, q4Mem(c))
		assert.GreaterOrEqual(t, r.TotalFloats-r.XRot, uint64(6*32))
	})
}

func TestQwen4Layer_off(t *testing.T) {
	w := qwen4Layer{base: 100, layout: q4Layouts(1)[0]}

	t.Run("the base plus the role's offset", func(t *testing.T) {
		o, ok := w.off("attn_hc_down")
		require.True(t, ok)
		assert.Equal(t, uint64(100+1024), o)
	})

	t.Run("a missing role reports false", func(t *testing.T) {
		_, ok := w.off("nope")
		assert.False(t, ok)
	})
}

func TestQwen4Layer_quant(t *testing.T) {
	t.Run("the stored format of the role", func(t *testing.T) {
		w := qwen4Layer{layout: q4Layouts(1)[0], fb: gprogram.QUANT_Q_8_0}
		assert.Equal(t, gprogram.QUANT_FP_32, w.quant("idx_q"))
	})
}

func TestQwen4Builder_w(t *testing.T) {
	t.Run("a missing role records the first error", func(t *testing.T) {
		qb := &qwen4Builder{}
		qb.w(qwen4Layer{layout: q4Layouts(1, "idx_q")[0]}, "idx_q")
		require.Error(t, qb.err)
		assert.Contains(t, qb.err.Error(), "idx_q")
	})
}

// q4Builder is a builder over c with every role present.
func q4Builder(c Qwen4Config) (*qwen4Builder, qwen4Layer) {
	mem := q4Mem(c)
	kv := kvlayout.Build(Qwen4KVSpec(c, c.KVSlots, c.poolBatch()))
	sites, _, _ := Qwen4StateLayout(c, c.poolBatch())
	qb := &qwen4Builder{c: c, s: CreateQwen4Scratch(c, mem), mem: mem, rows: c.rows(), kvOff: kv.KOffsetMap, kvTotal: kv.TotalKFloats, sites: sites}
	return qb, qwen4Layer{layout: q4Layouts(1)[0], fb: c.FallbackQuant}
}

// q4Ops are the op codes b holds, in order.
func q4Ops(b *gprogram.ProgramBuilder) []uint32 {
	var out []uint32
	for _, op := range b.Bytecode() {
		out = append(out, op.OpCode)
	}
	return out
}

func TestQwen4Builder_gemm(t *testing.T) {
	t.Run("emits one projection", func(t *testing.T) {
		qb, w := q4Builder(q4Config(1, 1))
		assert.Equal(t, 1, qb.gemm(gprogram.NewProgramBuilder(), w, "idx_q", 0, 64, 32, 64).Len())
	})
}

func TestQwen4Builder_mixIn(t *testing.T) {
	t.Run("the inject projection only when asked", func(t *testing.T) {
		qb, w := q4Builder(q4Config(1, 1))
		with := qb.mixIn(gprogram.NewProgramBuilder(), w, "attn_hc", true).Len()
		without := qb.mixIn(gprogram.NewProgramBuilder(), w, "attn_hc", false).Len()
		assert.Equal(t, without+1, with)
		require.NoError(t, qb.err)
	})
}

func TestQwen4Builder_inject(t *testing.T) {
	t.Run("one gated add", func(t *testing.T) {
		qb, _ := q4Builder(q4Config(1, 1))
		assert.Equal(t, []uint32{uint32(gprogram.OP_SIGMOID_GATED_ADD)}, q4Ops(qb.inject(gprogram.NewProgramBuilder())))
	})
}

func TestQwen4Builder_ple(t *testing.T) {
	t.Run("reads the layer's own embedding rows", func(t *testing.T) {
		c := q4Config(1, 2)
		c.PLELayers = []int{0, 1}
		qb, w := q4Builder(c)
		b := qb.ple(gprogram.NewProgramBuilder(), w, 1)
		require.NoError(t, qb.err)
		assert.Equal(t, qb.s.PLEEmb+uint64(2*32), b.Bytecode()[0].InAOffset)
	})
}

func TestQwen4Builder_attention(t *testing.T) {
	t.Run("runs the indexer and the QSA attention", func(t *testing.T) {
		qb, w := q4Builder(q4Config(1, 1))
		b := qb.attention(gprogram.NewProgramBuilder(), w, 3)
		require.NoError(t, qb.err)
		var qsa int
		for _, op := range b.Bytecode() {
			if op.OpCode == uint32(gprogram.OP_FLASH_ATTENTION) {
				assert.NotZero(t, op.Flags&gprogram.FLASH_QSA_BIT)
				assert.Equal(t, [2]float32{64, 4}, [2]float32{op.ScalarParam3, op.ScalarParam4})
				qsa++
			}
		}
		assert.Equal(t, 2, qsa, "the partial and the merge pass")
	})
}

func TestQwen4Builder_indexer(t *testing.T) {
	qb, w := q4Builder(q4Config(1, 1))
	b := qb.indexer(gprogram.NewProgramBuilder(), w, 3)
	ops := b.Bytecode()

	t.Run("ends with the group key, score and selection ops", func(t *testing.T) {
		require.NoError(t, qb.err)
		n := len(ops)
		assert.Equal(t, []uint32{uint32(gprogram.OP_QSA_GROUP_KEY), uint32(gprogram.OP_QSA_SCORE), uint32(gprogram.OP_QSA_SELECT)},
			[]uint32{ops[n-3].OpCode, ops[n-2].OpCode, ops[n-1].OpCode})
	})

	t.Run("addresses the layer's index region", func(t *testing.T) {
		gk := ops[len(ops)-3]
		assert.Equal(t, qb.kvOff[7], gk.InAOffset)
		assert.Equal(t, qb.kvTotal+qb.kvOff[7], gk.OutOffset)
		assert.Equal(t, gk.OutOffset, ops[len(ops)-2].AuxOffset)
	})

	t.Run("keeps budget over group size groups", func(t *testing.T) {
		assert.Equal(t, uint32(4), ops[len(ops)-1].Pad[3])
	})
}

func TestQwen4Builder_deltaNet(t *testing.T) {
	t.Run("builds with every role present", func(t *testing.T) {
		qb, w := q4Builder(q4Config(1, 1))
		assert.Positive(t, qb.deltaNet(gprogram.NewProgramBuilder(), w, 0).Len())
		require.NoError(t, qb.err)
	})
}

func TestQwen4Builder_moe(t *testing.T) {
	t.Run("the shared expert only when it has a width", func(t *testing.T) {
		c := q4Config(1, 1)
		qb, w := q4Builder(c)
		with := qb.moe(gprogram.NewProgramBuilder(), w, 0).Len()
		c.SharedInter = 0
		qb, w = q4Builder(c)
		assert.Less(t, qb.moe(gprogram.NewProgramBuilder(), w, 0).Len(), with)
	})

	t.Run("folded experts read rotated inputs, the router the plain rows", func(t *testing.T) {
		c := q4Config(1, 2)
		c.Experts = q4Experts(gprogram.QUANT_MOE_TIER)
		c.ExpertRotation = &blocks.ActivationRotation{Block: 16, SignOffsets: map[int]uint32{32: 0, 16: 32}}
		qb, w := q4Builder(c)
		ops := qb.moe(gprogram.NewProgramBuilder(), w, 0).Bytecode()
		var route, gateUp, down gprogram.VMMicroOp
		var rot []gprogram.VMMicroOp
		for _, op := range ops {
			switch gprogram.VMOpCode(op.OpCode) {
			case gprogram.OP_MOE_ROUTE:
				route = op
			case gprogram.OP_MOE_GATE_UP:
				gateUp = op
			case gprogram.OP_MOE_DOWN:
				down = op
			case gprogram.OP_HADAMARD:
				rot = append(rot, op)
			}
		}
		require.Len(t, rot, 2)
		s := qb.s
		assert.Equal(t, s.Mixed, route.InBOffset)
		assert.Equal(t, [2]uint64{s.Mixed, s.XRot}, [2]uint64{rot[0].InAOffset, rot[0].OutOffset})
		assert.Equal(t, s.XRot, gateUp.InAOffset)
		assert.Equal(t, [2]int32{2 * 2, 16}, [2]int32{rot[1].DimM, rot[1].DimN}, "the down input: every pair's row")
		assert.Equal(t, uint32(32), rot[1].Pad[0], "the sign vector of the expert width")
		assert.Equal(t, uint32(gprogram.QUANT_MOE_TIER), down.Flags)
	})
}

func TestQwen4Stack(t *testing.T) {
	t.Run("one step per layer", func(t *testing.T) {
		c := q4Config(1, 1)
		s, err := Qwen4Stack(q4Mem(c), c, q4Layouts(4), nil, nil)
		require.NoError(t, err)
		assert.Equal(t, 4, s.NumLayers)
	})

	t.Run("refuses fewer expert formats than layers", func(t *testing.T) {
		c := q4Config(1, 1)
		c.Experts = c.Experts[:2]
		_, err := Qwen4Stack(q4Mem(c), c, q4Layouts(4), nil, nil)
		require.Error(t, err)
	})

	t.Run("refuses a config without the indexer", func(t *testing.T) {
		c := q4Config(1, 1)
		c.IndexerHeads = 0
		_, err := Qwen4Stack(q4Mem(c), c, q4Layouts(4), nil, nil)
		require.Error(t, err)
	})

	t.Run("refuses fewer layouts than layers", func(t *testing.T) {
		c := q4Config(1, 1)
		_, err := Qwen4Stack(q4Mem(c), c, q4Layouts(2), nil, nil)
		require.Error(t, err)
	})

	t.Run("refuses PLE and DeltaNet convolutions of different widths", func(t *testing.T) {
		c := q4Config(1, 1)
		c.Streams = 3
		_, err := Qwen4Stack(q4Mem(c), c, q4Layouts(4), nil, nil)
		require.Error(t, err)
	})

	t.Run("a missing role is an error of the emitted pass", func(t *testing.T) {
		c := q4Config(1, 1)
		s, err := Qwen4Stack(q4Mem(c), c, q4Layouts(4, "idx_k_norm"), nil, nil)
		require.NoError(t, err)
		_, err = s.Emit(gprogram.NewProgramBuilder())
		require.ErrorContains(t, err, "idx_k_norm")
		_, err = s.Layered()
		require.ErrorContains(t, err, "idx_k_norm")
	})

	t.Run("the layered programs hold the fused pass", func(t *testing.T) {
		c := q4Config(1, 4)
		s, err := Qwen4Stack(q4Mem(c), c, q4Layouts(4), nil, nil)
		require.NoError(t, err)
		lp, err := s.Layered()
		require.NoError(t, err)
		require.NotNil(t, lp.Pre)
		n := lp.Pre.Len() + lp.Tail.Len()
		for _, p := range lp.Layers {
			n += p.Len()
		}
		assert.Equal(t, emitStack(t, s).Len(), n)
	})
}
