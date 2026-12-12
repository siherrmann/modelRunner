package blocks

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func layerTestFixture() (gengine.ActivationMemoryPlan, gkvcache.TransformerWeightsLayout, LayerConfig) {
	mem := gengine.ActivationMemoryPlan{
		HiddenIn:     100,
		NormIn:       200,
		ActQ:         300,
		ActK:         400,
		ActV:         500,
		AttnOut:      600,
		FFNDownOut:   700,
		PostAttnNorm: 800,
		FFNIn:        900,
		FFNGate:      1000,
		FFNUp:        1100,
		FFNActOut:    1200,
		PLEGate:      1300,
		PLEScratch:   5000,
	}
	layout := gkvcache.TransformerWeightsLayout{
		InputRMSNormOffset:    10,
		WqOffset:              20,
		WkOffset:              30,
		WvOffset:              40,
		WoOffset:              50,
		WqNormOffset:          60,
		WkNormOffset:          70,
		PostAttnRMSNormOffset: 80,
		FFNRMSNormOffset:      90,
		WgateOffset:           100,
		WupOffset:             110,
		WdownOffset:           120,
		PostFFWRMSNormOffset:  130,
		InpGateOffset:         140,
		ProjOffset:            150,
		PostNormOffset:        160,
		WqQuant:               backend.QUANT_Q_4_K,
		WkQuant:               backend.QUANT_Q_4_K,
		WvQuant:               backend.QUANT_Q_4_K,
		WoQuant:               backend.QUANT_Q_4_K,
		WgateQuant:            backend.QUANT_Q_4_K,
		WupQuant:              backend.QUANT_Q_4_K,
		WdownQuant:            backend.QUANT_Q_4_K,
		InpGateQuant:          backend.QUANT_Q_4_K,
		ProjQuant:             backend.QUANT_Q_4_K,
	}
	cfg := LayerConfig{
		HiddenDim:     2048,
		InterDim:      8192,
		NHeads:        8,
		NKVHeads:      2,
		HeadDim:       256,
		PLEDim:        256,
		RotaryDim:     256,
		ThetaBase:     10000.0,
		QKScale:       1.0,
		AttnSoftcap:   0.0,
		WindowSize:    4096,
		IsSharedKV:    false,
		IsSwiGLU:      false,
		RMSNormEPS:    1e-6,
		FallbackQuant: gprogram.QUANT_Q_4_K,
		BatchSize:     1,
		ScaleVal:      0.7071,
		KCacheOffset:  2000,
		VCacheOffset:  3000,
	}
	return mem, layout, cfg
}

func TestBuildTransformerLayer(t *testing.T) {
	build := func(mutate func(*LayerConfig)) []gprogram.VMMicroOp {
		mem, layout, cfg := layerTestFixture()
		if mutate != nil {
			mutate(&cfg)
		}
		return BuildTransformerLayer(gprogram.NewProgramBuilder(), mem, layout, 0, 0, cfg).Bytecode()
	}
	count := func(ops []gprogram.VMMicroOp, oc gprogram.VMOpCode) int {
		n := 0
		for _, op := range ops {
			if gprogram.VMOpCode(op.OpCode) == oc {
				n++
			}
		}
		return n
	}

	t.Run("base layer emits 24 ops", func(t *testing.T) {
		ops := build(nil)
		require.NotEmpty(t, ops)
		assert.Equal(t, 24, len(ops), "Transformer layer must emit 24 ops")
		assert.Equal(t, 1, count(ops, gprogram.OP_QK_NORM))
		assert.Equal(t, 1, count(ops, gprogram.OP_GE_GLU))
		assert.Equal(t, 1, count(ops, gprogram.OP_GELU))
		assert.Equal(t, 1, count(ops, gprogram.OP_SCALE))
		assert.Equal(t, uint32(gprogram.OP_SCALE), ops[len(ops)-1].OpCode)
	})

	t.Run("shared KV layer computes no own K/V", func(t *testing.T) {
		base := build(nil)
		ops := build(func(c *LayerConfig) { c.IsSharedKV = true })
		assert.Len(t, ops, len(base)-2, "shared KV skips the K and V projections")
		assert.Equal(t, 0, count(ops, gprogram.OP_KV_STORE))
		assert.Equal(t, 1, count(ops, gprogram.OP_RO_PE_ROTATE), "queries are still rotated")
	})

	t.Run("SwiGLU replaces GeGLU", func(t *testing.T) {
		ops := build(func(c *LayerConfig) { c.IsSwiGLU = true })
		assert.Len(t, ops, 24)
		assert.Equal(t, 1, count(ops, gprogram.OP_SWI_GLU))
		assert.Equal(t, 0, count(ops, gprogram.OP_GE_GLU))
	})

	t.Run("NoQKNorm drops the QK norm op", func(t *testing.T) {
		ops := build(func(c *LayerConfig) { c.NoQKNorm = true })
		assert.Equal(t, 0, count(ops, gprogram.OP_QK_NORM))
		assert.Equal(t, 1, count(ops, gprogram.OP_RO_PE_ROTATE))
		assert.Equal(t, 1, count(ops, gprogram.OP_KV_STORE))
	})

	t.Run("NoPostAttnNorm turns the post-attention norm into a plain residual add", func(t *testing.T) {
		base := build(nil)
		ops := build(func(c *LayerConfig) { c.NoPostAttnNorm = true })
		assert.Len(t, ops, len(base))
		assert.Equal(t, count(base, gprogram.OP_RMS_NORM)-1, count(ops, gprogram.OP_RMS_NORM))
		assert.Equal(t, count(base, gprogram.OP_ADD_RESIDUAL)+1, count(ops, gprogram.OP_ADD_RESIDUAL))
	})

	t.Run("zero PLEDim emits no highway ops", func(t *testing.T) {
		base := build(nil)
		ops := build(func(c *LayerConfig) { c.PLEDim = 0 })
		assert.Len(t, ops, len(base)-6, "highway contributes six ops")
		assert.Equal(t, 0, count(ops, gprogram.OP_GELU))
		assert.Equal(t, 0, count(ops, gprogram.OP_ELEMENTWISE_MUL))
	})

	t.Run("RingSlots reaches the attention ops", func(t *testing.T) {
		pick := func(ops []gprogram.VMMicroOp, oc gprogram.VMOpCode) []gprogram.VMMicroOp {
			var out []gprogram.VMMicroOp
			for _, op := range ops {
				if gprogram.VMOpCode(op.OpCode) == oc {
					out = append(out, op)
				}
			}
			return out
		}
		ringed := build(func(c *LayerConfig) { c.RingSlots = 128 })
		linear := build(nil)

		qk := pick(ringed, gprogram.OP_QK_NORM)
		require.Len(t, qk, 1)
		assert.NotZero(t, qk[0].Flags&gprogram.QK_NORM_CIRCULAR_BIT)
		assert.Equal(t, float32(128), qk[0].ScalarParam3, "store side takes the ring length, not WindowSize")
		rope := pick(ringed, gprogram.OP_RO_PE_ROTATE)
		require.Len(t, rope, 1)
		assert.NotZero(t, rope[0].Flags&gprogram.RO_PE_CIRCULAR_BIT)
		assert.Equal(t, uint64(128), rope[0].IndexOffset)
		fa := pick(ringed, gprogram.OP_FLASH_ATTENTION)
		require.Len(t, fa, 2)
		for _, op := range fa {
			assert.Equal(t, uint32(4096), op.Flags&gprogram.FLASH_WINDOW_MASK, "attention span stays WindowSize")
			assert.Equal(t, uint32(128), op.Pad[1])
		}

		lqk := pick(linear, gprogram.OP_QK_NORM)
		require.Len(t, lqk, 1)
		assert.Zero(t, lqk[0].Flags&gprogram.QK_NORM_CIRCULAR_BIT)
		assert.Equal(t, float32(4096), lqk[0].ScalarParam3)
		for _, op := range pick(linear, gprogram.OP_FLASH_ATTENTION) {
			assert.Zero(t, op.Pad[1])
		}

		batched := build(func(c *LayerConfig) { c.RingSlots = 128; c.BatchSize = 4 })
		kv := pick(batched, gprogram.OP_KV_STORE)
		require.Len(t, kv, 1)
		assert.NotZero(t, kv[0].Flags&1)
		assert.Equal(t, float32(128), kv[0].ScalarParam2)
	})

	// In a batched decode every row is at its own position, so every RoPE in the layer
	// must take its position from the row (RO_PE_BATCHED_DECODE_BIT). A KV-shared layer
	// computes no K/V of its own but still rotates its queries; it once did so without
	// the flag, which gave row r the position state[0]+r -- the largest position in the
	// batch, not the row's own -- so every shorter row's attention in the shared layers
	// was rotated wrongly (Gemma-4 E4B: the last 18 layers).
	t.Run("batched decode rotates every row by its own position", func(t *testing.T) {
		for _, shared := range []bool{false, true} {
			name := "own KV"
			if shared {
				name = "shared KV"
			}
			t.Run(name, func(t *testing.T) {
				ops := build(func(c *LayerConfig) {
					c.IsSharedKV = shared
					c.BatchSize = 4
				})

				ropes := 0
				for _, op := range ops {
					if gprogram.VMOpCode(op.OpCode) != gprogram.OP_RO_PE_ROTATE {
						continue
					}
					ropes++
					assert.NotZero(t, op.Flags&gprogram.RO_PE_BATCHED_DECODE_BIT, "a RoPE op in a batched decode layer takes its position from the batch state, not from the row")
				}
				assert.Equal(t, 1, ropes, "one RoPE op per layer")
			})
		}
	})
}
