package blocks

import (
	"fmt"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestToVMQuant(t *testing.T) {
	fallback := gprogram.QUANT_FP_16
	cases := []struct {
		in   backend.QuantType
		want gprogram.VMQuantType
	}{
		{backend.QUANT_BF_16, gprogram.QUANT_BF_16},
		{backend.QUANT_Q_6_K, gprogram.QUANT_Q_6_K},
		{backend.QUANT_Q_4_K, gprogram.QUANT_Q_4_K},
		{backend.QUANT_Q_8_0, gprogram.QUANT_Q_8_0},
		{backend.QUANT_FP_16, gprogram.QUANT_FP_16},
		{backend.QUANT_FP_32, gprogram.QUANT_FP_32},
		{backend.QUANT_Q_5_K, gprogram.QUANT_Q_5_K},
		{backend.QUANT_Q_4_0, gprogram.QUANT_Q_4_0},
		{backend.QUANT_FP_8, fallback},
	}
	for _, c := range cases {
		t.Run(fmt.Sprint(c.in), func(t *testing.T) {
			assert.Equal(t, c.want, ToVMQuant(c.in, fallback))
		})
	}
}

func TestRopeMode(t *testing.T) {
	t.Run("default is NeoX", func(t *testing.T) {
		ropeInterleaved = false
		assert.Equal(t, gprogram.RO_PE_NEO_X, ropeMode())
	})
	t.Run("interleaved when the package flag is set", func(t *testing.T) {
		ropeInterleaved = true
		defer func() { ropeInterleaved = false }()
		assert.Equal(t, gprogram.RO_PE_INTERLEAVED, ropeMode())
	})
}

func TestBuildAttentionBlock(t *testing.T) {
	t.Run("Standard Layer with KV Store", func(t *testing.T) {
		b := gprogram.NewProgramBuilder()
		mem := gengine.ActivationMemoryPlan{
			HiddenIn:     100,
			NormIn:       200,
			ActQ:         300,
			ActK:         400,
			ActV:         500,
			AttnOut:      600,
			FFNDownOut:   700,
			PostAttnNorm: 800,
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
			WqQuant:               backend.QUANT_Q_4_K,
			WkQuant:               backend.QUANT_Q_4_K,
			WvQuant:               backend.QUANT_Q_4_K,
			WoQuant:               backend.QUANT_Q_4_K,
		}

		b = BuildAttentionBlock(
			b, mem, layout, 0,
			8, 2, 256, 2048,
			256, 10000.0,
			1.0, 0.0,
			2000, 3000,
			4096, 0,
			1e-6, 0,
			gprogram.QUANT_Q_4_K,
			false,
			1,
			0.0,
		)

		ops := b.Bytecode()
		require.NotEmpty(t, ops)

		expectedOpcodes := []gprogram.VMOpCode{
			gprogram.OP_RMS_NORM,
			gprogram.OP_Q_4_KGEMV,
			gprogram.OP_Q_4_KGEMV,
			gprogram.OP_Q_4_KGEMV,
			gprogram.OP_QK_NORM,
			gprogram.OP_RO_PE_ROTATE,
			gprogram.OP_FLASH_ATTENTION,
			gprogram.OP_FLASH_ATTENTION,
			gprogram.OP_Q_4_KGEMV,
			gprogram.OP_RMS_NORM,
		}

		require.Equal(t, len(expectedOpcodes), len(ops))
		for i, exp := range expectedOpcodes {
			assert.Equal(t, uint32(exp), ops[i].OpCode, "Opcode mismatch at index %d", i)
		}

		qkNormOp := ops[4]
		assert.NotZero(t, qkNormOp.Flags&0x10000, "QKNorm should carry the V-cache-fusion flag")
		assert.Equal(t, uint64(3000), qkNormOp.IndexOffset, "QKNorm's fused V-cache write should target vCacheOffset")
		ropeOp := ops[5]
		assert.NotZero(t, ropeOp.Flags&0x100, "RoPERotate should carry the K-cache-fusion flag")
		assert.Equal(t, uint64(2000), ropeOp.AuxOffset, "RoPERotate's fused K-cache write should target kCacheOffset")
		lastOp := ops[len(ops)-1]
		assert.NotZero(t, lastOp.Flags&0x400, "final RMSNorm should carry the residual-add-fusion flag")
		assert.Equal(t, mem.HiddenIn, lastOp.IndexOffset, "final RMSNorm's fused residual base should be mem.HiddenIn")
		assert.Equal(t, mem.HiddenIn, lastOp.OutOffset, "final RMSNorm should write straight to mem.HiddenIn")
	})

	t.Run("Batched Decode Layer", func(t *testing.T) {
		const (
			kvStoreBatchedDecodeBit = uint32(1) << 1
			ropeBatchedDecodeBit    = uint32(1) << 10
			ropeFuseKCacheBit       = uint32(1) << 8
			flashBatchedDecodeBit   = uint32(1) << 23
		)

		b := gprogram.NewProgramBuilder()
		mem := gengine.ActivationMemoryPlan{
			HiddenIn: 100, NormIn: 200, ActQ: 300, ActK: 400, ActV: 500,
			AttnScores: 550, AttnOut: 600, FFNDownOut: 700, PostAttnNorm: 800,
		}
		layout := gkvcache.TransformerWeightsLayout{
			InputRMSNormOffset: 10, WqOffset: 20, WkOffset: 30, WvOffset: 40, WoOffset: 50,
			WqNormOffset: 60, WkNormOffset: 70, PostAttnRMSNormOffset: 80,
			WqQuant: backend.QUANT_Q_4_K, WkQuant: backend.QUANT_Q_4_K,
			WvQuant: backend.QUANT_Q_4_K, WoQuant: backend.QUANT_Q_4_K,
		}
		b = BuildAttentionBlock(b, mem, layout, 0,
			8, 2, 256, 2048, 256, 10000.0, 1.0, 0.0, 2000, 3000,
			512, 0, 1e-6, 0, gprogram.QUANT_Q_4_K, false, 3, 0.0)

		ops := b.Bytecode()
		var kvStore, rope, faPartial, faMerge *gprogram.VMMicroOp
		gemmCount := 0
		for i := range ops {
			switch gprogram.VMOpCode(ops[i].OpCode) {
			case gprogram.OP_KV_STORE:
				kvStore = &ops[i]
			case gprogram.OP_RO_PE_ROTATE:
				rope = &ops[i]
			case gprogram.OP_Q_4_KGEMM:
				gemmCount++
			case gprogram.OP_FLASH_ATTENTION:
				if faPartial == nil {
					faPartial = &ops[i]
				} else {
					faMerge = &ops[i]
				}
			}
		}
		require.NotNil(t, kvStore, "batched decode must emit a separate OpKVStore")
		assert.NotZero(t, kvStore.Flags&kvStoreBatchedDecodeBit, "KVStore must carry the batched-decode bit")
		require.NotNil(t, rope, "batched decode RoPE op")
		assert.NotZero(t, rope.Flags&ropeBatchedDecodeBit, "RoPE must carry the batched-decode bit")
		assert.Zero(t, rope.Flags&ropeFuseKCacheBit, "batched-decode RoPE must NOT fuse the K-cache write")
		assert.Equal(t, 4, gemmCount, "Q/K/V/Wo projections must be batched GEMM at B>1")
		require.NotNil(t, faPartial)
		require.NotNil(t, faMerge)
		assert.NotZero(t, faPartial.Flags&flashBatchedDecodeBit, "flash partial must carry the batched-decode bit")
		assert.NotZero(t, faMerge.Flags&flashBatchedDecodeBit, "flash merge must carry the batched-decode bit")
		assert.Equal(t, uint32(3), faPartial.Pad[0], "flash op must carry B in Pad[0]")
	})

	t.Run("a 4-bit KV cache stores centered rotated keys and rotates the output back", func(t *testing.T) {
		KV4BitBuild = true
		defer func() { KV4BitBuild = false }()
		mem := gengine.ActivationMemoryPlan{
			HiddenIn: 100, NormIn: 200, ActQ: 300, ActK: 400, ActV: 500,
			AttnScores: 550, AttnOut: 600, FFNDownOut: 700, PostAttnNorm: 800,
		}
		layout := gkvcache.TransformerWeightsLayout{
			InputRMSNormOffset: 10, WqOffset: 20, WkOffset: 30, WvOffset: 40, WoOffset: 50,
			WqNormOffset: 60, WkNormOffset: 70, PostAttnRMSNormOffset: 80,
			WqBiasOffset: -1, WkBiasOffset: 90, WvBiasOffset: -1,
			WqQuant: backend.QUANT_Q_4_K, WkQuant: backend.QUANT_Q_4_K,
			WvQuant: backend.QUANT_Q_4_K, WoQuant: backend.QUANT_Q_4_K,
		}
		ops := BuildAttentionBlock(gprogram.NewProgramBuilder(), mem, layout, 0,
			8, 2, 256, 2048, 256, 10000.0, 1.0, 0.0, 2000, 3000,
			512, 0, 1e-6, 0, gprogram.QUANT_Q_4_K, false, 3, 0.0).Bytecode()

		var seq []string
		for _, op := range ops {
			switch gprogram.VMOpCode(op.OpCode) {
			case gprogram.OP_RO_PE_ROTATE:
				seq = append(seq, "rope")
			case gprogram.OP_SCALE:
				seq = append(seq, fmt.Sprintf("scale@%d", op.OutOffset))
			case gprogram.OP_ADD_BIAS:
				if op.InBOffset == 90 {
					seq = append(seq, "center")
				}
			case gprogram.OP_HADAMARD:
				seq = append(seq, fmt.Sprintf("rotate@%d", op.OutOffset))
			case gprogram.OP_KV_STORE:
				seq = append(seq, "store")
			case gprogram.OP_FLASH_ATTENTION:
				if len(seq) == 0 || seq[len(seq)-1] != "attention" {
					seq = append(seq, "attention")
				}
			}
		}
		assert.Equal(t, []string{"rope", "scale@400", "center", "scale@400", "rotate@300", "rotate@400", "rotate@500", "store", "attention", "rotate@600"}, seq)
	})

	t.Run("Batched Decode Layer at B=1 now fuses the KV-cache write", func(t *testing.T) {
		const ropeFuseKCacheBit = uint32(1) << 8

		b := gprogram.NewProgramBuilder()
		mem := gengine.ActivationMemoryPlan{
			HiddenIn: 100, NormIn: 200, ActQ: 300, ActK: 400, ActV: 500,
			AttnScores: 550, AttnOut: 600, FFNDownOut: 700, PostAttnNorm: 800,
		}
		layout := gkvcache.TransformerWeightsLayout{
			InputRMSNormOffset: 10, WqOffset: 20, WkOffset: 30, WvOffset: 40, WoOffset: 50,
			WqNormOffset: 60, WkNormOffset: 70, PostAttnRMSNormOffset: 80,
			WqQuant: backend.QUANT_Q_4_K, WkQuant: backend.QUANT_Q_4_K,
			WvQuant: backend.QUANT_Q_4_K, WoQuant: backend.QUANT_Q_4_K,
		}
		b = BuildAttentionBlock(b, mem, layout, 0,
			8, 2, 256, 2048, 256, 10000.0, 1.0, 0.0, 2000, 3000,
			512, 0, 1e-6, 0, gprogram.QUANT_Q_4_K, false, 1, 0.0)

		ops := b.Bytecode()
		var kvStore, rope *gprogram.VMMicroOp
		for i := range ops {
			switch gprogram.VMOpCode(ops[i].OpCode) {
			case gprogram.OP_KV_STORE:
				kvStore = &ops[i]
			case gprogram.OP_RO_PE_ROTATE:
				rope = &ops[i]
			}
		}
		assert.Nil(t, kvStore, "B=1 must fuse the KV-cache write, not emit a separate OpKVStore")
		require.NotNil(t, rope, "attention RoPE op")
		assert.NotZero(t, rope.Flags&ropeFuseKCacheBit, "B=1 RoPE must carry the K-cache-fusion flag")
	})

	t.Run("Batched Decode Layer at B=1 with M-RoPE stays unfused", func(t *testing.T) {
		useMRoPE = true
		defer func() { useMRoPE = false }()

		b := gprogram.NewProgramBuilder()
		mem := gengine.ActivationMemoryPlan{
			HiddenIn: 100, NormIn: 200, ActQ: 300, ActK: 400, ActV: 500,
			AttnScores: 550, AttnOut: 600, FFNDownOut: 700, PostAttnNorm: 800,
		}
		layout := gkvcache.TransformerWeightsLayout{
			InputRMSNormOffset: 10, WqOffset: 20, WkOffset: 30, WvOffset: 40, WoOffset: 50,
			WqNormOffset: 60, WkNormOffset: 70, PostAttnRMSNormOffset: 80,
			WqQuant: backend.QUANT_Q_4_K, WkQuant: backend.QUANT_Q_4_K,
			WvQuant: backend.QUANT_Q_4_K, WoQuant: backend.QUANT_Q_4_K,
		}
		b = BuildAttentionBlock(b, mem, layout, 0,
			8, 2, 256, 2048, 256, 10000.0, 1.0, 0.0, 2000, 3000,
			512, 0, 1e-6, 0, gprogram.QUANT_Q_4_K, false, 1, 0.0)

		ops := b.Bytecode()
		var kvStore, mrope *gprogram.VMMicroOp
		for i := range ops {
			switch gprogram.VMOpCode(ops[i].OpCode) {
			case gprogram.OP_KV_STORE:
				kvStore = &ops[i]
			case gprogram.OP_M_RO_PE_ROTATE:
				mrope = &ops[i]
			}
		}
		require.NotNil(t, kvStore, "M-RoPE at B=1 must still emit a separate OpKVStore, not fuse")
		require.NotNil(t, mrope, "M-RoPE at B=1 must emit OpMRoPERotate, not plain fused RoPE")
	})

	t.Run("Shared KV Layer", func(t *testing.T) {
		b := gprogram.NewProgramBuilder()
		mem := gengine.ActivationMemoryPlan{
			HiddenIn:     100,
			NormIn:       200,
			ActQ:         300,
			ActK:         400,
			ActV:         500,
			AttnOut:      600,
			FFNDownOut:   700,
			PostAttnNorm: 800,
		}
		layout := gkvcache.TransformerWeightsLayout{
			InputRMSNormOffset:    10,
			WqOffset:              20,
			WoOffset:              50,
			WqNormOffset:          60,
			PostAttnRMSNormOffset: 80,
			WqQuant:               backend.QUANT_Q_4_K,
			WoQuant:               backend.QUANT_Q_4_K,
		}

		b = BuildAttentionBlock(
			b, mem, layout, 0,
			8, 2, 256, 2048,
			256, 10000.0,
			1.0, 0.0,
			2000, 3000,
			4096, 0,
			1e-6, 0,
			gprogram.QUANT_Q_4_K,
			true,
			1,
			0.0,
		)

		ops := b.Bytecode()
		require.NotEmpty(t, ops)

		expectedOpcodes := []gprogram.VMOpCode{
			gprogram.OP_RMS_NORM,
			gprogram.OP_Q_4_KGEMV,
			gprogram.OP_QK_NORM,
			gprogram.OP_RO_PE_ROTATE,
			gprogram.OP_FLASH_ATTENTION,
			gprogram.OP_FLASH_ATTENTION,
			gprogram.OP_Q_4_KGEMV,
			gprogram.OP_RMS_NORM,
		}

		require.Equal(t, len(expectedOpcodes), len(ops))
		for i, exp := range expectedOpcodes {
			assert.Equal(t, uint32(exp), ops[i].OpCode, "Opcode mismatch at index %d", i)
		}
		qkNormOp := ops[2]
		assert.Zero(t, qkNormOp.Flags&0x10000, "shared-KV QKNorm must not fuse (K/V aren't computed this layer)")
		ropeOp := ops[3]
		assert.Zero(t, ropeOp.Flags&0x100, "shared-KV RoPERotate must not fuse (K isn't computed this layer)")
		lastOp := ops[len(ops)-1]
		assert.NotZero(t, lastOp.Flags&0x400, "final RMSNorm should still fuse the residual add (unconditional)")
	})

	// ringSlots > 0 makes the store ops circular and hands them the ring length where
	// they take a window; the read side keeps windowSize as the span and gets the ring
	// length in Pad[1].
	t.Run("ringSlots", func(t *testing.T) {
		const (
			windowSize = 512
			ring       = 128
		)
		build := func(ringSlots, batch int, shared bool) []gprogram.VMMicroOp {
			mem := gengine.ActivationMemoryPlan{
				HiddenIn: 100, NormIn: 200, ActQ: 300, ActK: 400, ActV: 500,
				AttnScores: 550, AttnOut: 600, FFNDownOut: 700, PostAttnNorm: 800,
			}
			layout := gkvcache.TransformerWeightsLayout{
				InputRMSNormOffset: 10, WqOffset: 20, WkOffset: 30, WvOffset: 40, WoOffset: 50,
				WqNormOffset: 60, WkNormOffset: 70, PostAttnRMSNormOffset: 80,
				WqQuant: backend.QUANT_Q_4_K, WkQuant: backend.QUANT_Q_4_K,
				WvQuant: backend.QUANT_Q_4_K, WoQuant: backend.QUANT_Q_4_K,
			}
			return BuildAttentionBlock(gprogram.NewProgramBuilder(), mem, layout, 0,
				8, 2, 256, 2048, 256, 10000.0, 1.0, 0.0, 2000, 3000,
				windowSize, ringSlots, 1e-6, 0, gprogram.QUANT_Q_4_K, shared, batch, 0.0).Bytecode()
		}
		pick := func(ops []gprogram.VMMicroOp, oc gprogram.VMOpCode) []gprogram.VMMicroOp {
			var out []gprogram.VMMicroOp
			for _, op := range ops {
				if gprogram.VMOpCode(op.OpCode) == oc {
					out = append(out, op)
				}
			}
			return out
		}
		checkFlash := func(t *testing.T, ops []gprogram.VMMicroOp, wantRing uint32) {
			fa := pick(ops, gprogram.OP_FLASH_ATTENTION)
			require.Len(t, fa, 2)
			for _, op := range fa {
				assert.Equal(t, uint32(windowSize), op.Flags&gprogram.FLASH_WINDOW_MASK, "attention span stays windowSize")
				assert.Equal(t, wantRing, op.Pad[1], "flash op carries the ring slots")
			}
		}

		t.Run("B=1 fused ring", func(t *testing.T) {
			ops := build(ring, 1, false)
			qk := pick(ops, gprogram.OP_QK_NORM)
			require.Len(t, qk, 1)
			assert.NotZero(t, qk[0].Flags&gprogram.QK_NORM_CIRCULAR_BIT)
			assert.Equal(t, float32(ring), qk[0].ScalarParam3, "fused V-cache write gets the ring length")
			rope := pick(ops, gprogram.OP_RO_PE_ROTATE)
			require.Len(t, rope, 1)
			assert.NotZero(t, rope[0].Flags&gprogram.RO_PE_FUSE_K_CACHE_BIT)
			assert.NotZero(t, rope[0].Flags&gprogram.RO_PE_CIRCULAR_BIT)
			assert.Equal(t, uint64(ring), rope[0].IndexOffset, "fused K-cache write gets the ring length")
			assert.Empty(t, pick(ops, gprogram.OP_KV_STORE))
			checkFlash(t, ops, ring)
		})

		t.Run("B=1 fused linear when ringSlots is 0", func(t *testing.T) {
			ops := build(0, 1, false)
			qk := pick(ops, gprogram.OP_QK_NORM)
			require.Len(t, qk, 1)
			assert.Zero(t, qk[0].Flags&gprogram.QK_NORM_CIRCULAR_BIT)
			assert.Equal(t, float32(windowSize), qk[0].ScalarParam3)
			rope := pick(ops, gprogram.OP_RO_PE_ROTATE)
			require.Len(t, rope, 1)
			assert.Zero(t, rope[0].Flags&gprogram.RO_PE_CIRCULAR_BIT)
			assert.Equal(t, uint64(windowSize), rope[0].IndexOffset)
			checkFlash(t, ops, 0)
		})

		t.Run("B>1 unfused ring", func(t *testing.T) {
			ops := build(ring, 3, false)
			kv := pick(ops, gprogram.OP_KV_STORE)
			require.Len(t, kv, 1)
			assert.NotZero(t, kv[0].Flags&1, "KV_STORE carries the circular flag")
			assert.Equal(t, float32(ring), kv[0].ScalarParam2, "KV_STORE gets the ring length")
			checkFlash(t, ops, ring)
		})

		t.Run("B>1 unfused linear when ringSlots is 0", func(t *testing.T) {
			ops := build(0, 3, false)
			kv := pick(ops, gprogram.OP_KV_STORE)
			require.Len(t, kv, 1)
			assert.Zero(t, kv[0].Flags&1)
			assert.Equal(t, float32(windowSize), kv[0].ScalarParam2)
			checkFlash(t, ops, 0)
		})

		t.Run("shared KV only passes the ring to the read side", func(t *testing.T) {
			ops := build(ring, 1, true)
			assert.Empty(t, pick(ops, gprogram.OP_KV_STORE))
			rope := pick(ops, gprogram.OP_RO_PE_ROTATE)
			require.Len(t, rope, 1)
			assert.Zero(t, rope[0].Flags&gprogram.RO_PE_CIRCULAR_BIT)
			checkFlash(t, ops, ring)
			checkFlash(t, build(0, 1, true), 0)
		})
	})
}
