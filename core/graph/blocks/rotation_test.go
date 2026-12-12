package blocks

import (
	"testing"

	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestActivationRotation_Forward(t *testing.T) {
	t.Run("nil rotation is a no-op", func(t *testing.T) {
		var r *ActivationRotation
		b := gprogram.NewProgramBuilder()
		out := r.Forward(b, 100, 2, 256)
		assert.Same(t, b, out)
		assert.Empty(t, out.Bytecode())
	})

	t.Run("emits in-place Hadamard with the sign offset of the width", func(t *testing.T) {
		r := &ActivationRotation{Block: 64, SignOffsets: map[int]uint32{256: 7, 512: 9}, GroupedV: 5}
		ops := r.Forward(gprogram.NewProgramBuilder(), 100, 3, 512).Bytecode()
		require.Len(t, ops, 1)
		op := ops[0]
		assert.Equal(t, uint32(gprogram.OP_HADAMARD), op.OpCode)
		assert.Equal(t, uint64(100), op.InAOffset)
		assert.Equal(t, uint64(100), op.OutOffset)
		assert.Equal(t, int32(3), op.DimM)
		assert.Equal(t, int32(512), op.DimN)
		assert.Equal(t, int32(64), op.DimK)
		assert.Equal(t, uint32(gprogram.HADAMARD_SIGNS_BEFORE), op.Flags)
		assert.Equal(t, uint32(9), op.Pad[0])
		assert.Zero(t, op.Pad[1], "plain Forward never applies the grouped-V permutation")
	})

	t.Run("unknown width falls back to sign offset zero", func(t *testing.T) {
		r := &ActivationRotation{Block: 32, SignOffsets: map[int]uint32{256: 7}}
		ops := r.Forward(gprogram.NewProgramBuilder(), 0, 1, 128).Bytecode()
		require.Len(t, ops, 1)
		assert.Zero(t, ops[0].Pad[0])
	})
}

func TestActivationRotation_ForwardGrouped(t *testing.T) {
	t.Run("nil rotation is a no-op", func(t *testing.T) {
		var r *ActivationRotation
		b := gprogram.NewProgramBuilder()
		out := r.ForwardGrouped(b, 1, 2, 2, 256)
		assert.Same(t, b, out)
		assert.Empty(t, out.Bytecode())
	})

	t.Run("reads from in, writes to out and carries the grouped permutation", func(t *testing.T) {
		r := &ActivationRotation{Block: 128, SignOffsets: map[int]uint32{1024: 11}, GroupedV: 0xABCD}
		ops := r.ForwardGrouped(gprogram.NewProgramBuilder(), 10, 20, 4, 1024).Bytecode()
		require.Len(t, ops, 1)
		op := ops[0]
		assert.Equal(t, uint32(gprogram.OP_HADAMARD), op.OpCode)
		assert.Equal(t, uint64(10), op.InAOffset)
		assert.Equal(t, uint64(20), op.OutOffset)
		assert.Equal(t, int32(4), op.DimM)
		assert.Equal(t, int32(1024), op.DimN)
		assert.Equal(t, int32(128), op.DimK)
		assert.Equal(t, uint32(11), op.Pad[0])
		assert.Equal(t, uint32(0xABCD), op.Pad[1])
	})
}

func TestKvRotationBlock(t *testing.T) {
	cases := []struct {
		name          string
		headDim, want int
	}{
		{"a wide head takes one quantization block", 256, 32},
		{"a head of exactly one block", 32, 32},
		{"a head narrower than a block takes the head", 16, 16},
		{"a head that is no multiple of 32 takes its largest power of two", 80, 16},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, kvRotationBlock(c.headDim))
		})
	}
}

func TestRotateForQuantizedKV(t *testing.T) {
	t.Run("an fp32 or 8-bit KV cache is left alone", func(t *testing.T) {
		b := gprogram.NewProgramBuilder()
		assert.Empty(t, RotateForQuantizedKV(b, 64, 2, 4, 128).Bytecode())
	})

	t.Run("a 4-bit KV cache transforms every head in place without signs", func(t *testing.T) {
		KV4BitBuild = true
		defer func() { KV4BitBuild = false }()
		ops := RotateForQuantizedKV(gprogram.NewProgramBuilder(), 64, 2, 4, 128).Bytecode()
		require.Len(t, ops, 1)
		op := ops[0]
		assert.Equal(t, uint32(gprogram.OP_HADAMARD), op.OpCode)
		assert.Equal(t, uint64(64), op.InAOffset)
		assert.Equal(t, uint64(64), op.OutOffset)
		assert.Equal(t, int32(2), op.DimM)
		assert.Equal(t, int32(4*128), op.DimN)
		assert.Equal(t, int32(32), op.DimK)
		assert.Zero(t, op.Flags)
	})
}

func TestCenterKeysForQuantizedKV(t *testing.T) {
	t.Run("an fp32 or 8-bit KV cache is left alone", func(t *testing.T) {
		assert.Empty(t, centerKeysForQuantizedKV(gprogram.NewProgramBuilder(), 64, 1000, 8, 2, 256).Bytecode())
	})

	t.Run("a layer without a key bias is left alone", func(t *testing.T) {
		KV4BitBuild = true
		defer func() { KV4BitBuild = false }()
		assert.Empty(t, centerKeysForQuantizedKV(gprogram.NewProgramBuilder(), 64, 1000, -1, 2, 256).Bytecode())
	})

	t.Run("a 4-bit KV cache subtracts the bias of the layer from every key", func(t *testing.T) {
		KV4BitBuild = true
		defer func() { KV4BitBuild = false }()
		ops := centerKeysForQuantizedKV(gprogram.NewProgramBuilder(), 64, 1000, 8, 2, 256).Bytecode()
		require.Len(t, ops, 3)
		assert.Equal(t, uint32(gprogram.OP_SCALE), ops[0].OpCode)
		assert.Equal(t, float32(-1), ops[0].ScalarParam1)
		assert.Equal(t, uint32(gprogram.OP_ADD_BIAS), ops[1].OpCode)
		assert.Equal(t, uint64(1008), ops[1].InBOffset)
		assert.Equal(t, int32(2), ops[1].DimM)
		assert.Equal(t, int32(256), ops[1].DimN)
		assert.Equal(t, uint32(gprogram.OP_SCALE), ops[2].OpCode)
		assert.Equal(t, float32(-1), ops[2].ScalarParam1)
		for _, op := range ops {
			assert.Equal(t, uint64(64), op.OutOffset)
		}
	})
}
