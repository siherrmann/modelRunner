package blocks

import (
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// ActivationRotation describes the runtime half of a Hadamard-folded checkpoint (Prism's
// "prism.hadamard.*" GGUF metadata): every folded weight matrix W' was stored in a rotated input
// basis, so the activation feeding it must first be transformed to H(s .* x), with s a fixed +-1
// vector per input width and H the normalized Walsh-Hadamard transform over consecutive Block-wide
// pieces. The graph builders call Forward before each folded matmul; a nil *ActivationRotation is a
// no-op, so architectures without folding are untouched.
type ActivationRotation struct {
	Block int
	// SignOffsets maps an input width to the float offset of its sign vector inside the model's
	// HadamardSigns buffer (compile.PlannedBuffers.HadamardSigns).
	SignOffsets map[int]uint32
	// GroupedV is the packed delta-net value-head permutation applied before the ssm_out rotation
	// (hd | nk<<12 | rep<<22), 0 when the checkpoint does not use grouped value heads.
	GroupedV uint32
}

// TODO: add comment
func (r *ActivationRotation) Forward(b *gprogram.ProgramBuilder, off uint64, rows, width int) *gprogram.ProgramBuilder {
	if r == nil {
		return b
	}
	return b.Hadamard(off, off, rows, width, r.Block, gprogram.HADAMARD_SIGNS_BEFORE, r.SignOffsets[width], 0)
}

// ForwardTo writes the rotated rows x width activation at in to out, leaving in as it is (a matmul that reads the
// plain activation still follows). A nil rotation emits nothing.
func (r *ActivationRotation) ForwardTo(b *gprogram.ProgramBuilder, in, out uint64, rows, width int) *gprogram.ProgramBuilder {
	if r == nil {
		return b
	}
	return b.Hadamard(in, out, rows, width, r.Block, gprogram.HADAMARD_SIGNS_BEFORE, r.SignOffsets[width], 0)
}

// TODO: add comment
func (r *ActivationRotation) ForwardGrouped(b *gprogram.ProgramBuilder, in, out uint64, rows, width int) *gprogram.ProgramBuilder {
	if r == nil {
		return b
	}
	return b.Hadamard(in, out, rows, width, r.Block, gprogram.HADAMARD_SIGNS_BEFORE, r.SignOffsets[width], r.GroupedV)
}

// kvRotationBlock is the width of the Hadamard transform a 4-bit KV cache is stored in: the 32 values of one
// quantization block, so an outlier is spread over its own block and raises the scale of no other. A head narrower
// than that, or not a multiple of it, takes the largest power of two that divides it: the transform must stay inside
// one head, since every head scores its own query against its own keys.
func kvRotationBlock(headDim int) int {
	return min(headDim&-headDim, 32)
}

// RotateForQuantizedKV transforms every head of the [rows, heads*headDim] activation at off in place by the
// normalized Walsh-Hadamard transform, when the graph being built writes a 4-bit KV cache. A few channels of K
// carry values far larger than the rest, and a 4-bit block scaled to such an outlier rounds every other value of the
// block to nothing: the transform spreads each outlier over the whole head first. The transform is orthogonal and its
// own inverse, so attention is unchanged when queries, keys and values are all transformed before the KV store and
// the attention output is transformed back after it: softmax(qH (kH)^T) vH H = softmax(q k^T) v.
func RotateForQuantizedKV(b *gprogram.ProgramBuilder, off uint64, rows, heads, headDim int) *gprogram.ProgramBuilder {
	if !KV4BitBuild {
		return b
	}
	return b.Hadamard(off, off, rows, heads*headDim, kvRotationBlock(headDim), 0, 0, 0)
}

// centerKeysForQuantizedKV subtracts the key bias from the [rows, width] keys at k after RoPE, when the graph being
// built writes a 4-bit KV cache and the layer has a key bias (biasOffset >= 0). Such a bias (Qwen2 and 2.5 carry
// values in the hundreds on a few channels) dominates every key, and a 4-bit block quantized around it loses the
// part of the key that tells positions apart. Subtracting one fixed vector from every key lowers every score of a
// query by the same amount, which the softmax does not see; with attention sinks or a score cap it would, so the
// caller leaves those layers alone. The keys are centered after RoPE turned them, so the bias is subtracted
// unturned: on the slowly turning channels where it is large it still cancels most of itself, and wherever it does
// not the subtraction stays exact.
func centerKeysForQuantizedKV(b *gprogram.ProgramBuilder, k, layerBase uint64, biasOffset int64, rows, width int) *gprogram.ProgramBuilder {
	if biasOffset < 0 || !KV4BitBuild {
		return b
	}
	// k - bias as -((-k) + bias): the bias op only adds.
	return b.Scale(k, k, rows*width, -1).
		AddBias(k, layerBase+uint64(biasOffset), k, rows, width).
		Scale(k, k, rows*width, -1)
}
