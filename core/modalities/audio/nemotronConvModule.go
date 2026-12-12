package audio

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

// TODO: add comment
func recConvModule(r *rec, dIn backend.DevicePtr, l *NemotronEncoderLayer, seqLen, dim, kernelSize int, eps float32) (backend.DevicePtr, error) {

	dNorm, errNorm := r.ln(l.ConvNormW, l.ConvNormB, dIn, seqLen, dim)
	if errNorm != nil {
		return nil, fmt.Errorf("conv pre-norm failed: %w", errNorm)
	}
	defer r.free(dNorm)

	dPoint1, errP1 := r.matMul(dNorm, l.ConvPoint1W, seqLen, 2*dim, dim, false, true)
	if errP1 != nil {
		return nil, fmt.Errorf("conv pointwise1 failed: %w", errP1)
	}
	defer r.free(dPoint1)

	dA, errA := r.alloc(int64(seqLen * dim * 4))
	if errA != nil {
		return nil, fmt.Errorf("conv GLU alloc dA failed: %w", errA)
	}
	defer r.free(dA)
	r.b.Slice(dPoint1, dA, seqLen, 2*dim, 0, dim)

	dB, errB := r.alloc(int64(seqLen * dim * 4))
	if errB != nil {
		return nil, fmt.Errorf("conv GLU alloc dB failed: %w", errB)
	}
	defer r.free(dB)
	r.b.Slice(dPoint1, dB, seqLen, 2*dim, dim, dim)
	r.b.Sigmoid(dB, dB, seqLen*dim)

	dGated, errGated := r.alloc(int64(seqLen * dim * 4))
	if errGated != nil {
		return nil, fmt.Errorf("conv GLU alloc dGated failed: %w", errGated)
	}
	defer r.free(dGated)
	r.b.Mul(dA, dB, dGated, seqLen*dim)

	dConvT, errT := r.alloc(int64(dim * seqLen * 4))
	if errT != nil {
		return nil, fmt.Errorf("conv transpose-in alloc failed: %w", errT)
	}
	defer r.free(dConvT)
	r.b.Transpose(dGated, dConvT, []int{seqLen, dim}, []int{1, 0})

	dDepth, errDepth := r.alloc(int64(dim * seqLen * 4))
	if errDepth != nil {
		return nil, fmt.Errorf("conv depthwise alloc failed: %w", errDepth)
	}
	defer r.free(dDepth)
	leftPad := kernelSize - 1
	r.b.DepthwiseConv2D(l.ConvDepthW, nil, dConvT, dDepth, dim, 1, seqLen, 1, kernelSize, 1, 1, 0, leftPad, 1, seqLen)

	dDepthT, errT2 := r.alloc(int64(seqLen * dim * 4))
	if errT2 != nil {
		return nil, fmt.Errorf("conv transpose-out alloc failed: %w", errT2)
	}
	defer r.free(dDepthT)
	r.b.Transpose(dDepth, dDepthT, []int{dim, seqLen}, []int{1, 0})

	dNormed, errBN := r.ln(l.ConvBNW, l.ConvBNB, dDepthT, seqLen, dim)
	if errBN != nil {
		return nil, fmt.Errorf("conv post-depthwise norm failed: %w", errBN)
	}
	defer r.free(dNormed)

	r.b.SiLU(dNormed, dNormed, seqLen*dim)

	dPoint2, errP2 := r.matMul(dNormed, l.ConvPoint2W, seqLen, dim, dim, false, true)
	if errP2 != nil {
		return nil, fmt.Errorf("conv pointwise2 failed: %w", errP2)
	}
	return dPoint2, nil
}

// NemotronConvCache is one encoder layer's persistent depthwise-conv
// state for cache-aware streaming: the trailing kernelSize-1 frames of
// THIS layer's own GLU-gated activations (the depthwise conv's real
// input, i.e. what NemotronConvModule calls dGated pre-transpose) from
// the previous chunk, carried forward instead of the zero-padding
// NemotronConvModule always uses. Stored as [dim, kernelSize-1]
// (channel-major, matching dConvT's own transposed layout) so prepending
// it ahead of a new chunk's dConvT is a per-row MemcpyD2D, the same
// pattern nemotronCausalPad2D already uses elsewhere in this package.
type NemotronConvCache struct {
	Tail      backend.DevicePtr // [dim, kernelSize-1]
	dim       int
	padFrames int
}

// TODO: add comment
func NewNemotronConvCache(ctx core.GPUContext, dim, kernelSize int) (*NemotronConvCache, error) {
	padFrames := kernelSize - 1
	buf, err := ctx.AllocBuf(int64(dim * padFrames * 4))
	if err != nil {
		return nil, fmt.Errorf("NewNemotronConvCache alloc failed: %w", err)
	}
	if err := ctx.Driver.MemcpyH2D(buf, make([]byte, dim*padFrames*4)); err != nil {
		ctx.FreeBuf(buf)
		return nil, fmt.Errorf("NewNemotronConvCache zero failed: %w", err)
	}
	return &NemotronConvCache{Tail: buf, dim: dim, padFrames: padFrames}, nil
}

func (c *NemotronConvCache) Close(ctx core.GPUContext) {
	if c == nil || c.Tail == nil {
		return
	}
	ctx.FreeBuf(c.Tail)
	c.Tail = nil
}

// recConvModuleCached records the conv module of one chunk with the layer's depthwise-conv tail as program state: dTailIn is the
// previous chunk's [dim, kernelSize-1] tail, the result carries this chunk's output and the updated tail.
func recConvModuleCached(r *rec, dIn backend.DevicePtr, l *NemotronEncoderLayer, dTailIn backend.DevicePtr, padFrames, qLen, dim, kernelSize int) (dOut, dTailOut backend.DevicePtr, err error) {
	dNorm, err := r.ln(l.ConvNormW, l.ConvNormB, dIn, qLen, dim)
	if err != nil {
		return nil, nil, fmt.Errorf("conv pre-norm failed: %w", err)
	}
	defer r.free(dNorm)

	dPoint1, err := r.matMul(dNorm, l.ConvPoint1W, qLen, 2*dim, dim, false, true)
	if err != nil {
		return nil, nil, fmt.Errorf("conv pointwise1 failed: %w", err)
	}
	defer r.free(dPoint1)

	dA, err := r.alloc(int64(qLen * dim * 4))
	if err != nil {
		return nil, nil, fmt.Errorf("conv GLU alloc dA failed: %w", err)
	}
	defer r.free(dA)
	r.b.Slice(dPoint1, dA, qLen, 2*dim, 0, dim)

	dB, err := r.alloc(int64(qLen * dim * 4))
	if err != nil {
		return nil, nil, fmt.Errorf("conv GLU alloc dB failed: %w", err)
	}
	defer r.free(dB)
	r.b.Slice(dPoint1, dB, qLen, 2*dim, dim, dim)
	r.b.Sigmoid(dB, dB, qLen*dim)

	dGated, err := r.alloc(int64(qLen * dim * 4))
	if err != nil {
		return nil, nil, fmt.Errorf("conv GLU alloc dGated failed: %w", err)
	}
	defer r.free(dGated)
	r.b.Mul(dA, dB, dGated, qLen*dim)

	dConvT, err := r.alloc(int64(dim * qLen * 4))
	if err != nil {
		return nil, nil, fmt.Errorf("conv transpose-in alloc failed: %w", err)
	}
	defer r.free(dConvT)
	r.b.Transpose(dGated, dConvT, []int{qLen, dim}, []int{1, 0})

	// channel-major [dim, padFrames + qLen]: every channel row is the cached tail followed by this chunk's frames
	totalLen := padFrames + qLen
	dPadded, err := r.alloc(int64(dim * totalLen * 4))
	if err != nil {
		return nil, nil, fmt.Errorf("conv cache-prepend alloc failed: %w", err)
	}
	defer r.free(dPadded)
	r.b.Concat(dTailIn, dConvT, dPadded, dim, padFrames, qLen)

	dTailOut, err = r.alloc(int64(dim * padFrames * 4))
	if err != nil {
		return nil, nil, fmt.Errorf("conv cache update alloc failed: %w", err)
	}
	r.b.Slice(dPadded, dTailOut, dim, totalLen, totalLen-padFrames, padFrames)

	dDepth, err := r.alloc(int64(dim * qLen * 4))
	if err != nil {
		return nil, nil, fmt.Errorf("conv depthwise alloc failed: %w", err)
	}
	defer r.free(dDepth)
	r.b.DepthwiseConv2D(l.ConvDepthW, nil, dPadded, dDepth, dim, 1, totalLen, 1, kernelSize, 1, 1, 0, 0, 1, qLen)

	dDepthT, err := r.alloc(int64(qLen * dim * 4))
	if err != nil {
		return nil, nil, fmt.Errorf("conv transpose-out alloc failed: %w", err)
	}
	defer r.free(dDepthT)
	r.b.Transpose(dDepth, dDepthT, []int{dim, qLen}, []int{1, 0})

	dNormed, err := r.ln(l.ConvBNW, l.ConvBNB, dDepthT, qLen, dim)
	if err != nil {
		return nil, nil, fmt.Errorf("conv post-depthwise norm failed: %w", err)
	}
	defer r.free(dNormed)
	r.b.SiLU(dNormed, dNormed, qLen*dim)

	dOut, err = r.matMul(dNormed, l.ConvPoint2W, qLen, dim, dim, false, true)
	if err != nil {
		return nil, nil, fmt.Errorf("conv pointwise2 failed: %w", err)
	}
	return dOut, dTailOut, nil
}
