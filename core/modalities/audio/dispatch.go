package audio

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/ops"
	"github.com/siherrmann/modelrunner/model"
)

// The FastConformer-CTC (Parakeet) building blocks, written as recorders: each function describes its ops once through the
// recording context (record.go); the compiled program is built per input shape and replayed.

func getMathEngine(ctx core.GPUContext) backend.MathEngine { return ops.MathEngine(ctx) }

// TODO: add comment
func CalculateAttentionScale(headDim int) float32 { return ops.AttentionScale(headDim) }

// ln records a LayerNorm with the epsilon 1e-5 of the FastConformer models into a fresh intermediate.
func (r *rec) ln(w, bias, in backend.DevicePtr, rows, dim int) (backend.DevicePtr, error) {
	return r.layerNorm(w, bias, in, rows, dim, 1e-5)
}

// batchNorm1D records an inference batch norm over [channels, length] into a fresh intermediate.
func (r *rec) batchNorm1D(dWeight, dBias, dMean, dVar, dIn backend.DevicePtr, channels, length int, eps float32) (backend.DevicePtr, error) {
	dOut, err := r.alloc(int64(channels * length * 4))
	if err != nil {
		return nil, fmt.Errorf("batchNorm1D alloc failed: %w", err)
	}
	if dWeight != nil {
		r.b.Call("BatchNorm1D", dIn, dWeight, dBias, dMean, dVar, dOut, channels, length, eps)
	}
	return dOut, nil
}

// depthwiseConv1D records a depthwise 1-D convolution (a [channels,1,length] 2-D depthwise conv) into a fresh intermediate.
func (r *rec) depthwiseConv1D(dWeight, dBias, dIn backend.DevicePtr, channels, inLength, kernelSize, stride, padding int) (backend.DevicePtr, int, error) {
	outLength := (inLength+2*padding-kernelSize)/stride + 1
	dOut, err := r.alloc(int64(channels * outLength * 4))
	if err != nil {
		return nil, 0, fmt.Errorf("depthwiseConv1D alloc failed: %w", err)
	}
	r.b.DepthwiseConv2D(dWeight, dBias, dIn, dOut, channels, 1, inLength, 1, kernelSize, 1, stride, 0, padding, 1, outLength)
	return dOut, outLength, nil
}

// TODO: add comment
func RealignDepthwiseWeights1D(raw []float32, channels, kernelSize int) []float32 {
	if len(raw) != channels*kernelSize {
		return raw
	}
	out := make([]float32, len(raw))
	copy(out, raw)
	return out
}

// recRelPositionalEmbeddings records the sinusoidal relative-position table (row p = relative position (seqLen-1)-p, sin and
// cos interleaved, f_i = 1/10000^(2i/hidden); SinCosTable on the device) and its optional projection.
func recRelPositionalEmbeddings(r *rec, dPosWeight backend.DevicePtr, seqLen, hiddenDim int) (backend.DevicePtr, error) {
	numPos := 2*seqLen - 1
	if numPos < 1 || hiddenDim < 2 || hiddenDim%2 != 0 {
		return nil, fmt.Errorf("recRelPositionalEmbeddings: seqLen %d, hidden dim %d", seqLen, hiddenDim)
	}
	posIDs := make([]float32, numPos)
	for p := range posIDs {
		posIDs[p] = float32((seqLen - 1) - p)
	}
	dPos, err := r.constF32(posIDs)
	if err != nil {
		return nil, fmt.Errorf("upload positions failed: %w", err)
	}
	dP, err := r.alloc(int64(numPos * hiddenDim * 4))
	if err != nil {
		return nil, fmt.Errorf("alloc dP failed: %w", err)
	}
	r.b.SinCosTable(dP, dPos, dPos, numPos, hiddenDim/2, backend.SINCOS_SIN_COS_PAIRS, 10000, float32(hiddenDim/2))
	if dPosWeight == nil {
		return dP, nil
	}
	dR, err := r.alloc(int64(numPos * hiddenDim * 4))
	if err != nil {
		return nil, fmt.Errorf("alloc dR failed: %w", err)
	}
	r.b.MatMul(dP, dPosWeight, dR, numPos, hiddenDim, hiddenDim, false, true)
	r.free(dP)
	return dR, nil
}

// recFastConformerBlock records one NeMo ConformerLayer of the CTC encoder over [seqLen, dim]: macaron FFN (half residual),
// relative-position self-attention, the conv module, the second macaron FFN and the output LayerNorm.
func recFastConformerBlock(r *rec, dIn backend.DevicePtr, weights model.FastConformerWeights, dim, numHeads, seqLen, convKernelSize, blockIdx int, eps float32) (backend.DevicePtr, error) {
	headDim := dim / numHeads
	scale := CalculateAttentionScale(headDim)

	dFFN1Norm, errFFN1N := r.ln(weights.FFN1NormGamma, weights.FFN1NormBeta, dIn, seqLen, dim)
	if errFFN1N != nil {
		return nil, fmt.Errorf("FFN1 Norm failed: %w", errFFN1N)
	}
	defer r.free(dFFN1Norm)

	intermediateDim := dim * 4
	dFFN1W1, errFFN1W1 := r.matMul(dFFN1Norm, weights.FFN1W1, seqLen, intermediateDim, dim, false, true)
	if errFFN1W1 != nil {
		return nil, fmt.Errorf("FFN1 W1 MatMul failed: %w", errFFN1W1)
	}
	defer r.free(dFFN1W1)
	if weights.FFN1B1 != nil {
		r.b.BiasAdd(dFFN1W1, weights.FFN1B1, dFFN1W1, seqLen, intermediateDim)
	}

	dFFN1Act, errFFN1Act := r.siluNew(dFFN1W1, seqLen*intermediateDim)
	if errFFN1Act != nil {
		return nil, fmt.Errorf("FFN1 SiLU failed: %w", errFFN1Act)
	}
	defer r.free(dFFN1Act)

	dFFN1W2, errFFN1W2 := r.matMul(dFFN1Act, weights.FFN1W2, seqLen, dim, intermediateDim, false, true)
	if errFFN1W2 != nil {
		return nil, fmt.Errorf("FFN1 W2 MatMul failed: %w", errFFN1W2)
	}
	defer r.free(dFFN1W2)
	if weights.FFN1B2 != nil {
		r.b.BiasAdd(dFFN1W2, weights.FFN1B2, dFFN1W2, seqLen, dim)
	}

	dRes1, errRes1 := r.alloc(int64(seqLen * dim * 4))
	if errRes1 != nil {
		return nil, fmt.Errorf("FFN1 alloc residual failed: %w", errRes1)
	}
	r.b.Scale(dFFN1W2, dRes1, seqLen*dim, 0.5)
	r.b.Add(dIn, dRes1, dRes1, seqLen*dim)

	dAttnNorm, errAttnN := r.ln(weights.AttnNormGamma, weights.AttnNormBeta, dRes1, seqLen, dim)
	if errAttnN != nil {
		r.free(dRes1)
		return nil, fmt.Errorf("Attn Norm failed: %w", errAttnN)
	}
	defer r.free(dAttnNorm)

	dQ, errQ := r.matMul(dAttnNorm, weights.Wq, seqLen, dim, dim, false, true)
	if errQ != nil {
		r.free(dRes1)
		return nil, fmt.Errorf("Attn Wq failed: %w", errQ)
	}
	defer r.free(dQ)
	if weights.Bq != nil {
		r.b.BiasAdd(dQ, weights.Bq, dQ, seqLen, dim)
	}

	dK, errK := r.matMul(dAttnNorm, weights.Wk, seqLen, dim, dim, false, true)
	if errK != nil {
		r.free(dRes1)
		return nil, fmt.Errorf("Attn Wk failed: %w", errK)
	}
	defer r.free(dK)
	if weights.Bk != nil {
		r.b.BiasAdd(dK, weights.Bk, dK, seqLen, dim)
	}

	dV, errV := r.matMul(dAttnNorm, weights.Wv, seqLen, dim, dim, false, true)
	if errV != nil {
		r.free(dRes1)
		return nil, fmt.Errorf("Attn Wv failed: %w", errV)
	}
	defer r.free(dV)
	if weights.Bv != nil {
		r.b.BiasAdd(dV, weights.Bv, dV, seqLen, dim)
	}

	dPos, errPos := recRelPositionalEmbeddings(r, weights.PosWeight, seqLen, dim)
	if errPos != nil {
		r.free(dRes1)
		return nil, fmt.Errorf("Attn position table failed: %w", errPos)
	}
	defer r.free(dPos)
	// The projections are [seqLen, dim] with the heads side by side in every row; recRelPositionAttention takes them in that
	// layout and permutes the heads apart itself.
	dAttnOut, errRelAttn := recRelPositionAttention(r, dQ, dK, dV, dPos, weights.PosBiasU, weights.PosBiasV, nil, seqLen, numHeads, headDim, scale)
	if errRelAttn != nil {
		r.free(dRes1)
		return nil, fmt.Errorf("Attn Relative Self Attention failed: %w", errRelAttn)
	}
	defer r.free(dAttnOut)

	dAttnProj, errAttnProj := r.matMul(dAttnOut, weights.Wo, seqLen, dim, dim, false, true)
	if errAttnProj != nil {
		r.free(dRes1)
		return nil, fmt.Errorf("Attn Wo failed: %w", errAttnProj)
	}
	defer r.free(dAttnProj)
	if weights.Bo != nil {
		r.b.BiasAdd(dAttnProj, weights.Bo, dAttnProj, seqLen, dim)
	}

	dRes2, errRes2 := r.alloc(int64(seqLen * dim * 4))
	if errRes2 != nil {
		r.free(dRes1)
		return nil, fmt.Errorf("Attn alloc residual failed: %w", errRes2)
	}
	r.b.Add(dRes1, dAttnProj, dRes2, seqLen*dim)
	r.free(dRes1)

	dConvNorm, errConvN := r.ln(weights.ConvNormGamma, weights.ConvNormBeta, dRes2, seqLen, dim)
	if errConvN != nil {
		r.free(dRes2)
		return nil, fmt.Errorf("Conv Norm failed: %w", errConvN)
	}
	defer r.free(dConvNorm)

	dPoint1, errPoint1 := r.matMul(dConvNorm, weights.ConvPoint1W, seqLen, dim*2, dim, false, true)
	if errPoint1 != nil {
		r.free(dRes2)
		return nil, fmt.Errorf("Conv Pointwise1 failed: %w", errPoint1)
	}
	defer r.free(dPoint1)
	if weights.ConvPoint1B != nil {
		r.b.BiasAdd(dPoint1, weights.ConvPoint1B, dPoint1, seqLen, dim*2)
	}

	dPoint1T, errTransP1 := r.alloc(int64(dim * 2 * seqLen * 4))
	if errTransP1 != nil {
		r.free(dRes2)
		return nil, fmt.Errorf("Conv Pointwise1 transpose alloc failed: %w", errTransP1)
	}
	defer r.free(dPoint1T)
	r.b.Transpose(dPoint1, dPoint1T, []int{seqLen, dim * 2}, []int{1, 0})

	glueA := dPoint1T.Offset(0, int64(dim*seqLen)*4)
	glueB := dPoint1T.Offset(int64(dim*seqLen)*4, int64(dim*seqLen)*4)
	dGateSig, errGateSig := r.alloc(int64(dim * seqLen * 4))
	if errGateSig != nil {
		r.free(dRes2)
		return nil, fmt.Errorf("Conv GLU sigmoid alloc failed: %w", errGateSig)
	}
	defer r.free(dGateSig)
	r.b.Sigmoid(glueB, dGateSig, dim*seqLen)

	dConvT, errTrans1 := r.alloc(int64(dim * seqLen * 4))
	if errTrans1 != nil {
		r.free(dRes2)
		return nil, fmt.Errorf("Conv Transpose1 alloc failed: %w", errTrans1)
	}
	defer r.free(dConvT)
	r.b.Mul(glueA, dGateSig, dConvT, dim*seqLen)

	padSize := (convKernelSize - 1) / 2
	dDepthwise, _, errDepth := r.depthwiseConv1D(weights.ConvDepthW, weights.ConvDepthB, dConvT, dim, seqLen, convKernelSize, 1, padSize)
	if errDepth != nil {
		r.free(dRes2)
		return nil, fmt.Errorf("Conv Depthwise failed: %w", errDepth)
	}
	defer r.free(dDepthwise)

	dBN, errBN := r.batchNorm1D(weights.ConvBNGamma, weights.ConvBNBeta, weights.ConvBNMean, weights.ConvBNVar, dDepthwise, dim, seqLen, eps)
	if errBN != nil {
		r.free(dRes2)
		return nil, fmt.Errorf("Conv BatchNorm failed: %w", errBN)
	}
	defer r.free(dBN)

	dConvAct, errConvAct := r.siluNew(dBN, dim*seqLen)
	if errConvAct != nil {
		r.free(dRes2)
		return nil, fmt.Errorf("Conv SiLU failed: %w", errConvAct)
	}
	defer r.free(dConvAct)

	dConvActT, errTrans2 := r.alloc(int64(seqLen * dim * 4))
	if errTrans2 != nil {
		r.free(dRes2)
		return nil, fmt.Errorf("Conv Transpose2 alloc failed: %w", errTrans2)
	}
	defer r.free(dConvActT)
	r.b.Transpose(dConvAct, dConvActT, []int{dim, seqLen}, []int{1, 0})

	dPoint2, errPoint2 := r.matMul(dConvActT, weights.ConvPoint2W, seqLen, dim, dim, false, true)
	if errPoint2 != nil {
		r.free(dRes2)
		return nil, fmt.Errorf("Conv Pointwise2 failed: %w", errPoint2)
	}
	defer r.free(dPoint2)
	if weights.ConvPoint2B != nil {
		r.b.BiasAdd(dPoint2, weights.ConvPoint2B, dPoint2, seqLen, dim)
	}

	dRes3, errRes3 := r.alloc(int64(seqLen * dim * 4))
	if errRes3 != nil {
		r.free(dRes2)
		return nil, fmt.Errorf("Conv alloc residual failed: %w", errRes3)
	}
	r.b.Add(dRes2, dPoint2, dRes3, seqLen*dim)
	r.free(dRes2)

	dFFN2Norm, errFFN2N := r.ln(weights.FFN2NormGamma, weights.FFN2NormBeta, dRes3, seqLen, dim)
	if errFFN2N != nil {
		r.free(dRes3)
		return nil, fmt.Errorf("FFN2 Norm failed: %w", errFFN2N)
	}
	defer r.free(dFFN2Norm)

	dFFN2W1, errFFN2W1 := r.matMul(dFFN2Norm, weights.FFN2W1, seqLen, intermediateDim, dim, false, true)
	if errFFN2W1 != nil {
		r.free(dRes3)
		return nil, fmt.Errorf("FFN2 W1 MatMul failed: %w", errFFN2W1)
	}
	defer r.free(dFFN2W1)
	if weights.FFN2B1 != nil {
		r.b.BiasAdd(dFFN2W1, weights.FFN2B1, dFFN2W1, seqLen, intermediateDim)
	}

	dFFN2Act, errFFN2Act := r.siluNew(dFFN2W1, seqLen*intermediateDim)
	if errFFN2Act != nil {
		r.free(dRes3)
		return nil, fmt.Errorf("FFN2 SiLU failed: %w", errFFN2Act)
	}
	defer r.free(dFFN2Act)

	dFFN2W2, errFFN2W2 := r.matMul(dFFN2Act, weights.FFN2W2, seqLen, dim, intermediateDim, false, true)
	if errFFN2W2 != nil {
		r.free(dRes3)
		return nil, fmt.Errorf("FFN2 W2 MatMul failed: %w", errFFN2W2)
	}
	defer r.free(dFFN2W2)
	if weights.FFN2B2 != nil {
		r.b.BiasAdd(dFFN2W2, weights.FFN2B2, dFFN2W2, seqLen, dim)
	}

	dRes4, errRes4 := r.alloc(int64(seqLen * dim * 4))
	if errRes4 != nil {
		r.free(dRes3)
		return nil, fmt.Errorf("FFN2 alloc residual failed: %w", errRes4)
	}
	r.b.Scale(dFFN2W2, dRes4, seqLen*dim, 0.5)
	r.b.Add(dRes3, dRes4, dRes4, seqLen*dim)
	r.free(dRes3)

	if weights.FinalNormGamma != nil {
		dFinalNorm, errFinalN := r.ln(weights.FinalNormGamma, weights.FinalNormBeta, dRes4, seqLen, dim)
		r.free(dRes4)
		if errFinalN != nil {
			return nil, fmt.Errorf("Final Norm failed: %w", errFinalN)
		}
		return dFinalNorm, nil
	}

	return dRes4, nil
}

// TODO: add comment
func recFastConformerSubsampling(
	r *rec,
	dMel backend.DevicePtr,
	w1, b1 backend.DevicePtr,
	w2, dwB2, pw2, b2 backend.DevicePtr,
	w3, dwB3, pw3, b3 backend.DevicePtr,
	wProj, bProj backend.DevicePtr,
	nMels, numFrames, channels, encoderDim int,
) (backend.DevicePtr, int, error) {
	if w1 == nil {
		return nil, 0, fmt.Errorf("subsampling: missing encoder.pre.conv.0.weight")
	}

	const k, stride, pad = 3, 2, 1
	outDim := func(n int) int { return (n+2*pad-k)/stride + 1 }

	h, wd := outDim(numFrames), outDim(nMels)
	x, errAlloc0 := r.alloc(int64(channels * h * wd * 4))
	if errAlloc0 != nil {
		return nil, 0, fmt.Errorf("subsampling stage 0 alloc failed: %w", errAlloc0)
	}
	r.b.Conv2D(w1, b1, dMel, x, 1, channels, numFrames, nMels, k, k, stride, stride, pad, pad)
	r.b.ReLU(x, x, channels*h*wd)

	if w2 == nil {
		r.free(x)
		return nil, 0, fmt.Errorf("subsampling: missing encoder.pre.conv.2.weight")
	}
	h1, wd1 := outDim(h), outDim(wd)
	dDepth1, errAllocD1 := r.alloc(int64(channels * h1 * wd1 * 4))
	if errAllocD1 != nil {
		r.free(x)
		return nil, 0, fmt.Errorf("subsampling stage 1 depthwise alloc failed: %w", errAllocD1)
	}
	r.b.DepthwiseConv2D(w2, dwB2, x, dDepth1, channels, h, wd, k, k, stride, stride, pad, pad, h1, wd1)
	r.free(x)
	if pw2 == nil {
		r.free(dDepth1)
		return nil, 0, fmt.Errorf("subsampling: missing encoder.pre.conv.3.weight")
	}
	dPoint1, errAllocP1 := r.alloc(int64(channels * h1 * wd1 * 4))
	if errAllocP1 != nil {
		r.free(dDepth1)
		return nil, 0, fmt.Errorf("subsampling stage 1 pointwise alloc failed: %w", errAllocP1)
	}
	r.b.Conv2D(pw2, b2, dDepth1, dPoint1, channels, channels, h1, wd1, 1, 1, 1, 1, 0, 0)
	r.free(dDepth1)
	r.b.ReLU(dPoint1, dPoint1, channels*h1*wd1)

	if w3 == nil {
		r.free(dPoint1)
		return nil, 0, fmt.Errorf("subsampling: missing encoder.pre.conv.5.weight")
	}
	h2, wd2 := outDim(h1), outDim(wd1)
	dDepth2, errAllocD2 := r.alloc(int64(channels * h2 * wd2 * 4))
	if errAllocD2 != nil {
		r.free(dPoint1)
		return nil, 0, fmt.Errorf("subsampling stage 2 depthwise alloc failed: %w", errAllocD2)
	}
	r.b.DepthwiseConv2D(w3, dwB3, dPoint1, dDepth2, channels, h1, wd1, k, k, stride, stride, pad, pad, h2, wd2)
	r.free(dPoint1)
	if pw3 == nil {
		r.free(dDepth2)
		return nil, 0, fmt.Errorf("subsampling: missing encoder.pre.conv.6.weight")
	}
	dPoint2, errAllocP2 := r.alloc(int64(channels * h2 * wd2 * 4))
	if errAllocP2 != nil {
		r.free(dDepth2)
		return nil, 0, fmt.Errorf("subsampling stage 2 pointwise alloc failed: %w", errAllocP2)
	}
	r.b.Conv2D(pw3, b3, dDepth2, dPoint2, channels, channels, h2, wd2, 1, 1, 1, 1, 0, 0)
	r.free(dDepth2)
	r.b.ReLU(dPoint2, dPoint2, channels*h2*wd2)

	flat := channels * wd2
	dTM, errAllocTM := r.alloc(int64(h2 * flat * 4))
	if errAllocTM != nil {
		r.free(dPoint2)
		return nil, 0, fmt.Errorf("subsampling transpose alloc failed: %w", errAllocTM)
	}
	r.b.Transpose(dPoint2, dTM, []int{channels, h2, wd2}, []int{1, 0, 2})
	r.free(dPoint2)

	if wProj == nil {
		return dTM, h2, nil
	}

	dProj, errProj := r.matMul(dTM, wProj, h2, encoderDim, flat, false, true)
	r.free(dTM)
	if errProj != nil {
		return nil, 0, fmt.Errorf("subsampling proj failed (stem produces %d features per frame, %d channels x %d mel bins -- does encoder.pre.out expect a different width?): %w", flat, channels, wd2, errProj)
	}
	if bProj != nil {
		r.b.BiasAdd(dProj, bProj, dProj, h2, encoderDim)
	}
	return dProj, h2, nil
}

// FastConformerBlock runs one CTC FastConformer block over seqLen frames as one compiled program (built per call) and returns a
// fresh [seqLen, dim] buffer. The model runner records all blocks into its own cached program (runCTC); this entry serves
// single-block checks.
func FastConformerBlock(ctx core.GPUContext, dIn backend.DevicePtr, weights model.FastConformerWeights, dim, numHeads, seqLen, convKernelSize, blockIdx int, eps float32) (backend.DevicePtr, error) {
	return runOnce(ctx, []backend.DevicePtr{dIn}, int64(seqLen*dim*4), func(r *rec, in []backend.DevicePtr) (backend.DevicePtr, error) {
		return recFastConformerBlock(r, in[0], weights, dim, numHeads, seqLen, convKernelSize, blockIdx, eps)
	})
}

// FastConformerSubsampling runs the CTC conv stem over numFrames mel frames as one compiled program (built per call).
func FastConformerSubsampling(
	ctx core.GPUContext,
	dMel backend.DevicePtr,
	w1, b1 backend.DevicePtr,
	w2, dwB2, pw2, b2 backend.DevicePtr,
	w3, dwB3, pw3, b3 backend.DevicePtr,
	wProj, bProj backend.DevicePtr,
	nMels, numFrames, channels, encoderDim int,
) (backend.DevicePtr, int, error) {
	n := ctcFrameCount(numFrames)
	width := encoderDim
	if wProj == nil {
		width = channels * ctcFrameCount(nMels)
	}
	out, err := runOnce(ctx, []backend.DevicePtr{dMel}, int64(n*width*4), func(r *rec, in []backend.DevicePtr) (backend.DevicePtr, error) {
		o, got, err := recFastConformerSubsampling(r, in[0], w1, b1, w2, dwB2, pw2, b2, w3, dwB3, pw3, b3, wProj, bProj, nMels, numFrames, channels, encoderDim)
		if err == nil && got != n {
			err = fmt.Errorf("subsampling produced %d frames, expected %d", got, n)
		}
		return o, err
	})
	return out, n, err
}
