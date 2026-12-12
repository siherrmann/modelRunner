package prog

import "github.com/siherrmann/gpuer/backend"

// AttentionWithScores records full-precision attention head by head and query chunk by chunk: scores = Q x K (K already in
// [headDim, seqKV] layout per head), softmax(scale*scores), out = scores x V. This is the op sequence the former
// gengine.EagerCrossAttentionWithScores issued; the score tile of each chunk is arena scratch whose lifetime ends with the
// chunk, so all chunks share one tile. q is [batch*nHeads, seqQ, headDim], k [batch*nHeads, headDim, seqKV] (transposed),
// v [batch*nHeads, seqKV, headDim], out [batch*nHeads, seqQ, headDim].
func (p *Plan) AttentionWithScores(dQ, dK, dV, dOut backend.DevicePtr, batch, seqLenQ, seqLenKV, nHeads, headDim int, scale float32) {
	qHeadStride := int64(seqLenQ * headDim * 4)
	kvHeadStride := int64(seqLenKV * headDim * 4)
	totalHeads := batch * nHeads
	chunkM := 1024
	if chunkM > seqLenQ {
		chunkM = seqLenQ
	}
	for h := 0; h < totalHeads; h++ {
		qSlice := dQ.Offset(int64(h)*qHeadStride, qHeadStride)
		kSlice := dK.Offset(int64(h)*kvHeadStride, kvHeadStride)
		vSlice := dV.Offset(int64(h)*kvHeadStride, kvHeadStride)
		outSlice := dOut.Offset(int64(h)*qHeadStride, qHeadStride)
		for chunk := 0; chunk < seqLenQ; chunk += chunkM {
			cur := chunkM
			if chunk+cur > seqLenQ {
				cur = seqLenQ - chunk
			}
			qChunk := qSlice.Offset(int64(chunk*headDim*4), int64(cur*headDim*4))
			outChunk := outSlice.Offset(int64(chunk*headDim*4), int64(cur*headDim*4))
			scores := p.Scratch(int64(cur * seqLenKV * 4))
			p.Call("MatMulCustom", qChunk, kSlice, scores, cur, seqLenKV, headDim, false, false)
			p.Call("Softmax", scores, scores, cur, seqLenKV, scale)
			p.Call("MatMulCustom", scores, vSlice, outChunk, cur, headDim, seqLenKV, false, false)
		}
	}
}

// RMSNorm normalises rows with a learned scale; a nil gamma records nothing (the former Eager helper's guard).
func (b *Builder) RMSNorm(in, gamma, out backend.DevicePtr, rows, dim int, eps float32) {
	if gamma == nil {
		return
	}
	b.Call("RMSNorm", in, gamma, out, rows, dim, eps)
}

// Stream is the stream the program is captured on and replayed on (the context's, or the one NewPlan created).
func (b *Builder) Stream() backend.Stream { return b.ctx.Stream }
