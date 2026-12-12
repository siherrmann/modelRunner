package audio

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

const (
	NEMOTRON_POS_ENC_MAX_LEN = 5000          // TODO: add info
	BIG_NEGATIVE             = float32(-1e9) // TODO: add info
)

// nemotronPosEncMaxLen is asr.encoder.pos_emb_max_len from the checkpoint's
// own GGUF metadata: encoder.pos_enc.pe holds 2*maxLen-1 rows, the relative
// positions from +(maxLen-1) down to -(maxLen-1) in descending order (row i
// -> position (maxLen-1)-i). Cross-checked directly against the real
// tensor's shape ([1024, 9999] in ggml's dims order -> 9999 = 2*5000-1).

// nemotronBuildChunkMask uploads nemotronChunkMaskValues as a device buffer.
func nemotronBuildChunkMask(drv backend.GPUDriver, seqLen, leftContext, rightContext int) (backend.DevicePtr, error) {
	return backend.AllocSlice(drv, nemotronChunkMaskValues(seqLen, leftContext, rightContext))
}

// nemotronChunkMaskValues is the additive attention mask (0 visible, BIG_NEGATIVE hidden) of a seqLen x seqLen window under
// NeMo's att_context_style "chunked_limited" (ConformerEncoder._create_masks): the frames form chunks of rightContext+1, and a
// frame sees every frame of its own chunk and of the leftContext/(rightContext+1) chunks before it. So the lookahead is not a
// band: the first frame of a chunk sees rightContext frames ahead, the last one none, which is what lets cache-aware streaming
// encode a whole chunk at once. leftContext <= 0 leaves the past unlimited.
func nemotronChunkMaskValues(seqLen, leftContext, rightContext int) []float32 {
	return nemotronChunkMaskValuesAsym(seqLen, 0, leftContext, rightContext)
}

// nemotronChunkVisible reports whether query frame q sees key frame k under the chunked_limited mask (frame indices counted
// from a chunk boundary).
func nemotronChunkVisible(q, k, leftContext, rightContext int) bool {
	chunk := rightContext + 1
	diff := q/chunk - k/chunk
	return diff >= 0 && (leftContext <= 0 || diff <= leftContext/chunk)
}

// TODO: add comment
func recRelPositionAttention(r *rec, dQ, dK, dV, dPosProj, dPosBiasU, dPosBiasV, dMask backend.DevicePtr, seqLen, numHeads, headDim int, scale float32) (backend.DevicePtr, error) {
	dim := numHeads * headDim
	numPos := 2*seqLen - 1

	permuteHeads := func(src backend.DevicePtr, rows int) (backend.DevicePtr, error) {
		dst, err := r.alloc(int64(rows) * int64(dim) * 4)
		if err != nil {
			return nil, err
		}
		r.b.Transpose(src, dst, []int{rows, numHeads, headDim}, []int{1, 0, 2})
		return dst, nil
	}

	dQP, err := permuteHeads(dQ, seqLen)
	if err != nil {
		return nil, fmt.Errorf("permute Q failed: %w", err)
	}
	defer r.free(dQP)
	dKP, err := permuteHeads(dK, seqLen)
	if err != nil {
		return nil, fmt.Errorf("permute K failed: %w", err)
	}
	defer r.free(dKP)
	dVP, err := permuteHeads(dV, seqLen)
	if err != nil {
		return nil, fmt.Errorf("permute V failed: %w", err)
	}
	defer r.free(dVP)
	dPP, err := permuteHeads(dPosProj, numPos)
	if err != nil {
		return nil, fmt.Errorf("permute pos proj failed: %w", err)
	}
	defer r.free(dPP)

	dQu, err := r.alloc(int64(seqLen) * int64(dim) * 4)
	if err != nil {
		return nil, fmt.Errorf("alloc dQu failed: %w", err)
	}
	defer r.free(dQu)
	r.b.Scale(dQP, dQu, seqLen*dim, 1.0)

	dQv, err := r.alloc(int64(seqLen) * int64(dim) * 4)
	if err != nil {
		return nil, fmt.Errorf("alloc dQv failed: %w", err)
	}
	defer r.free(dQv)
	r.b.Scale(dQP, dQv, seqLen*dim, 1.0)

	headStride := int64(seqLen*headDim) * 4
	for h := 0; h < numHeads; h++ {
		block := dQu.Offset(int64(h)*headStride, headStride)
		if dPosBiasU != nil {
			bias := dPosBiasU.Offset(int64(h*headDim)*4, int64(headDim*4))
			r.b.BiasAdd(block, bias, block, seqLen, headDim)
		}
	}
	for h := 0; h < numHeads; h++ {
		block := dQv.Offset(int64(h)*headStride, headStride)
		if dPosBiasV != nil {
			bias := dPosBiasV.Offset(int64(h*headDim)*4, int64(headDim*4))
			r.b.BiasAdd(block, bias, block, seqLen, headDim)
		}
	}

	dOut, err := r.alloc(int64(seqLen) * int64(dim) * 4)
	if err != nil {
		return nil, fmt.Errorf("NemotronRelPositionAttention alloc dOut failed: %w", err)
	}

	dScores, err := r.alloc(int64(seqLen * seqLen * 4))
	if err != nil {
		r.free(dOut)
		return nil, fmt.Errorf("alloc dScores failed: %w", err)
	}
	defer r.free(dScores)

	dPosScores, err := r.alloc(int64(seqLen * seqLen * 4))
	if err != nil {
		r.free(dOut)
		return nil, fmt.Errorf("alloc dPosScores failed: %w", err)
	}
	defer r.free(dPosScores)

	dRawPos, err := r.alloc(int64(seqLen * numPos * 4))
	if err != nil {
		r.free(dOut)
		return nil, fmt.Errorf("alloc dRawPos failed: %w", err)
	}
	defer r.free(dRawPos)

	posHeadStride := int64(numPos*headDim) * 4
	for h := 0; h < numHeads; h++ {
		quH := dQu.Offset(int64(h)*headStride, headStride)
		qvH := dQv.Offset(int64(h)*headStride, headStride)
		kH := dKP.Offset(int64(h)*headStride, headStride)
		vH := dVP.Offset(int64(h)*headStride, headStride)
		pH := dPP.Offset(int64(h)*posHeadStride, posHeadStride)
		outH := dOut.Offset(int64(h)*headStride, headStride)

		r.b.MatMul(quH, kH, dScores, seqLen, seqLen, headDim, false, true)
		r.b.MatMul(qvH, pH, dRawPos, seqLen, numPos, headDim, false, true)

		// row i of the position scores is row i of dRawPos shifted by (seqLen-1-i): one strided copy per head (a [seqLen, numPos-1] view
		// starting at column seqLen-1, first seqLen columns).
		recRelShift(r, dRawPos, dPosScores, seqLen, seqLen, numPos)

		r.b.Add(dScores, dPosScores, dScores, seqLen*seqLen)
		if dMask != nil {
			r.b.Add(dScores, dMask, dScores, seqLen*seqLen)
		}

		r.b.Softmax(dScores, dScores, seqLen, seqLen, scale)

		r.b.MatMul(dScores, vH, outH, seqLen, headDim, seqLen, false, false)
	}

	dFinal, err := r.alloc(int64(seqLen) * int64(dim) * 4)
	if err != nil {
		r.free(dOut)
		return nil, fmt.Errorf("alloc dFinal failed: %w", err)
	}
	r.b.Transpose(dOut, dFinal, []int{numHeads, seqLen, headDim}, []int{1, 0, 2})
	r.free(dOut)
	return dFinal, nil
}

// TODO: add comment
func nemotronPosEncSliceAsym(dPE backend.DevicePtr, kLen, qLen, dim int) backend.DevicePtr {
	numPos := kLen + qLen - 1
	startRow := NEMOTRON_POS_ENC_MAX_LEN - kLen
	return dPE.Offset(int64(startRow*dim)*4, int64(numPos*dim)*4)
}

// nemotronBuildChunkMaskAsym uploads nemotronChunkMaskValuesAsym as a device buffer.
func nemotronBuildChunkMaskAsym(drv backend.GPUDriver, qLen, cacheLen, leftContext, rightContext int) (backend.DevicePtr, error) {
	return backend.AllocSlice(drv, nemotronChunkMaskValuesAsym(qLen, cacheLen, leftContext, rightContext))
}

// nemotronChunkMaskValuesAsym is the chunked_limited mask (see nemotronChunkMaskValues) of qLen new queries behind cacheLen
// cached frames, [qLen, cacheLen+qLen]: key j is frame j and query i frame cacheLen+i, counted from the first cached frame,
// which must sit on a chunk boundary (StreamChunk encodes whole chunks and keeps whole chunks cached).
func nemotronChunkMaskValuesAsym(qLen, cacheLen, leftContext, rightContext int) []float32 {
	kLen := cacheLen + qLen
	mask := make([]float32, qLen*kLen)
	for i := 0; i < qLen; i++ {
		for j := 0; j < kLen; j++ {
			if !nemotronChunkVisible(cacheLen+i, j, leftContext, rightContext) {
				mask[i*kLen+j] = BIG_NEGATIVE
			}
		}
	}
	return mask
}

// TODO: add comment
func recRelPositionAttentionAsym(r *rec, dQ, dK, dV, dPosProj, dPosBiasU, dPosBiasV, dMask backend.DevicePtr, qLen, kLen, numHeads, headDim int, scale float32) (backend.DevicePtr, error) {
	dim := numHeads * headDim
	numPos := kLen + qLen - 1

	permuteHeads := func(src backend.DevicePtr, rows int) (backend.DevicePtr, error) {
		dst, err := r.alloc(int64(rows) * int64(dim) * 4)
		if err != nil {
			return nil, err
		}
		r.b.Transpose(src, dst, []int{rows, numHeads, headDim}, []int{1, 0, 2})
		return dst, nil
	}

	dQP, err := permuteHeads(dQ, qLen)
	if err != nil {
		return nil, fmt.Errorf("permute Q failed: %w", err)
	}
	defer r.free(dQP)
	dKP, err := permuteHeads(dK, kLen)
	if err != nil {
		return nil, fmt.Errorf("permute K failed: %w", err)
	}
	defer r.free(dKP)
	dVP, err := permuteHeads(dV, kLen)
	if err != nil {
		return nil, fmt.Errorf("permute V failed: %w", err)
	}
	defer r.free(dVP)
	dPP, err := permuteHeads(dPosProj, numPos)
	if err != nil {
		return nil, fmt.Errorf("permute pos proj failed: %w", err)
	}
	defer r.free(dPP)

	dQu, err := r.alloc(int64(qLen) * int64(dim) * 4)
	if err != nil {
		return nil, fmt.Errorf("alloc dQu failed: %w", err)
	}
	defer r.free(dQu)
	r.b.Scale(dQP, dQu, qLen*dim, 1.0)

	dQv, err := r.alloc(int64(qLen) * int64(dim) * 4)
	if err != nil {
		return nil, fmt.Errorf("alloc dQv failed: %w", err)
	}
	defer r.free(dQv)
	r.b.Scale(dQP, dQv, qLen*dim, 1.0)

	qHeadStride := int64(qLen*headDim) * 4
	kHeadStride := int64(kLen*headDim) * 4
	for h := 0; h < numHeads; h++ {
		block := dQu.Offset(int64(h)*qHeadStride, qHeadStride)
		if dPosBiasU != nil {
			bias := dPosBiasU.Offset(int64(h*headDim)*4, int64(headDim*4))
			r.b.BiasAdd(block, bias, block, qLen, headDim)
		}
	}
	for h := 0; h < numHeads; h++ {
		block := dQv.Offset(int64(h)*qHeadStride, qHeadStride)
		if dPosBiasV != nil {
			bias := dPosBiasV.Offset(int64(h*headDim)*4, int64(headDim*4))
			r.b.BiasAdd(block, bias, block, qLen, headDim)
		}
	}

	dOut, err := r.alloc(int64(qLen) * int64(dim) * 4)
	if err != nil {
		return nil, fmt.Errorf("NemotronRelPositionAttentionAsym alloc dOut failed: %w", err)
	}

	dScores, err := r.alloc(int64(qLen * kLen * 4))
	if err != nil {
		r.free(dOut)
		return nil, fmt.Errorf("alloc dScores failed: %w", err)
	}
	defer r.free(dScores)

	dPosScores, err := r.alloc(int64(qLen * kLen * 4))
	if err != nil {
		r.free(dOut)
		return nil, fmt.Errorf("alloc dPosScores failed: %w", err)
	}
	defer r.free(dPosScores)

	dRawPos, err := r.alloc(int64(qLen * numPos * 4))
	if err != nil {
		r.free(dOut)
		return nil, fmt.Errorf("alloc dRawPos failed: %w", err)
	}
	defer r.free(dRawPos)

	posHeadStride := int64(numPos*headDim) * 4
	for h := 0; h < numHeads; h++ {
		quH := dQu.Offset(int64(h)*qHeadStride, qHeadStride)
		qvH := dQv.Offset(int64(h)*qHeadStride, qHeadStride)
		kH := dKP.Offset(int64(h)*kHeadStride, kHeadStride)
		vH := dVP.Offset(int64(h)*kHeadStride, kHeadStride)
		pH := dPP.Offset(int64(h)*posHeadStride, posHeadStride)
		outH := dOut.Offset(int64(h)*qHeadStride, qHeadStride)

		r.b.MatMul(quH, kH, dScores, qLen, kLen, headDim, false, true)
		r.b.MatMul(qvH, pH, dRawPos, qLen, numPos, headDim, false, true)

		// row i of the position scores is row i of dRawPos shifted by (qLen-1-i): one strided copy per head.
		recRelShift(r, dRawPos, dPosScores, qLen, kLen, numPos)

		r.b.Add(dScores, dPosScores, dScores, qLen*kLen)
		if dMask != nil {
			r.b.Add(dScores, dMask, dScores, qLen*kLen)
		}

		r.b.Softmax(dScores, dScores, qLen, kLen, scale)

		r.b.MatMul(dScores, vH, outH, qLen, headDim, kLen, false, false)
	}

	dFinal, err := r.alloc(int64(qLen) * int64(dim) * 4)
	if err != nil {
		r.free(dOut)
		return nil, fmt.Errorf("alloc dFinal failed: %w", err)
	}
	r.b.Transpose(dOut, dFinal, []int{numHeads, qLen, headDim}, []int{1, 0, 2})
	r.free(dOut)
	return dFinal, nil
}

// recRelShift records the Transformer-XL relative shift: row i (of qLen) of dst is the kLen scores of row i of raw ([qLen, numPos],
// numPos = kLen+qLen-1) starting at column qLen-1-i. Rows are numPos apart in raw and the start column drops by one per row, so
// the whole shift is ONE strided copy of a [qLen, numPos-1] view that starts at column qLen-1 (a single row needs no shift).
func recRelShift(r *rec, raw, dst backend.DevicePtr, qLen, kLen, numPos int) {
	if qLen == 1 {
		r.b.Slice(raw, dst, 1, numPos, 0, kLen)
		return
	}
	r.b.Slice(raw.Offset(int64(qLen-1)*4, int64(qLen*numPos-(qLen-1))*4), dst, qLen, numPos-1, 0, kLen)
}
