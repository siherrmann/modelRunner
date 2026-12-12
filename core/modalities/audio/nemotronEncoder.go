// Package audio's Nemotron 3.5 ASR Streaming support (nemotron*.go files)
// ports nvidia/nemotron-3.5-asr-streaming-0.6b: architecture "FastConformer-
// CacheAware-RNNT with Prompt" (its own README's term). Every numeric
// detail below -- subsampling padding/stride, the Transformer-XL rel_shift
// derivation, the GLU/causal-conv conv module, the chunked_limited context
// window -- was cross-checked against two sources: (1) the real published
// GGUF's own metadata and tensor shapes (asr.* keys, encoder.layers.*
// tensor names/dims), and (2) NeMo's own source
// (nemo/collections/asr/parts/submodules/{subsampling,multi_head_attention,
// conformer_modules,causal_convs}.py on github.com/NVIDIA/NeMo), not
// invented or approximated.
//
// NemotronEncoderForward is the offline evaluation of the cache-aware model:
// the checkpoint's metadata (asr.encoder.att_context_style=chunked_limited,
// asr.encoder.offline_left_ctx/offline_right_ctx) gives the attention mask of
// NeMo's ConformerEncoder (chunks of rightContext+1 frames that see their own
// chunk and leftContext/(rightContext+1) chunks back, nemotronChunkVisible),
// and with the causal (left padded) conv the whole utterance in one call
// computes the same frames chunk-by-chunk streaming with the encoder cache
// (NemotronEncoderForwardCached, StreamChunk) does.
package audio

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

// TODO: add comment
func nemotronPosEncSlice(dPE backend.DevicePtr, seqLen, dim int) backend.DevicePtr {
	numPos := 2*seqLen - 1
	startRow := NEMOTRON_POS_ENC_MAX_LEN - seqLen
	return dPE.Offset(int64(startRow*dim)*4, int64(numPos*dim)*4)
}

// nemotronEncoderBlock runs one Cache-Aware FastConformer layer: macaron
// FFN1 (half-residual) -> RelPositionMultiHeadAttention -> GLU causal conv
// module -> macaron FFN2 (half-residual) -> final LayerNorm. Mirrors
// dispatch.go's FastConformerBlock structurally, but every sub-module is
// this model's own (real GLU conv, real Transformer-XL attention) and none
// of the linear projections carry a bias (asr.encoder.use_bias=false).
func recEncoderBlock(r *rec, dIn backend.DevicePtr, l *NemotronEncoderLayer, dPosSlice, dMask backend.DevicePtr, seqLen, dim, numHeads, kernelSize int, eps float32, layerIdx int) (backend.DevicePtr, error) {
	headDim := dim / numHeads
	scale := CalculateAttentionScale(headDim)
	intermediateDim := dim * 4

	dFFN1Norm, err := r.ln(l.FFN1NormW, l.FFN1NormB, dIn, seqLen, dim)
	if err != nil {
		return nil, fmt.Errorf("ffn1 norm failed: %w", err)
	}
	dFFN1Mid, err := r.matMul(dFFN1Norm, l.FFN1W1, seqLen, intermediateDim, dim, false, true)
	r.free(dFFN1Norm)
	if err != nil {
		return nil, fmt.Errorf("ffn1 w1 failed: %w", err)
	}
	r.b.SiLU(dFFN1Mid, dFFN1Mid, seqLen*intermediateDim)
	dFFN1Out, err := r.matMul(dFFN1Mid, l.FFN1W2, seqLen, dim, intermediateDim, false, true)
	r.free(dFFN1Mid)
	if err != nil {
		return nil, fmt.Errorf("ffn1 w2 failed: %w", err)
	}
	dRes1, err := r.alloc(int64(seqLen * dim * 4))
	if err != nil {
		r.free(dFFN1Out)
		return nil, fmt.Errorf("ffn1 residual alloc failed: %w", err)
	}
	r.b.Scale(dFFN1Out, dRes1, seqLen*dim, 0.5)
	r.free(dFFN1Out)
	r.b.Add(dIn, dRes1, dRes1, seqLen*dim)

	dAttnNorm, err := r.ln(l.AttnNormW, l.AttnNormB, dRes1, seqLen, dim)
	if err != nil {
		r.free(dRes1)
		return nil, fmt.Errorf("attn norm failed: %w", err)
	}
	dQ, err := r.matMul(dAttnNorm, l.Wq, seqLen, dim, dim, false, true)
	if err != nil {
		r.free(dRes1)
		r.free(dAttnNorm)
		return nil, fmt.Errorf("attn wq failed: %w", err)
	}
	dK, err := r.matMul(dAttnNorm, l.Wk, seqLen, dim, dim, false, true)
	if err != nil {
		r.free(dRes1)
		r.free(dAttnNorm)
		r.free(dQ)
		return nil, fmt.Errorf("attn wk failed: %w", err)
	}
	dV, err := r.matMul(dAttnNorm, l.Wv, seqLen, dim, dim, false, true)
	r.free(dAttnNorm)
	if err != nil {
		r.free(dRes1)
		r.free(dQ)
		r.free(dK)
		return nil, fmt.Errorf("attn wv failed: %w", err)
	}

	dPosProj, err := r.matMul(dPosSlice, l.LinearPosW, 2*seqLen-1, dim, dim, false, true)
	if err != nil {
		r.free(dRes1)
		r.free(dQ)
		r.free(dK)
		r.free(dV)
		return nil, fmt.Errorf("attn linear_pos failed: %w", err)
	}

	dAttnOut, err := recRelPositionAttention(r, dQ, dK, dV, dPosProj, l.PosBiasU, l.PosBiasV, dMask, seqLen, numHeads, headDim, scale)
	r.free(dQ)
	r.free(dK)
	r.free(dV)
	r.free(dPosProj)
	if err != nil {
		r.free(dRes1)
		return nil, fmt.Errorf("rel-position attention failed: %w", err)
	}

	dAttnProj, err := r.matMul(dAttnOut, l.Wo, seqLen, dim, dim, false, true)
	r.free(dAttnOut)
	if err != nil {
		r.free(dRes1)
		return nil, fmt.Errorf("attn linear_out failed: %w", err)
	}
	dRes2, err := r.alloc(int64(seqLen * dim * 4))
	if err != nil {
		r.free(dRes1)
		r.free(dAttnProj)
		return nil, fmt.Errorf("attn residual alloc failed: %w", err)
	}
	r.b.Add(dRes1, dAttnProj, dRes2, seqLen*dim)
	r.free(dRes1)
	r.free(dAttnProj)

	dConvOut, err := recConvModule(r, dRes2, l, seqLen, dim, kernelSize, eps)
	if err != nil {
		r.free(dRes2)
		return nil, fmt.Errorf("conv module failed: %w", err)
	}

	dRes3, err := r.alloc(int64(seqLen * dim * 4))
	if err != nil {
		r.free(dRes2)
		r.free(dConvOut)
		return nil, fmt.Errorf("conv residual alloc failed: %w", err)
	}
	r.b.Add(dRes2, dConvOut, dRes3, seqLen*dim)
	r.free(dRes2)
	r.free(dConvOut)

	dFFN2Norm, err := r.ln(l.FFN2NormW, l.FFN2NormB, dRes3, seqLen, dim)
	if err != nil {
		r.free(dRes3)
		return nil, fmt.Errorf("ffn2 norm failed: %w", err)
	}
	dFFN2Mid, err := r.matMul(dFFN2Norm, l.FFN2W1, seqLen, intermediateDim, dim, false, true)
	r.free(dFFN2Norm)
	if err != nil {
		r.free(dRes3)
		return nil, fmt.Errorf("ffn2 w1 failed: %w", err)
	}
	r.b.SiLU(dFFN2Mid, dFFN2Mid, seqLen*intermediateDim)
	dFFN2Out, err := r.matMul(dFFN2Mid, l.FFN2W2, seqLen, dim, intermediateDim, false, true)
	r.free(dFFN2Mid)
	if err != nil {
		r.free(dRes3)
		return nil, fmt.Errorf("ffn2 w2 failed: %w", err)
	}
	dRes4, err := r.alloc(int64(seqLen * dim * 4))
	if err != nil {
		r.free(dRes3)
		r.free(dFFN2Out)
		return nil, fmt.Errorf("ffn2 residual alloc failed: %w", err)
	}
	r.b.Scale(dFFN2Out, dRes4, seqLen*dim, 0.5)
	r.free(dFFN2Out)
	r.b.Add(dRes3, dRes4, dRes4, seqLen*dim)
	r.free(dRes3)

	dFinal, err := r.ln(l.FinalNormW, l.FinalNormB, dRes4, seqLen, dim)
	r.free(dRes4)
	if err != nil {
		return nil, fmt.Errorf("final norm failed: %w", err)
	}
	return dFinal, nil
}

// NemotronLayerCache is one encoder layer's persistent cross-chunk state
// for cache-aware streaming: the layer's own attention K/V cache
// ([cachedLen,dim], nil/cachedLen=0 for a fresh session) plus its
// depthwise-conv cache (NemotronConvCache, Phase 1). Bounded: see
// NemotronEncoderCache's own doc comment for why cachedLen never needs
// to exceed leftContext.
type NemotronLayerCache struct {
	KCache, VCache backend.DevicePtr
	Conv           *NemotronConvCache
}

// NemotronEncoderCache is one streaming session's full persistent encoder
// state: a SHARED CachedLen (every layer receives the same qLen each
// call and starts from cacheLen=0 in lockstep at session start, so all
// 24 layers' own K/V cache lengths evolve identically -- there is
// exactly one, not one per layer), each layer's own K/V+conv cache, and
// the subsampling front end's own cache.
//
// CachedLen is the leftContext/chunk whole chunks (56 frames for the real
// checkpoint, chunk = rightContext+1) and no more: under the chunked_limited
// mask (nemotronChunkVisible) a frame of chunk c sees chunks c-56/4..c, so
// with whole chunks encoded per call the oldest cached frame is exactly the
// oldest one the next chunk can reach, and it sits on a chunk boundary as
// nemotronChunkMaskValuesAsym requires (nemotronKeptCacheLen).
type NemotronEncoderCache struct {
	CachedLen   int
	Layers      []NemotronLayerCache
	Subsampling *NemotronSubsamplingCache
}

// TODO: add comment
func NewNemotronEncoderCache(ctx core.GPUContext, numLayers, dim, kernelSize int) (*NemotronEncoderCache, error) {
	layers := make([]NemotronLayerCache, numLayers)
	for i := range layers {
		conv, err := NewNemotronConvCache(ctx, dim, kernelSize)
		if err != nil {
			for j := 0; j < i; j++ {
				layers[j].Conv.Close(ctx)
			}
			return nil, fmt.Errorf("NewNemotronEncoderCache: layer %d: %w", i, err)
		}
		layers[i] = NemotronLayerCache{Conv: conv}
	}
	return &NemotronEncoderCache{Layers: layers, Subsampling: NewNemotronSubsamplingCache()}, nil
}

// nemotronKeptCacheLen is how many of the kLen newest key/value frames stay cached after a chunk: the leftContext/chunk whole
// chunks the next chunk's frames still see under the chunked_limited mask (chunk = rightContext+1), so the first cached frame
// stays on a chunk boundary. leftContext <= 0 means an unlimited past (see nemotronChunkVisible), so the whole history is kept.
func nemotronKeptCacheLen(leftContext, rightContext, kLen int) int {
	chunk := rightContext + 1
	keep := leftContext / chunk * chunk
	if leftContext <= 0 || keep > kLen {
		return kLen
	}
	return keep
}

// Close frees every cached device buffer. It clears the pointers, so a second
// Close does not free the same buffers again.
func (c *NemotronEncoderCache) Close(ctx core.GPUContext) {
	if c == nil {
		return
	}
	c.Subsampling.Close(ctx)
	for i := range c.Layers {
		if c.Layers[i].KCache != nil {
			ctx.FreeBuf(c.Layers[i].KCache)
			c.Layers[i].KCache = nil
		}
		if c.Layers[i].VCache != nil {
			ctx.FreeBuf(c.Layers[i].VCache)
			c.Layers[i].VCache = nil
		}
		c.Layers[i].Conv.Close(ctx)
	}
}

// recEncoderBlockCached records one cache-aware layer for a chunk of qLen frames behind cacheLen cached frames. The layer's
// persistent state enters as ports (dKIn/dVIn: [cacheLen, dim] keys/values, nil when cacheLen == 0; dTailIn: the conv tail) and
// leaves as the updated state (newK/newV hold the newest nemotronKeptCacheLen frames, tailOut the new conv tail).
func recEncoderBlockCached(r *rec, dIn backend.DevicePtr, l *NemotronEncoderLayer, dKIn, dVIn, dTailIn, dPosSlice, dMask backend.DevicePtr, cacheLen, qLen, dim, numHeads, kernelSize, leftContext, rightContext int, eps float32) (dFinal, newK, newV, tailOut backend.DevicePtr, err error) {
	headDim := dim / numHeads
	scale := CalculateAttentionScale(headDim)
	intermediateDim := dim * 4
	kLen := cacheLen + qLen
	fail := func(what string, e error) (backend.DevicePtr, backend.DevicePtr, backend.DevicePtr, backend.DevicePtr, error) {
		return nil, nil, nil, nil, fmt.Errorf("%s: %w", what, e)
	}

	dFFN1Norm, err := r.ln(l.FFN1NormW, l.FFN1NormB, dIn, qLen, dim)
	if err != nil {
		return fail("ffn1 norm", err)
	}
	dFFN1Mid, err := r.matMul(dFFN1Norm, l.FFN1W1, qLen, intermediateDim, dim, false, true)
	r.free(dFFN1Norm)
	if err != nil {
		return fail("ffn1 w1", err)
	}
	r.b.SiLU(dFFN1Mid, dFFN1Mid, qLen*intermediateDim)
	dFFN1Out, err := r.matMul(dFFN1Mid, l.FFN1W2, qLen, dim, intermediateDim, false, true)
	r.free(dFFN1Mid)
	if err != nil {
		return fail("ffn1 w2", err)
	}
	dRes1, err := r.alloc(int64(qLen * dim * 4))
	if err != nil {
		return fail("ffn1 residual alloc", err)
	}
	r.b.Scale(dFFN1Out, dRes1, qLen*dim, 0.5)
	r.free(dFFN1Out)
	r.b.Add(dIn, dRes1, dRes1, qLen*dim)

	dAttnNorm, err := r.ln(l.AttnNormW, l.AttnNormB, dRes1, qLen, dim)
	if err != nil {
		return fail("attn norm", err)
	}
	dQNew, err := r.matMul(dAttnNorm, l.Wq, qLen, dim, dim, false, true)
	if err != nil {
		return fail("attn wq", err)
	}
	dKNew, err := r.matMul(dAttnNorm, l.Wk, qLen, dim, dim, false, true)
	if err != nil {
		return fail("attn wk", err)
	}
	dVNew, err := r.matMul(dAttnNorm, l.Wv, qLen, dim, dim, false, true)
	r.free(dAttnNorm)
	if err != nil {
		return fail("attn wv", err)
	}

	// keys/values of the cached frames followed by this chunk's: [kLen, dim]
	dKConcat, dVConcat := dKNew, dVNew
	if cacheLen > 0 {
		if dKConcat, err = r.alloc(int64(kLen * dim * 4)); err != nil {
			return fail("k-cache concat alloc", err)
		}
		r.b.Concat(dKIn, dKNew, dKConcat, 1, cacheLen*dim, qLen*dim)
		r.free(dKNew)
		if dVConcat, err = r.alloc(int64(kLen * dim * 4)); err != nil {
			return fail("v-cache concat alloc", err)
		}
		r.b.Concat(dVIn, dVNew, dVConcat, 1, cacheLen*dim, qLen*dim)
		r.free(dVNew)
	}

	numPos := kLen + qLen - 1
	dPosProj, err := r.matMul(dPosSlice, l.LinearPosW, numPos, dim, dim, false, true)
	if err != nil {
		return fail("attn linear_pos", err)
	}

	dAttnOut, err := recRelPositionAttentionAsym(r, dQNew, dKConcat, dVConcat, dPosProj, l.PosBiasU, l.PosBiasV, dMask, qLen, kLen, numHeads, headDim, scale)
	r.free(dQNew)
	r.free(dPosProj)
	if err != nil {
		return fail("rel-position attention (cached)", err)
	}

	dAttnProj, err := r.matMul(dAttnOut, l.Wo, qLen, dim, dim, false, true)
	r.free(dAttnOut)
	if err != nil {
		return fail("attn linear_out", err)
	}
	dRes2, err := r.alloc(int64(qLen * dim * 4))
	if err != nil {
		return fail("attn residual alloc", err)
	}
	r.b.Add(dRes1, dAttnProj, dRes2, qLen*dim)
	r.free(dRes1)
	r.free(dAttnProj)

	dConvOut, tailOut, err := recConvModuleCached(r, dRes2, l, dTailIn, kernelSize-1, qLen, dim, kernelSize)
	if err != nil {
		return fail("conv module (cached)", err)
	}
	dRes3, err := r.alloc(int64(qLen * dim * 4))
	if err != nil {
		return fail("conv residual alloc", err)
	}
	r.b.Add(dRes2, dConvOut, dRes3, qLen*dim)
	r.free(dRes2)
	r.free(dConvOut)

	dFFN2Norm, err := r.ln(l.FFN2NormW, l.FFN2NormB, dRes3, qLen, dim)
	if err != nil {
		return fail("ffn2 norm", err)
	}
	dFFN2Mid, err := r.matMul(dFFN2Norm, l.FFN2W1, qLen, intermediateDim, dim, false, true)
	r.free(dFFN2Norm)
	if err != nil {
		return fail("ffn2 w1", err)
	}
	r.b.SiLU(dFFN2Mid, dFFN2Mid, qLen*intermediateDim)
	dFFN2Out, err := r.matMul(dFFN2Mid, l.FFN2W2, qLen, dim, intermediateDim, false, true)
	r.free(dFFN2Mid)
	if err != nil {
		return fail("ffn2 w2", err)
	}
	dRes4, err := r.alloc(int64(qLen * dim * 4))
	if err != nil {
		return fail("ffn2 residual alloc", err)
	}
	r.b.Scale(dFFN2Out, dRes4, qLen*dim, 0.5)
	r.free(dFFN2Out)
	r.b.Add(dRes3, dRes4, dRes4, qLen*dim)
	r.free(dRes3)

	dFinal, err = r.ln(l.FinalNormW, l.FinalNormB, dRes4, qLen, dim)
	r.free(dRes4)
	if err != nil {
		return fail("final norm", err)
	}

	// eviction: the newest nemotronKeptCacheLen frames stay cached
	keep := nemotronKeptCacheLen(leftContext, rightContext, kLen)
	if keep > 0 {
		if newK, err = r.alloc(int64(keep * dim * 4)); err != nil {
			return fail("k-cache evict alloc", err)
		}
		r.b.Slice(dKConcat, newK, 1, kLen*dim, (kLen-keep)*dim, keep*dim)
		if newV, err = r.alloc(int64(keep * dim * 4)); err != nil {
			return fail("v-cache evict alloc", err)
		}
		r.b.Slice(dVConcat, newV, 1, kLen*dim, (kLen-keep)*dim, keep*dim)
	}
	r.free(dKConcat)
	r.free(dVConcat)
	return dFinal, newK, newV, tailOut, nil
}

// recPromptFusion records the prompt-conditioning MLP: each frame is joined with the (constant) one-hot prompt row, projected,
// ReLU'd and projected back.
func recPromptFusion(r *rec, dEnc backend.DevicePtr, promptID int, w *NemotronPromptWeights, seqLen, encoderDim, numPrompts, intermediateSize int) (backend.DevicePtr, error) {
	oneHot := make([]float32, seqLen*numPrompts)
	if promptID >= 0 && promptID < numPrompts {
		for t := 0; t < seqLen; t++ {
			oneHot[t*numPrompts+promptID] = 1.0
		}
	}
	dOneHot, err := r.constF32(oneHot)
	if err != nil {
		return nil, fmt.Errorf("prompt one-hot upload failed: %w", err)
	}
	fusedDim := encoderDim + numPrompts
	dFused, err := r.alloc(int64(seqLen * fusedDim * 4))
	if err != nil {
		return nil, fmt.Errorf("prompt fuse alloc failed: %w", err)
	}
	defer r.free(dFused)
	r.b.Concat(dEnc, dOneHot, dFused, seqLen, encoderDim, numPrompts)

	dMid, err := r.matMul(dFused, w.Kernel0W, seqLen, intermediateSize, fusedDim, false, true)
	if err != nil {
		return nil, fmt.Errorf("prompt kernel0 failed: %w", err)
	}
	r.b.BiasAdd(dMid, w.Kernel0B, dMid, seqLen, intermediateSize)
	r.b.ReLU(dMid, dMid, seqLen*intermediateSize)

	dOut, err := r.matMul(dMid, w.Kernel2W, seqLen, encoderDim, intermediateSize, false, true)
	r.free(dMid)
	if err != nil {
		return nil, fmt.Errorf("prompt kernel2 failed: %w", err)
	}
	r.b.BiasAdd(dOut, w.Kernel2B, dOut, seqLen, encoderDim)
	return dOut, nil
}

// recEncoder records the whole one-shot encoder (all layers and the prompt fusion) for seqLen subsampled frames.
func recEncoder(r *rec, dIn backend.DevicePtr, w *NemotronRNNTWeights, seqLen, dim, numHeads, kernelSize, leftContext, rightContext int, eps float32, promptID, numPrompts, promptIntermediate int) (backend.DevicePtr, error) {
	dPosSlice := nemotronPosEncSlice(w.PosEncPE, seqLen, dim)
	var dMask backend.DevicePtr
	if leftContext > 0 || rightContext > 0 {
		m, err := r.constF32(nemotronChunkMaskValues(seqLen, leftContext, rightContext))
		if err != nil {
			return nil, fmt.Errorf("band mask build failed: %w", err)
		}
		dMask = m
	}
	dCur := dIn
	for i := range w.Layers {
		dNext, err := recEncoderBlock(r, dCur, &w.Layers[i], dPosSlice, dMask, seqLen, dim, numHeads, kernelSize, eps, i)
		if dCur != dIn {
			r.free(dCur)
		}
		if err != nil {
			return nil, fmt.Errorf("encoder layer %d failed: %w", i, err)
		}
		dCur = dNext
	}
	dPrompted, err := recPromptFusion(r, dCur, promptID, &w.Prompt, seqLen, dim, numPrompts, promptIntermediate)
	if dCur != dIn {
		r.free(dCur)
	}
	if err != nil {
		return nil, fmt.Errorf("prompt fusion failed: %w", err)
	}
	return dPrompted, nil
}

// NemotronEncoderForward runs the whole encoder over seqLen subsampled frames as ONE compiled program (cached per seqLen and
// prompt); the result is a fresh [seqLen, dim] buffer owned by the caller.
func NemotronEncoderForward(ctx core.GPUContext, dSubsampled backend.DevicePtr, w *NemotronRNNTWeights, seqLen, dim, numHeads, kernelSize int, leftContext, rightContext int, eps float32, promptID, numPrompts, promptIntermediate int) (backend.DevicePtr, error) {
	c, err := compiled(ctx, w, "encoder", []int{seqLen, dim, numHeads, kernelSize, leftContext, rightContext, promptID}, func(r *rec) (*cprog, error) {
		in, err := r.alloc(int64(seqLen * dim * 4))
		if err != nil {
			return nil, err
		}
		out, err := recEncoder(r, in, w, seqLen, dim, numHeads, kernelSize, leftContext, rightContext, eps, promptID, numPrompts, promptIntermediate)
		if err != nil {
			return nil, err
		}
		return r.finish([]backend.DevicePtr{in}, []backend.DevicePtr{out})
	})
	if err != nil {
		return nil, err
	}
	if err := c.launch(ctx, dSubsampled); err != nil {
		return nil, err
	}
	return c.take(ctx, 0, int64(seqLen*dim*4))
}

// NemotronEncoderForwardCached runs qLen new frames through the cache-aware encoder as ONE compiled program per (qLen, cached
// length): the per-layer key/value caches and conv tails enter as the program's inputs and the updated state is copied back, so
// the programs depend on the weights only and are shared by every session. The frames must continue whole chunks of
// rightContext+1 (StreamChunk feeds whole chunks; only a recording's last call may end inside one), so the chunked_limited mask
// gives every frame the chunk the offline encoder gives it.
func NemotronEncoderForwardCached(ctx core.GPUContext, dNewSubsampled backend.DevicePtr, w *NemotronRNNTWeights, cache *NemotronEncoderCache, qLen, dim, numHeads, kernelSize int, leftContext, rightContext int, eps float32, promptID, numPrompts, promptIntermediate int) (backend.DevicePtr, error) {
	cacheLen := cache.CachedLen
	if cacheLen%(rightContext+1) != 0 {
		return nil, fmt.Errorf("nemotron encoder (cached): %d cached frames do not end on a chunk of %d: feed whole chunks", cacheLen, rightContext+1)
	}
	kLen := cacheLen + qLen
	keep := nemotronKeptCacheLen(leftContext, rightContext, kLen)
	nl := len(w.Layers)
	padFrames := kernelSize - 1

	c, err := compiled(ctx, w, "encoderCached", []int{qLen, cacheLen, dim, numHeads, kernelSize, leftContext, rightContext, promptID}, func(r *rec) (*cprog, error) {
		dPosSlice := nemotronPosEncSliceAsym(w.PosEncPE, kLen, qLen, dim)
		var dMask backend.DevicePtr
		if leftContext > 0 || rightContext > 0 {
			m, err := r.constF32(nemotronChunkMaskValuesAsym(qLen, cacheLen, leftContext, rightContext))
			if err != nil {
				return nil, fmt.Errorf("band mask build failed: %w", err)
			}
			dMask = m
		}
		dIn, err := r.alloc(int64(qLen * dim * 4))
		if err != nil {
			return nil, err
		}
		ins := []backend.DevicePtr{dIn}
		var outs []backend.DevicePtr
		dCur := dIn
		var kvOuts, tailOuts []backend.DevicePtr
		// all input ports first: a port taken later could be a buffer an earlier layer already recycled as a temporary
		ports := make([][3]backend.DevicePtr, len(w.Layers))
		for i := range w.Layers {
			if cacheLen > 0 {
				if ports[i][0], err = r.alloc(int64(cacheLen * dim * 4)); err != nil {
					return nil, err
				}
				if ports[i][1], err = r.alloc(int64(cacheLen * dim * 4)); err != nil {
					return nil, err
				}
				ins = append(ins, ports[i][0], ports[i][1])
			}
			if ports[i][2], err = r.alloc(int64(dim * padFrames * 4)); err != nil {
				return nil, err
			}
			ins = append(ins, ports[i][2])
		}
		for i := range w.Layers {
			dK, dV, dTail := ports[i][0], ports[i][1], ports[i][2]
			dNext, newK, newV, tailOut, err := recEncoderBlockCached(r, dCur, &w.Layers[i], dK, dV, dTail, dPosSlice, dMask, cacheLen, qLen, dim, numHeads, kernelSize, leftContext, rightContext, eps)
			if dCur != dIn {
				r.free(dCur)
			}
			if err != nil {
				return nil, fmt.Errorf("encoder layer %d (cached) failed: %w", i, err)
			}
			dCur = dNext
			if keep > 0 {
				kvOuts = append(kvOuts, newK, newV)
			}
			tailOuts = append(tailOuts, tailOut)
		}
		dPrompted, err := recPromptFusion(r, dCur, promptID, &w.Prompt, qLen, dim, numPrompts, promptIntermediate)
		r.free(dCur)
		if err != nil {
			return nil, fmt.Errorf("prompt fusion (cached) failed: %w", err)
		}
		outs = append(outs, dPrompted)
		outs = append(outs, kvOuts...)
		outs = append(outs, tailOuts...)
		return r.finish(ins, outs)
	})
	if err != nil {
		return nil, err
	}

	ins := []backend.DevicePtr{dNewSubsampled}
	for i := range cache.Layers {
		if cacheLen > 0 {
			ins = append(ins, cache.Layers[i].KCache, cache.Layers[i].VCache)
		}
		ins = append(ins, cache.Layers[i].Conv.Tail)
	}
	if err := c.launch(ctx, ins...); err != nil {
		return nil, err
	}
	dPrompted, err := c.take(ctx, 0, int64(qLen*dim*4))
	if err != nil {
		return nil, err
	}
	// copy the updated state back: new key/value caches are fresh buffers (the old ones are released), conv tails update in place
	port := 1
	for i := 0; i < nl; i++ {
		if keep > 0 {
			nk, err := c.take(ctx, port, int64(keep*dim*4))
			if err != nil {
				return nil, err
			}
			nv, err := c.take(ctx, port+1, int64(keep*dim*4))
			if err != nil {
				return nil, err
			}
			port += 2
			if cache.Layers[i].KCache != nil {
				ctx.FreeBuf(cache.Layers[i].KCache)
			}
			if cache.Layers[i].VCache != nil {
				ctx.FreeBuf(cache.Layers[i].VCache)
			}
			cache.Layers[i].KCache, cache.Layers[i].VCache = nk, nv
		}
	}
	for i := 0; i < nl; i++ {
		if err := c.copyOut(ctx, port, cache.Layers[i].Conv.Tail, 0, int64(dim*padFrames*4)); err != nil {
			return nil, err
		}
		port++
	}
	cache.CachedLen = keep
	return dPrompted, nil
}
