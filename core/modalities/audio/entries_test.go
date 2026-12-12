package audio

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

// Test entries: single blocks compiled and replayed once (production records them inside the cached model programs).

// runOnceMulti compiles build over input ports shaped like ins and replays once; the caller takes the outputs and releases c.
func runOnceMulti(ctx core.GPUContext, ins []backend.DevicePtr, build func(r *rec, in []backend.DevicePtr) ([]backend.DevicePtr, error)) (*cprog, error) {
	r := newRec(ctx)
	if err := r.b.Err(); err != nil {
		return nil, err
	}
	ports := make([]backend.DevicePtr, len(ins))
	for i, p := range ins {
		if p == nil {
			continue
		}
		q, err := r.alloc(p.Size())
		if err != nil {
			r.pool.release()
			return nil, err
		}
		ports[i] = q
	}
	outs, err := build(r, ports)
	if err != nil {
		r.pool.release()
		return nil, err
	}
	c, err := r.finish(ports, outs)
	if err != nil {
		return nil, err
	}
	if err := c.launch(ctx, ins...); err != nil {
		c.release()
		return nil, err
	}
	return c, nil
}

func NemotronRelPositionAttention(ctx core.GPUContext, dQ, dK, dV, dPosProj, dPosBiasU, dPosBiasV, dMask backend.DevicePtr, seqLen, numHeads, headDim int, scale float32) (backend.DevicePtr, error) {
	return runOnce(ctx, []backend.DevicePtr{dQ, dK, dV, dPosProj, dMask}, int64(seqLen*numHeads*headDim*4), func(r *rec, in []backend.DevicePtr) (backend.DevicePtr, error) {
		return recRelPositionAttention(r, in[0], in[1], in[2], in[3], dPosBiasU, dPosBiasV, in[4], seqLen, numHeads, headDim, scale)
	})
}

func NemotronRelPositionAttentionAsym(ctx core.GPUContext, dQ, dK, dV, dPosProj, dPosBiasU, dPosBiasV, dMask backend.DevicePtr, qLen, kLen, numHeads, headDim int, scale float32) (backend.DevicePtr, error) {
	return runOnce(ctx, []backend.DevicePtr{dQ, dK, dV, dPosProj, dMask}, int64(qLen*numHeads*headDim*4), func(r *rec, in []backend.DevicePtr) (backend.DevicePtr, error) {
		return recRelPositionAttentionAsym(r, in[0], in[1], in[2], in[3], dPosBiasU, dPosBiasV, in[4], qLen, kLen, numHeads, headDim, scale)
	})
}

func NemotronConvModule(ctx core.GPUContext, dIn backend.DevicePtr, l *NemotronEncoderLayer, seqLen, dim, kernelSize int, eps float32) (backend.DevicePtr, error) {
	return runOnce(ctx, []backend.DevicePtr{dIn}, int64(seqLen*dim*4), func(r *rec, in []backend.DevicePtr) (backend.DevicePtr, error) {
		return recConvModule(r, in[0], l, seqLen, dim, kernelSize, eps)
	})
}

// NemotronConvModuleCached runs the conv module of one chunk and updates cache.Tail in place.
func NemotronConvModuleCached(ctx core.GPUContext, dIn backend.DevicePtr, l *NemotronEncoderLayer, cache *NemotronConvCache, qLen, dim, kernelSize int, eps float32) (backend.DevicePtr, error) {
	if getMathEngine(ctx) == nil {
		return nil, fmt.Errorf("MathEngine unavailable")
	}
	c, err := runOnceMulti(ctx, []backend.DevicePtr{dIn, cache.Tail}, func(r *rec, in []backend.DevicePtr) ([]backend.DevicePtr, error) {
		o, tail, err := recConvModuleCached(r, in[0], l, in[1], cache.padFrames, qLen, dim, kernelSize)
		return []backend.DevicePtr{o, tail}, err
	})
	if err != nil {
		return nil, err
	}
	defer c.release()
	if err := c.copyOut(ctx, 1, cache.Tail, 0, int64(dim*cache.padFrames*4)); err != nil {
		return nil, err
	}
	return c.take(ctx, 0, int64(qLen*dim*4))
}

func nemotronEncoderBlock(ctx core.GPUContext, dIn backend.DevicePtr, l *NemotronEncoderLayer, dPosSlice, dMask backend.DevicePtr, seqLen, dim, numHeads, kernelSize int, eps float32, layerIdx int) (backend.DevicePtr, error) {
	return runOnce(ctx, []backend.DevicePtr{dIn, dMask}, int64(seqLen*dim*4), func(r *rec, in []backend.DevicePtr) (backend.DevicePtr, error) {
		return recEncoderBlock(r, in[0], l, dPosSlice, in[1], seqLen, dim, numHeads, kernelSize, eps, layerIdx)
	})
}

// nemotronEncoderBlockCached runs one cache-aware layer and replaces the layer cache's key/value/conv state.
func nemotronEncoderBlockCached(ctx core.GPUContext, dIn backend.DevicePtr, l *NemotronEncoderLayer, cache *NemotronLayerCache, dPosSlice, dMask backend.DevicePtr, cacheLen, qLen, dim, numHeads, kernelSize, leftContext, rightContext int, eps float32, layerIdx int) (backend.DevicePtr, error) {
	if getMathEngine(ctx) == nil {
		return nil, fmt.Errorf("MathEngine unavailable")
	}
	ins := []backend.DevicePtr{dIn, cache.Conv.Tail, dMask}
	if cacheLen > 0 {
		ins = append(ins, cache.KCache, cache.VCache)
	}
	c, err := runOnceMulti(ctx, ins, func(r *rec, in []backend.DevicePtr) ([]backend.DevicePtr, error) {
		var dK, dV backend.DevicePtr
		if cacheLen > 0 {
			dK, dV = in[3], in[4]
		}
		f, nk, nv, tail, err := recEncoderBlockCached(r, in[0], l, dK, dV, in[1], dPosSlice, in[2], cacheLen, qLen, dim, numHeads, kernelSize, leftContext, rightContext, eps)
		outs := []backend.DevicePtr{f, tail}
		if nk != nil {
			outs = append(outs, nk, nv)
		}
		return outs, err
	})
	if err != nil {
		return nil, err
	}
	defer c.release()
	keep := nemotronKeptCacheLen(leftContext, rightContext, cacheLen+qLen)
	if err := c.copyOut(ctx, 1, cache.Conv.Tail, 0, int64(dim*cache.Conv.padFrames*4)); err != nil {
		return nil, err
	}
	if keep > 0 {
		nk, err := c.take(ctx, 2, int64(keep*dim*4))
		if err != nil {
			return nil, err
		}
		nv, err := c.take(ctx, 3, int64(keep*dim*4))
		if err != nil {
			return nil, err
		}
		if cache.KCache != nil {
			ctx.FreeBuf(cache.KCache)
		}
		if cache.VCache != nil {
			ctx.FreeBuf(cache.VCache)
		}
		cache.KCache, cache.VCache = nk, nv
	}
	return c.take(ctx, 0, int64(qLen*dim*4))
}

func NemotronPromptFusion(ctx core.GPUContext, dEnc backend.DevicePtr, promptID int, w *NemotronPromptWeights, seqLen, encoderDim, numPrompts, intermediateSize int) (backend.DevicePtr, error) {
	return runOnce(ctx, []backend.DevicePtr{dEnc}, int64(seqLen*encoderDim*4), func(r *rec, in []backend.DevicePtr) (backend.DevicePtr, error) {
		return recPromptFusion(r, in[0], promptID, w, seqLen, encoderDim, numPrompts, intermediateSize)
	})
}

func NemotronJointStep(ctx core.GPUContext, dEncFrame, dPredHidden backend.DevicePtr, w *NemotronJointWeights, encoderDim, predHidden, jointDim, vocabSize int) (backend.DevicePtr, error) {
	return runOnce(ctx, []backend.DevicePtr{dEncFrame, dPredHidden}, int64(vocabSize*4), func(r *rec, in []backend.DevicePtr) (backend.DevicePtr, error) {
		return recJoint(r, in[0], in[1], w, encoderDim, predHidden, jointDim, vocabSize)
	})
}

func nemotronCausalPad2D(ctx core.GPUContext, dIn backend.DevicePtr, channels, h, w, padTop, padBottom, padLeft, padRight int) (backend.DevicePtr, int, int, error) {
	newH, newW := h+padTop+padBottom, w+padLeft+padRight
	out, err := runOnce(ctx, []backend.DevicePtr{dIn}, int64(channels*newH*newW*4), func(r *rec, in []backend.DevicePtr) (backend.DevicePtr, error) {
		o, _, _, err := recCausalPad2D(r, in[0], channels, h, w, padTop, padBottom, padLeft, padRight)
		return o, err
	})
	return out, newH, newW, err
}

func ComputeRelPositionalEmbeddings(ctx core.GPUContext, dPosWeight backend.DevicePtr, seqLen, hiddenDim int) (backend.DevicePtr, error) {
	return runOnce(ctx, nil, int64((2*seqLen-1)*hiddenDim*4), func(r *rec, _ []backend.DevicePtr) (backend.DevicePtr, error) {
		return recRelPositionalEmbeddings(r, dPosWeight, seqLen, hiddenDim)
	})
}

// GPUMatMul runs one matrix product as a compiled program (test entry).
func GPUMatMul(ctx core.GPUContext, dA, dB backend.DevicePtr, m, n, k int, transA, transB bool) (backend.DevicePtr, error) {
	return runOnce(ctx, []backend.DevicePtr{dA}, int64(m*n*4), func(r *rec, in []backend.DevicePtr) (backend.DevicePtr, error) {
		return r.matMul(in[0], dB, m, n, k, transA, transB)
	})
}
