package audio

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

const (
	NEMOTRON_SUBSAMPLING_LOOKBACK_FRAMES = 128 // TODO: add info
	NEMOTRON_SUBSAMPLING_PENDING_FRAMES  = 4   // TODO: add info
)

// recCausalPad2D records the zero padding of a [channels, h, w] tensor (pads on all four sides) as concatenations with constant
// zero blocks: columns first (per row), then whole rows (per channel).
func recCausalPad2D(r *rec, dIn backend.DevicePtr, channels, h, w, padTop, padBottom, padLeft, padRight int) (backend.DevicePtr, int, int, error) {
	newH := h + padTop + padBottom
	newW := w + padLeft + padRight
	cur, curW := dIn, w
	step := func(outer, innerA, innerB int, a, b backend.DevicePtr) (backend.DevicePtr, error) {
		out, err := r.alloc(int64(outer*(innerA+innerB)) * 4)
		if err != nil {
			return nil, fmt.Errorf("recCausalPad2D alloc failed: %w", err)
		}
		r.b.Concat(a, b, out, outer, innerA, innerB)
		return out, nil
	}
	if padLeft > 0 {
		z, err := r.zeros(channels * h * padLeft)
		if err != nil {
			return nil, 0, 0, err
		}
		if cur, err = step(channels*h, padLeft, curW, z, cur); err != nil {
			return nil, 0, 0, err
		}
		curW += padLeft
	}
	if padRight > 0 {
		z, err := r.zeros(channels * h * padRight)
		if err != nil {
			return nil, 0, 0, err
		}
		if cur, err = step(channels*h, curW, padRight, cur, z); err != nil {
			return nil, 0, 0, err
		}
		curW += padRight
	}
	if padTop > 0 {
		z, err := r.zeros(channels * padTop * newW)
		if err != nil {
			return nil, 0, 0, err
		}
		if cur, err = step(channels, padTop*newW, h*newW, z, cur); err != nil {
			return nil, 0, 0, err
		}
	}
	if padBottom > 0 {
		z, err := r.zeros(channels * padBottom * newW)
		if err != nil {
			return nil, 0, 0, err
		}
		if cur, err = step(channels, (padTop+h)*newW, padBottom*newW, cur, z); err != nil {
			return nil, 0, 0, err
		}
	}
	return cur, newH, newW, nil
}

// TODO: add comment
func causalOutLen(in, kernel, stride, left, right int) int {
	return (in+left+right-kernel)/stride + 1
}

// TODO: add comment
func NemotronEncoderFrameCount(melFrames int) int {
	if melFrames <= 0 {
		return 0
	}
	const kernel, stride = 3, 2
	const padLeft, padRight = kernel - 1, stride - 1
	n := causalOutLen(melFrames, kernel, stride, padLeft, padRight)
	n = causalOutLen(n, kernel, stride, padLeft, padRight)
	n = causalOutLen(n, kernel, stride, padLeft, padRight)
	return n
}

// TODO: add comment
func recSubsampling(r *rec, dMel backend.DevicePtr, w *NemotronSubsamplingWeights, numFrames, nMels, convChannels, encoderDim int) (backend.DevicePtr, int, error) {
	if w == nil {
		return nil, 0, fmt.Errorf("subsampling: stem weights missing")
	}
	for _, req := range []struct {
		name string
		ptr  backend.DevicePtr
	}{
		{"pre_encode.conv.0.weight", w.Conv0W},
		{"pre_encode.conv.2.weight", w.Conv2W},
		{"pre_encode.conv.3.weight", w.Conv3W},
		{"pre_encode.conv.5.weight", w.Conv5W},
		{"pre_encode.conv.6.weight", w.Conv6W},
		{"pre_encode.out.weight", w.OutW},
	} {
		if req.ptr == nil {
			return nil, 0, fmt.Errorf("subsampling: missing %s", req.name)
		}
	}

	const kernel, stride = 3, 2
	const padLeft, padRight = kernel - 1, stride - 1

	dPad0, h0, w0, errPad0 := recCausalPad2D(r, dMel, 1, numFrames, nMels, padLeft, padRight, padLeft, padRight)
	if errPad0 != nil {
		return nil, 0, fmt.Errorf("subsampling stage0 pad failed: %w", errPad0)
	}
	outH0 := causalOutLen(numFrames, kernel, stride, padLeft, padRight)
	outW0 := causalOutLen(nMels, kernel, stride, padLeft, padRight)
	dConv0, errC0 := r.alloc(int64(convChannels * outH0 * outW0 * 4))
	if errC0 != nil {
		r.free(dPad0)
		return nil, 0, fmt.Errorf("subsampling stage0 alloc failed: %w", errC0)
	}
	r.b.Conv2D(w.Conv0W, w.Conv0B, dPad0, dConv0, 1, convChannels, h0, w0, kernel, kernel, stride, stride, 0, 0)
	r.free(dPad0)
	r.b.ReLU(dConv0, dConv0, convChannels*outH0*outW0)

	curH, curW := outH0, outW0
	dCur := dConv0

	stages := []struct {
		dwW, dwB backend.DevicePtr
		pwW, pwB backend.DevicePtr
	}{
		{w.Conv2W, w.Conv2B, w.Conv3W, w.Conv3B},
		{w.Conv5W, w.Conv5B, w.Conv6W, w.Conv6B},
	}

	for _, s := range stages {
		outH := causalOutLen(curH, kernel, stride, padLeft, padRight)
		outW := causalOutLen(curW, kernel, stride, padLeft, padRight)
		dDW, errDW := r.alloc(int64(convChannels * outH * outW * 4))
		if errDW != nil {
			r.free(dCur)
			return nil, 0, fmt.Errorf("subsampling depthwise alloc failed: %w", errDW)
		}
		r.b.DepthwiseConv2D(s.dwW, s.dwB, dCur, dDW, convChannels, curH, curW, kernel, kernel, stride, stride, padLeft, padLeft, outH, outW)
		r.free(dCur)

		dPWIn, errT1 := r.alloc(int64(outH * outW * convChannels * 4))
		if errT1 != nil {
			r.free(dDW)
			return nil, 0, fmt.Errorf("subsampling pointwise transpose-in alloc failed: %w", errT1)
		}
		r.b.Transpose(dDW, dPWIn, []int{convChannels, outH * outW}, []int{1, 0})
		r.free(dDW)

		dPWOut, errPW := r.matMul(dPWIn, s.pwW, outH*outW, convChannels, convChannels, false, true)
		r.free(dPWIn)
		if errPW != nil {
			return nil, 0, fmt.Errorf("subsampling pointwise matmul failed: %w", errPW)
		}
		if s.pwB != nil {
			r.b.BiasAdd(dPWOut, s.pwB, dPWOut, outH*outW, convChannels)
		}
		r.b.ReLU(dPWOut, dPWOut, outH*outW*convChannels)

		dBack, errT2 := r.alloc(int64(convChannels * outH * outW * 4))
		if errT2 != nil {
			r.free(dPWOut)
			return nil, 0, fmt.Errorf("subsampling pointwise transpose-out alloc failed: %w", errT2)
		}
		r.b.Transpose(dPWOut, dBack, []int{outH * outW, convChannels}, []int{1, 0})
		r.free(dPWOut)

		dCur = dBack
		curH, curW = outH, outW
	}

	dPermuted, errPerm := r.alloc(int64(curH * convChannels * curW * 4))
	if errPerm != nil {
		r.free(dCur)
		return nil, 0, fmt.Errorf("subsampling final permute alloc failed: %w", errPerm)
	}
	r.b.Transpose(dCur, dPermuted, []int{convChannels, curH, curW}, []int{1, 0, 2})
	r.free(dCur)

	flatDim := convChannels * curW
	dOut, errOut := r.matMul(dPermuted, w.OutW, curH, encoderDim, flatDim, false, true)
	r.free(dPermuted)
	if errOut != nil {
		return nil, 0, fmt.Errorf("subsampling out projection failed: %w", errOut)
	}
	if w.OutB != nil {
		r.b.BiasAdd(dOut, w.OutB, dOut, curH, encoderDim)
	}

	return dOut, curH, nil
}

// NemotronSubsamplingLookbackFrames is how many trailing raw mel frames
// NemotronSubsamplingCached carries across calls, host-side, instead of
// the zero-padding NemotronSubsampling always assumes at a buffer's
// start. Derived from the three causal (kernel=3,stride=2,padLeft=2)
// stages' compounded backward dependency: encoder frame t depends on raw
// mel input back to position 8t-14 (worked out via the input-range
// recursion range(i)=[2i-2,2i+1) applied three times and composed), so
// 14 frames is the analytically-exact minimum; this is more than double
// that for margin, verified empirically (not just derived) by
// NemotronSubsamplingCached's own bit-exact test.
//
// Small enough that re-running NemotronSubsampling's existing, UNCHANGED
// implementation over lookback+newFrames every call is computationally
// negligible -- unlike the encoder's own 24 self-attention layers at
// dim=1024, there is no real performance reason to build true
// per-stage incremental GPU caching for this lightweight front end.

// NemotronSubsamplingPendingFrames is how many of a non-final call's
// trailing candidate-new OUTPUT frames NemotronSubsamplingCached
// withholds rather than returning immediately. Every stage's causal
// padding also zero-pads ONE frame on the RIGHT at a buffer's true end
// (padRight=stride-1=1 -- see this file's own causalOutLen doc comment);
// during real streaming, a non-final call's buffer end is NOT the
// recording's true end, so treating it as one (the zero-pad assumption)
// would compute those trailing frames wrong if real future audio
// subsequently arrives. Withholding defers them until either more audio
// confirms them or isFinal=true, which matches how NemotronSubsampling's
// OWN zero-padding is already correct for a real recording's true final
// frames. 4 is a generous margin over the derived ~1-3 frames (each
// stage's own padRight=1 affects only its own last output frame, and
// this compounds across 3 stages the same way the LEFT lookback's own
// derivation does, just in the forward direction) -- NOT to be confused
// with the ENCODER's own, much larger, RightContext-compounding-across-
// 24-layers finalization margin (StreamChunk's finalizationMarginFrames
// parameter), a separate concern at the encoder-frame level, not this
// front end's own mel-to-subsampled-frame level.

// NemotronSubsamplingCache is the subsampling front end's persistent
// cross-chunk state: a small, fixed-size trailing raw-mel lookback
// buffer, how many raw mel frames have been fed in total, and how many
// OUTPUT frames have actually been returned to the caller so far.
// Held on the device (W36, plan F12); the recompute window is assembled with device copies.
//
// emittedOutFrames matters because NemotronSubsamplingCached's own
// local recompute buffer (cache.lookback ++ newMel) is NOT the whole
// recording -- its own local frame 0 is wherever the lookback happens to
// start, which shifts call to call. Mapping "how many of THIS call's
// local output frames are both new and reliable" correctly requires
// comparing against the ABSOLUTE count already emitted, not against a
// value derived purely from the lookback's own (call-to-call-constant)
// size -- an earlier version of this cache used the latter and
// silently failed to ever emit most of a recording's frames when fed in
// many small chunks (each chunk's own local "new" count sat below
// NemotronSubsamplingPendingFrames every time, and the shortfall was
// never tracked, so it was never made up later). See
// NemotronSubsamplingCached's own doc comment for the corrected
// absolute-index accounting.
type NemotronSubsamplingCache struct {
	dLookback        backend.DevicePtr // trailing raw mel frames, device [lookbackFrames x nMels] float32 (capacity NemotronSubsamplingLookbackCap frames)
	lookbackFrames   int               // <= NemotronSubsamplingLookbackCap
	totalMelFrames   int
	emittedOutFrames int
}

// NemotronSubsamplingLookbackCap is the capacity (frames) of the device lookback buffer: the lookback length plus the up to
// subsamplingFactor-1 frames the keep-from alignment may add.
const NemotronSubsamplingLookbackCap = NEMOTRON_SUBSAMPLING_LOOKBACK_FRAMES + 8

// Close frees the device lookback buffer (nil safe, idempotent).
func (c *NemotronSubsamplingCache) Close(ctx core.GPUContext) {
	if c == nil || c.dLookback == nil {
		return
	}
	ctx.FreeBuf(c.dLookback)
	c.dLookback, c.lookbackFrames = nil, 0
}

// TODO: add comment
func NewNemotronSubsamplingCache() *NemotronSubsamplingCache {
	return &NemotronSubsamplingCache{}
}

// NemotronSubsamplingCached runs the subsampling stem over the next mel frames of a stream ([frames][nMels]) and returns the
// output frames that became final ([n, encoderDim], nil when n is 0): it recomputes over a lookback of earlier mel frames so
// every output frame sees the context the one-shot stem gives it, and withholds the last frames until more mel or isFinal.
func NemotronSubsamplingCached(ctx core.GPUContext, newMel [][]float32, w *NemotronSubsamplingWeights, cache *NemotronSubsamplingCache, nMels, convChannels, encoderDim int, isFinal bool) (backend.DevicePtr, int, error) {
	if len(newMel) == 0 && !isFinal {
		return nil, 0, nil
	}

	total := cache.lookbackFrames + len(newMel)
	if total == 0 {
		return nil, 0, nil
	}

	// The recompute window cache.lookback ++ newMel lives on the device: the lookback is copied device to device, only the new frames
	// come from the host (the mel front end is the producer).
	dMel, err := ctx.AllocBuf(int64(total * nMels * 4))
	if err != nil {
		return nil, 0, fmt.Errorf("NemotronSubsamplingCached: alloc failed: %w", err)
	}
	defer ctx.FreeBuf(dMel)
	if cache.lookbackFrames > 0 {
		if err := ctx.Driver.MemcpyD2D(dMel, 0, cache.dLookback, 0, int64(cache.lookbackFrames*nMels)*4); err != nil {
			return nil, 0, fmt.Errorf("NemotronSubsamplingCached: lookback copy failed: %w", err)
		}
	}
	if len(newMel) > 0 {
		flatNew := make([]float32, len(newMel)*nMels)
		for i, frame := range newMel {
			copy(flatNew[i*nMels:(i+1)*nMels], frame)
		}
		dNew, err := backend.AllocSlice(ctx.Driver, flatNew)
		if err != nil {
			return nil, 0, fmt.Errorf("NemotronSubsamplingCached: upload failed: %w", err)
		}
		defer ctx.FreeBuf(dNew)
		if err := ctx.Driver.MemcpyD2D(dMel, int64(cache.lookbackFrames*nMels)*4, dNew, 0, int64(len(flatNew))*4); err != nil {
			return nil, 0, fmt.Errorf("NemotronSubsamplingCached: new frames copy failed: %w", err)
		}
	}

	dOut, combinedOutFrames, err := NemotronSubsampling(ctx, dMel, w, total, nMels, convChannels, encoderDim)
	if err != nil {
		return nil, 0, fmt.Errorf("NemotronSubsamplingCached: subsampling failed: %w", err)
	}
	defer ctx.FreeBuf(dOut)

	newTotalMelFrames := cache.totalMelFrames + len(newMel)
	absoluteMaxOutFrames := NemotronEncoderFrameCount(newTotalMelFrames)
	reliableAbsoluteOutFrames := absoluteMaxOutFrames
	if !isFinal {
		reliableAbsoluteOutFrames -= NEMOTRON_SUBSAMPLING_PENDING_FRAMES
		if reliableAbsoluteOutFrames < cache.emittedOutFrames {
			reliableAbsoluteOutFrames = cache.emittedOutFrames
		}
	}
	numNewOut := reliableAbsoluteOutFrames - cache.emittedOutFrames
	if numNewOut < 0 {
		numNewOut = 0
	}

	localStart := combinedOutFrames - (absoluteMaxOutFrames - cache.emittedOutFrames)
	if localStart < 0 {
		return nil, 0, fmt.Errorf("NemotronSubsamplingCached: lookback insufficient (localStart=%d) -- increase NemotronSubsamplingLookbackFrames", localStart)
	}

	// A call that completes no new output frame returns no buffer: a device allocation of zero bytes is an error on Metal.
	var result backend.DevicePtr
	if numNewOut > 0 {
		result, err = ctx.AllocBuf(int64(numNewOut * encoderDim * 4))
		if err != nil {
			return nil, 0, fmt.Errorf("NemotronSubsamplingCached: result alloc failed: %w", err)
		}
		rowBytes := int64(encoderDim * 4)
		if err := ctx.Driver.MemcpyD2D(result, 0, dOut, int64(localStart*encoderDim)*4, rowBytes*int64(numNewOut)); err != nil {
			ctx.FreeBuf(result)
			return nil, 0, fmt.Errorf("NemotronSubsamplingCached: result copy failed: %w", err)
		}
	}

	const subsamplingFactor = 8
	lookbackLen := NEMOTRON_SUBSAMPLING_LOOKBACK_FRAMES
	if lookbackLen > total {
		lookbackLen = total
	} else if keepFrom := newTotalMelFrames - lookbackLen; keepFrom%subsamplingFactor != 0 {
		keepFrom -= keepFrom % subsamplingFactor
		lookbackLen = newTotalMelFrames - keepFrom
		if lookbackLen > total {
			lookbackLen = total
		}
	}
	if cache.dLookback == nil {
		cache.dLookback, err = ctx.AllocBuf(int64(NemotronSubsamplingLookbackCap * nMels * 4))
		if err != nil {
			return nil, 0, fmt.Errorf("NemotronSubsamplingCached: lookback alloc failed: %w", err)
		}
	}
	if err := ctx.Driver.MemcpyD2D(cache.dLookback, 0, dMel, int64((total-lookbackLen)*nMels)*4, int64(lookbackLen*nMels)*4); err != nil {
		return nil, 0, fmt.Errorf("NemotronSubsamplingCached: lookback update failed: %w", err)
	}
	cache.lookbackFrames = lookbackLen
	cache.totalMelFrames = newTotalMelFrames
	cache.emittedOutFrames += numNewOut

	return result, numNewOut, nil
}

// NemotronSubsampling runs the 8x subsampling stem over numFrames mel frames ([numFrames, nMels]) as one compiled program
// (cached per frame count); the result is a fresh [frames, encoderDim] buffer and its frame count.
func NemotronSubsampling(ctx core.GPUContext, dMel backend.DevicePtr, w *NemotronSubsamplingWeights, numFrames, nMels, convChannels, encoderDim int) (backend.DevicePtr, int, error) {
	if w == nil {
		return nil, 0, fmt.Errorf("subsampling: stem weights missing")
	}
	outFrames := NemotronEncoderFrameCount(numFrames)
	c, err := compiled(ctx, w, "subsampling", []int{numFrames, nMels, convChannels, encoderDim}, func(r *rec) (*cprog, error) {
		in, err := r.alloc(int64(numFrames * nMels * 4))
		if err != nil {
			return nil, err
		}
		out, n, err := recSubsampling(r, in, w, numFrames, nMels, convChannels, encoderDim)
		if err != nil {
			return nil, err
		}
		if n != outFrames {
			return nil, fmt.Errorf("subsampling produced %d frames, expected %d", n, outFrames)
		}
		return r.finish([]backend.DevicePtr{in}, []backend.DevicePtr{out})
	})
	if err != nil {
		return nil, 0, err
	}
	if err := c.launch(ctx, dMel); err != nil {
		return nil, 0, err
	}
	out, err := c.take(ctx, 0, int64(outFrames*encoderDim*4))
	return out, outFrames, err
}
