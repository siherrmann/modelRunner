package audio

import (
	"context"
	"fmt"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

const (
	NEMOTRON_FINALIZATION_MARGIN_FRAMES = 16 // TODO: add info
)

// TODO: add comment
func (r *AudioModelRunner) runRNNT(ctx context.Context, melFeatures [][]float32, language string) (string, error) {
	if r.RNNT == nil {
		return "", fmt.Errorf("nemotron rnnt weights not loaded")
	}
	nMels := len(melFeatures)
	numFrames := len(melFeatures[0])

	gpuCtx := core.GPUContext{
		Driver:  r.Driver,
		Stream:  r.Stream,
		Weights: core.NewWeightManagerWithProvider(&core.BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: r.Driver, Engine: r.Engine}}, nil, nil),
	}

	flatMel := make([]float32, nMels*numFrames)
	for f := 0; f < numFrames; f++ {
		for m := 0; m < nMels; m++ {
			flatMel[f*nMels+m] = melFeatures[m][f]
		}
	}
	dMel, err := backend.AllocSlice(r.Driver, flatMel)
	if err != nil {
		return "", fmt.Errorf("failed to upload mel features: %w", err)
	}
	defer func() { _ = r.Driver.Free(dMel) }()

	spec := r.Spec.Audio
	encoderDim := spec.EncoderDim
	convChannels := 256

	dSub, subLen, err := NemotronSubsampling(gpuCtx, dMel, &r.RNNT.Subsampling, numFrames, nMels, convChannels, encoderDim)
	if err != nil {
		return "", fmt.Errorf("nemotron subsampling failed: %w", err)
	}
	defer func() { _ = r.Driver.Free(dSub) }()

	promptID := spec.DefaultPromptID
	if language != "" && r.PromptDictionary != nil {
		if id, ok := r.PromptDictionary[language]; ok {
			promptID = id
		}
	}

	dEncoded, err := NemotronEncoderForward(gpuCtx, dSub, r.RNNT, subLen, encoderDim, spec.NumHeads, spec.ConvKernelSize, spec.LeftContext, spec.RightContext, 1e-5, promptID, spec.NumPrompts, spec.PromptIntermediateSize)
	if err != nil {
		return "", fmt.Errorf("nemotron encoder failed: %w", err)
	}
	defer func() { _ = r.Driver.Free(dEncoded) }()

	dims := &nemotronRNNTDims{
		encoderDim:        encoderDim,
		predHidden:        spec.PredHidden,
		jointDim:          spec.JointDim,
		vocabSize:         spec.VocabSize,
		blankID:           spec.BlankID,
		maxSymbolsPerStep: spec.MaxSymbolsPerStep,
	}
	if dims.maxSymbolsPerStep <= 0 {
		dims.maxSymbolsPerStep = 10
	}

	text, err := NemotronGreedyDecode(gpuCtx, dEncoded, subLen, r.RNNT, dims, r.Vocab)

	if err != nil {
		return "", fmt.Errorf("nemotron rnnt decode failed: %w", err)
	}
	return text, nil
}

// NemotronFinalizationMarginFrames is how many trailing PENDING encoder
// frames decodePending withholds from decoding on a non-final StreamChunk
// call -- see decodePending's own doc comment for why a frame's decode
// decision isn't provably final the instant RightContext (3) more frames
// exist, even under true caching.
//
// This is a MUCH smaller number than the old windowed-recompute design's
// own 180-frame value, and deliberately so: 180 was tuned against a
// design that re-encoded a whole trailing window from scratch every
// call, where a gain-drift confound in that era's own signal-
// conditioning code (since fixed) made frames near a window's tail
// genuinely less stable than the architecture alone would predict. Under
// true cache-aware incremental encoding, a frame is computed exactly
// once and never recomputed differently later, so its only real
// uncertainty is RightContext's per-layer 3-frame lookahead compounding
// across 24 stacked layers -- a much smaller effect. Empirically
// re-verified (not assumed) via a margin sweep run against this package's
// real checkpoint and a real short recording through the ACTUAL
// StreamChunk/decodePending path, not a bypass: every value from 0 to
// 32 produced byte-identical streamed text, matching the one-shot ground
// truth. 16 is shipped for headroom over that observed floor, not
// because a larger value was ever seen to matter.

// StreamChunk feeds the next log-mel frames of a recording ([frames][NMels],
// e.g. from mediaudio.MelStream) through the cache-aware encoder and returns
// the text that became final. The encoder takes whole chunks of
// RightContext+1 subsampled frames, as NeMo's cache-aware streaming does, so
// every frame sees the same chunk the offline encoder gives it; a partial
// chunk waits for the next call, and isFinal flushes it and the decoder.
func (r *AudioModelRunner) StreamChunk(ctx context.Context, newMelFeatures [][]float32, state *NemotronStreamState, isFinal bool, language string, finalizationMarginFrames int) (string, error) {
	if r.RNNT == nil {
		return "", fmt.Errorf("nemotron rnnt weights not loaded")
	}
	if state.encoderCache == nil || state.subCache == nil {
		return "", fmt.Errorf("nemotron StreamChunk: state was not built via NewNemotronCacheAwareStreamState")
	}

	gpuCtx := core.GPUContext{
		Driver:  r.Driver,
		Stream:  r.Stream,
		Weights: core.NewWeightManagerWithProvider(&core.BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: r.Driver, Engine: r.Engine}}, nil, nil),
	}

	spec := r.Spec.Audio
	encoderDim := spec.EncoderDim
	convChannels := 256
	nMels := spec.NMels

	dNewSub, numSub, err := NemotronSubsamplingCached(gpuCtx, newMelFeatures, &r.RNNT.Subsampling, state.subCache, nMels, convChannels, encoderDim, isFinal)
	if err != nil {
		return "", fmt.Errorf("nemotron subsampling (cached) failed: %w", err)
	}
	if dNewSub != nil {
		defer func() { _ = r.Driver.Free(dNewSub) }()
	}
	dSub, numNewSub, err := state.takeWholeChunks(gpuCtx, dNewSub, numSub, spec.RightContext+1, encoderDim, isFinal)
	if err != nil {
		return "", fmt.Errorf("nemotron chunking failed: %w", err)
	}
	if dSub != nil {
		defer func() { _ = r.Driver.Free(dSub) }()
	}

	promptID := spec.DefaultPromptID
	if language != "" && r.PromptDictionary != nil {
		if id, ok := r.PromptDictionary[language]; ok {
			promptID = id
		}
	}

	dims := &nemotronRNNTDims{
		encoderDim:        encoderDim,
		predHidden:        spec.PredHidden,
		jointDim:          spec.JointDim,
		vocabSize:         spec.VocabSize,
		blankID:           spec.BlankID,
		maxSymbolsPerStep: spec.MaxSymbolsPerStep,
	}
	if dims.maxSymbolsPerStep <= 0 {
		dims.maxSymbolsPerStep = 10
	}

	if numNewSub == 0 {
		if !isFinal {
			return "", nil
		}
		return state.decodePending(gpuCtx, nil, 0, finalizationMarginFrames, true, r.RNNT, dims, r.Vocab)
	}

	dEncoded, err := NemotronEncoderForwardCached(gpuCtx, dSub, r.RNNT, state.encoderCache, numNewSub, encoderDim, spec.NumHeads, spec.ConvKernelSize, spec.LeftContext, spec.RightContext, 1e-5, promptID, spec.NumPrompts, spec.PromptIntermediateSize)
	if err != nil {
		return "", fmt.Errorf("nemotron encoder (cached) failed: %w", err)
	}
	defer func() { _ = r.Driver.Free(dEncoded) }()

	return state.decodePending(gpuCtx, dEncoded, numNewSub, finalizationMarginFrames, isFinal, r.RNNT, dims, r.Vocab)
}
