package audio

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// TODO: add comment
func NemotronGreedyDecode(ctx core.GPUContext, dEncoded backend.DevicePtr, seqLen int, w *NemotronRNNTWeights, spec *nemotronRNNTDims, vocab []string) (string, error) {
	s := NewNemotronStreamState(spec.blankID)
	defer s.Close(ctx)
	if _, err := s.DecodeUpTo(ctx, dEncoded, 0, seqLen, w, spec, vocab); err != nil {
		return "", err
	}
	dec := NewSentencePieceDecoder(vocab, spec.blankID)
	return dec.DecodeSubwordTokens(s.emitted), nil
}

// NemotronStreamState is one utterance's running RNNT decode state, kept
// alive ACROSS repeated calls to DecodeUpTo instead of being local to a
// single one-shot decode -- what makes streaming transcription possible
// without changing the decode algorithm itself: history/emitted only ever
// grow, exactly as they would within one call to the original
// NemotronGreedyDecode loop, just now split across multiple encoder
// invocations over a caller-managed (and possibly windowed -- see
// nemotronRunner.go's StreamChunk) audio buffer.
//
// framesDecoded is a GLOBAL frame index (position in the whole utterance
// since streaming began), deliberately independent of whatever bounded
// window of audio any single DecodeUpTo call's dEncoded actually covers --
// see DecodeUpTo's own doc comment for how the two coordinate spaces are
// kept straight.
type NemotronStreamState struct {
	blankID       int
	history       []int32
	emitted       []int
	framesDecoded int // global

	lastText string // last full DecodeSubwordTokens(emitted) result returned to a caller, for diffing

	// pred is the recurrent state of the prediction network; cachedHidden aliases its output (pred owns it) and cachedLen is the
	// history length it belongs to: the network advances by the tokens emitted since, one step each.
	pred         *nemotronPredState
	cachedHidden backend.DevicePtr
	cachedLen    int

	// pendingEncoded/pendingLen/pendingStartFrame are cache-aware
	// streaming's finalization-margin buffer: encoder output already
	// PRODUCED (NemotronEncoderForwardCached never withholds anything
	// itself -- every new frame it returns is fully computed) but not
	// yet trusted enough to decode, because RightContext's per-layer
	// lookahead compounds non-obviously across 24 stacked layers (see
	// StreamChunk's own doc comment) -- a frame's true settle distance
	// isn't provably zero just because caching replaced windowed
	// re-encoding. pendingStartFrame is the GLOBAL frame index
	// pendingEncoded's own local frame 0 corresponds to (the same
	// coordinate DecodeUpTo's windowStartFrame parameter expects).
	// This buffer is small and bounded (at most a session's
	// finalizationMarginFrames worth of encoderDim-wide rows), NOT the
	// large re-encoded window the pre-cache design needed -- see
	// decodePending's own doc comment for the append/decode/trim cycle
	// that maintains it.
	pendingEncoded    backend.DevicePtr
	pendingLen        int
	pendingStartFrame int

	// encoderCache/subCache are nil for a plain decode-only state (e.g.
	// NemotronGreedyDecode's one-shot use, which has no chunking to
	// cache across) and non-nil only for a state built via
	// NewNemotronCacheAwareStreamState, for StreamChunk's real
	// incremental use.
	encoderCache *NemotronEncoderCache
	subCache     *NemotronSubsamplingCache

	// subPending holds the subsampled frames of a chunk that is not complete
	// yet (fewer than a chunk of frames, [subPendingLen, encoderDim]); see
	// takeWholeChunks.
	subPending    backend.DevicePtr
	subPendingLen int
}

// takeWholeChunks joins the pending subsampled frames with the numNew frames
// of dNew and returns the leading whole chunks of chunk frames as a fresh
// buffer the caller frees (nil with zero frames), keeping the rest pending.
// isFinal returns everything: the recording's last chunk may be partial, as
// it is for the offline encoder.
func (s *NemotronStreamState) takeWholeChunks(ctx core.GPUContext, dNew backend.DevicePtr, numNew, chunk, dim int, isFinal bool) (backend.DevicePtr, int, error) {
	total := s.subPendingLen + numNew
	take := total
	if !isFinal {
		take = total / chunk * chunk
	}
	rowBytes := int64(dim * 4)
	joined, err := ctx.AllocBuf(max(int64(total)*rowBytes, 4))
	if err != nil {
		return nil, 0, err
	}
	if s.subPendingLen > 0 {
		if err := ctx.Driver.MemcpyD2D(joined, 0, s.subPending, 0, int64(s.subPendingLen)*rowBytes); err != nil {
			ctx.FreeBuf(joined)
			return nil, 0, err
		}
	}
	if numNew > 0 {
		if err := ctx.Driver.MemcpyD2D(joined, int64(s.subPendingLen)*rowBytes, dNew, 0, int64(numNew)*rowBytes); err != nil {
			ctx.FreeBuf(joined)
			return nil, 0, err
		}
	}
	if s.subPending != nil {
		ctx.FreeBuf(s.subPending)
		s.subPending, s.subPendingLen = nil, 0
	}
	if rest := total - take; rest > 0 {
		pending, err := ctx.AllocBuf(int64(rest) * rowBytes)
		if err != nil {
			ctx.FreeBuf(joined)
			return nil, 0, err
		}
		if err := ctx.Driver.MemcpyD2D(pending, 0, joined, int64(take)*rowBytes, int64(rest)*rowBytes); err != nil {
			ctx.FreeBuf(joined)
			ctx.FreeBuf(pending)
			return nil, 0, err
		}
		s.subPending, s.subPendingLen = pending, rest
	}
	if take == 0 {
		ctx.FreeBuf(joined)
		return nil, 0, nil
	}
	return joined, take, nil
}

// TODO: add comment
func NewNemotronStreamState(blankID int) *NemotronStreamState {
	return &NemotronStreamState{
		blankID:   blankID,
		history:   []int32{intconv.To[int32](blankID)},
		cachedLen: -1,
	}
}

// TODO: add comment
func NewNemotronCacheAwareStreamState(ctx core.GPUContext, blankID, numLayers, dim, kernelSize int) (*NemotronStreamState, error) {
	encCache, err := NewNemotronEncoderCache(ctx, numLayers, dim, kernelSize)
	if err != nil {
		return nil, fmt.Errorf("NewNemotronCacheAwareStreamState: %w", err)
	}
	s := NewNemotronStreamState(blankID)
	s.encoderCache = encCache
	s.subCache = NewNemotronSubsamplingCache()
	return s, nil
}

// TODO: add comment
func (s *NemotronStreamState) Close(ctx core.GPUContext) {
	s.pred.close(ctx)
	s.pred, s.cachedHidden = nil, nil
	if s.pendingEncoded != nil {
		ctx.FreeBuf(s.pendingEncoded)
		s.pendingEncoded = nil
	}
	if s.encoderCache != nil {
		s.encoderCache.Close(ctx)
		s.encoderCache = nil
	}
	if s.subCache != nil {
		s.subCache.Close(ctx)
		s.subCache = nil
	}
	if s.subPending != nil {
		ctx.FreeBuf(s.subPending)
		s.subPending, s.subPendingLen = nil, 0
	}
}

// TODO: add comment
func (s *NemotronStreamState) DecodeUpTo(ctx core.GPUContext, dEncoded backend.DevicePtr, windowStartFrame, availableFrames int, w *NemotronRNNTWeights, spec *nemotronRNNTDims, vocab []string) (string, error) {
	localStart := s.framesDecoded - windowStartFrame
	if localStart < 0 {
		return "", fmt.Errorf("nemotron stream decode: window starts at global frame %d, past already-decoded frame %d", windowStartFrame, s.framesDecoded)
	}

	for t := localStart; t < availableFrames; t++ {
		dFrame := dEncoded.Offset(int64(t*spec.encoderDim)*4, int64(spec.encoderDim*4))
		symbols := 0
		for symbols < spec.maxSymbolsPerStep {
			if s.cachedLen != len(s.history) {
				if s.pred == nil {
					p, err := newNemotronPredState(ctx, spec.predHidden)
					if err != nil {
						return "", err
					}
					s.pred = p
				}
				if err := nemotronPredictorAdvance(ctx, s.pred, s.history, &w.Predictor, spec.predHidden); err != nil {
					return "", err
				}
				s.cachedHidden = s.pred.hidden
				s.cachedLen = len(s.history)
			}
			best, err := nemotronJointArgMax(ctx, dFrame, s.cachedHidden, &w.Joint, spec.encoderDim, spec.predHidden, spec.jointDim, spec.vocabSize)
			if err != nil {
				return "", fmt.Errorf("nemotron decode: joint: %w", err)
			}

			if best == s.blankID {
				break
			}
			s.history = append(s.history, intconv.To[int32](best))
			s.emitted = append(s.emitted, best)
			symbols++
		}
	}
	s.framesDecoded = windowStartFrame + availableFrames

	dec := NewSentencePieceDecoder(vocab, s.blankID)
	full := dec.DecodeSubwordTokens(s.emitted)
	newText := full[len(s.lastText):]
	s.lastText = full
	return newText, nil
}

// TODO: add comment
func (s *NemotronStreamState) decodePending(ctx core.GPUContext, dNewEncoded backend.DevicePtr, numNew int, finalizationMarginFrames int, isFinal bool, w *NemotronRNNTWeights, spec *nemotronRNNTDims, vocab []string) (string, error) {
	if numNew > 0 {
		newLen := s.pendingLen + numNew
		newBuf, err := ctx.AllocBuf(int64(newLen * spec.encoderDim * 4))
		if err != nil {
			return "", fmt.Errorf("decodePending: pending alloc failed: %w", err)
		}
		if s.pendingLen > 0 {
			if err := ctx.Driver.MemcpyD2D(newBuf, 0, s.pendingEncoded, 0, int64(s.pendingLen*spec.encoderDim*4)); err != nil {
				return "", fmt.Errorf("decodePending: pending copy (old) failed: %w", err)
			}
		}
		if err := ctx.Driver.MemcpyD2D(newBuf, int64(s.pendingLen*spec.encoderDim)*4, dNewEncoded, 0, int64(numNew*spec.encoderDim*4)); err != nil {
			return "", fmt.Errorf("decodePending: pending copy (new) failed: %w", err)
		}
		if s.pendingEncoded != nil {
			ctx.FreeBuf(s.pendingEncoded)
		}
		s.pendingEncoded = newBuf
		s.pendingLen = newLen
	}

	reliable := s.pendingLen
	if !isFinal {
		reliable -= finalizationMarginFrames
		if reliable < 0 {
			reliable = 0
		}
	}

	newText, err := s.DecodeUpTo(ctx, s.pendingEncoded, s.pendingStartFrame, reliable, w, spec, vocab)
	if err != nil {
		return "", err
	}

	keep := s.pendingLen - reliable
	if keep != s.pendingLen {
		var newBuf backend.DevicePtr
		if keep > 0 {
			newBuf, err = ctx.AllocBuf(int64(keep * spec.encoderDim * 4))
			if err != nil {
				return "", fmt.Errorf("decodePending: trim alloc failed: %w", err)
			}
			if err := ctx.Driver.MemcpyD2D(newBuf, 0, s.pendingEncoded, int64(reliable*spec.encoderDim)*4, int64(keep*spec.encoderDim*4)); err != nil {
				return "", fmt.Errorf("decodePending: trim copy failed: %w", err)
			}
		}
		if s.pendingEncoded != nil {
			ctx.FreeBuf(s.pendingEncoded)
		}
		s.pendingEncoded = newBuf
		s.pendingStartFrame += reliable
		s.pendingLen = keep
	}

	return newText, nil
}

// nemotronRNNTDims bundles the small set of dimensions NemotronGreedyDecode
// needs, read once from model.AudioSpec by the caller (nemotronRunner.go)
// rather than threading model.ModelSpec itself through this file.
type nemotronRNNTDims struct {
	encoderDim        int
	predHidden        int
	jointDim          int
	vocabSize         int
	blankID           int
	maxSymbolsPerStep int
}
