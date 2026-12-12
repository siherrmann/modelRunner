package audio

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNemotronGreedyDecode(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	t.Run("emits one token per non-blank frame and skips blanks", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		frames := []int{1, 2, 5, 3, 4}
		dEnc := oneHotFrames(t, drv, tiny.dims.encoderDim, frames)
		text, err := NemotronGreedyDecode(ctx, dEnc, len(frames), tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Equal(t, "hi xy", text)
	})

	t.Run("all blank frames give empty text", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		dEnc := oneHotFrames(t, drv, tiny.dims.encoderDim, []int{5, 5, 5})
		text, err := NemotronGreedyDecode(ctx, dEnc, 3, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Empty(t, text)
	})

	t.Run("no frames give empty text", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		dEnc := oneHotFrames(t, drv, tiny.dims.encoderDim, []int{1})
		text, err := NemotronGreedyDecode(ctx, dEnc, 0, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Empty(t, text)
	})

	t.Run("maxSymbolsPerStep bounds the emissions on one frame", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 3)
		dEnc := oneHotFrames(t, drv, tiny.dims.encoderDim, []int{1})
		text, err := NemotronGreedyDecode(ctx, dEnc, 1, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Equal(t, "hhh", text)
	})

	t.Run("an out-of-range vocab id is dropped by the detokeniser", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		dEnc := oneHotFrames(t, drv, tiny.dims.encoderDim, []int{1, 2})
		text, err := NemotronGreedyDecode(ctx, dEnc, 2, tiny.w, tiny.dims, []string{"<pad>", "h"})
		require.NoError(t, err)
		assert.Equal(t, "h", text)
	})
}

func TestNewNemotronStreamState(t *testing.T) {
	t.Run("starts from the blank token with nothing decoded", func(t *testing.T) {
		s := NewNemotronStreamState(7)
		require.NotNil(t, s)
		assert.Equal(t, 7, s.blankID)
		assert.Equal(t, []int32{7}, s.history)
		assert.Empty(t, s.emitted)
		assert.Zero(t, s.framesDecoded)
		assert.Equal(t, -1, s.cachedLen)
		assert.Nil(t, s.cachedHidden)
		assert.Nil(t, s.encoderCache)
		assert.Nil(t, s.subCache)
	})
}

func TestNewNemotronCacheAwareStreamState(t *testing.T) {
	ctx := newNemotronTestCtx(t)

	t.Run("builds the encoder and subsampling caches", func(t *testing.T) {
		s, err := NewNemotronCacheAwareStreamState(ctx, 5, 3, 8, 5)
		require.NoError(t, err)
		defer s.Close(ctx)
		assert.Equal(t, 5, s.blankID)
		require.NotNil(t, s.encoderCache)
		assert.Len(t, s.encoderCache.Layers, 3)
		assert.NotNil(t, s.subCache)
	})

	t.Run("zero layers is allowed", func(t *testing.T) {
		s, err := NewNemotronCacheAwareStreamState(ctx, 5, 0, 8, 5)
		require.NoError(t, err)
		defer s.Close(ctx)
		assert.Empty(t, s.encoderCache.Layers)
	})
}

func TestNemotronStreamState_Close(t *testing.T) {
	ctx := newNemotronTestCtx(t)

	t.Run("a fresh state closes cleanly", func(t *testing.T) {
		s := NewNemotronStreamState(1)
		assert.NotPanics(t, func() { s.Close(ctx) })
	})

	t.Run("releases the cached hidden state and the pending buffer", func(t *testing.T) {
		tiny := controlledRNNT(t, ctx.Driver, 1)
		s := NewNemotronStreamState(tiny.dims.blankID)
		dEnc := oneHotFrames(t, ctx.Driver, tiny.dims.encoderDim, []int{1})
		_, err := s.DecodeUpTo(ctx, dEnc, 0, 1, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		require.NotNil(t, s.cachedHidden)
		s.pendingEncoded = oneHotFrames(t, ctx.Driver, tiny.dims.encoderDim, []int{1})
		s.Close(ctx)
		assert.Nil(t, s.cachedHidden)
		assert.Nil(t, s.pendingEncoded)
	})

	t.Run("releases the encoder cache and is idempotent", func(t *testing.T) {
		s, err := NewNemotronCacheAwareStreamState(ctx, 5, 2, 8, 5)
		require.NoError(t, err)
		s.Close(ctx)
		assert.Nil(t, s.encoderCache)
		assert.NotPanics(t, func() { s.Close(ctx) })
	})

	t.Run("releases the frames of a pending chunk", func(t *testing.T) {
		s := NewNemotronStreamState(1)
		_, _, err := s.takeWholeChunks(ctx, uploadFloats(t, ctx.Driver, []float32{1, 2}), 1, 4, 2, false)
		require.NoError(t, err)
		require.NotNil(t, s.subPending)
		s.Close(ctx)
		assert.Nil(t, s.subPending)
		assert.Zero(t, s.subPendingLen)
	})
}

func TestNemotronStreamState_DecodeUpTo(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	t.Run("incremental calls return only the new text", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		frames := []int{1, 2, 5, 3, 4}
		dEnc := oneHotFrames(t, drv, tiny.dims.encoderDim, frames)
		s := NewNemotronStreamState(tiny.dims.blankID)
		defer s.Close(ctx)

		first, err := s.DecodeUpTo(ctx, dEnc, 0, 2, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Equal(t, "hi", first)
		assert.Equal(t, 2, s.framesDecoded)

		second, err := s.DecodeUpTo(ctx, dEnc, 0, len(frames), tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Equal(t, " xy", second)
		assert.Equal(t, len(frames), s.framesDecoded)
		assert.Equal(t, []int{1, 2, 3, 4}, s.emitted)
	})

	t.Run("a window that starts later is addressed in global frame numbers", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		dWindow := oneHotFrames(t, drv, tiny.dims.encoderDim, []int{3, 4})
		s := NewNemotronStreamState(tiny.dims.blankID)
		defer s.Close(ctx)
		s.framesDecoded = 2
		text, err := s.DecodeUpTo(ctx, dWindow, 2, 2, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Equal(t, "xy", text)
		assert.Equal(t, 4, s.framesDecoded)
	})

	t.Run("a window that starts past the decoded frames is rejected", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		dEnc := oneHotFrames(t, drv, tiny.dims.encoderDim, []int{1})
		s := NewNemotronStreamState(tiny.dims.blankID)
		defer s.Close(ctx)
		_, err := s.DecodeUpTo(ctx, dEnc, 5, 1, tiny.w, tiny.dims, decodeTestVocab())
		assert.ErrorContains(t, err, "past already-decoded frame")
	})

	t.Run("no new frames returns an empty delta", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		dEnc := oneHotFrames(t, drv, tiny.dims.encoderDim, []int{1})
		s := NewNemotronStreamState(tiny.dims.blankID)
		defer s.Close(ctx)
		_, err := s.DecodeUpTo(ctx, dEnc, 0, 1, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		again, err := s.DecodeUpTo(ctx, dEnc, 0, 1, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Empty(t, again)
	})

	t.Run("the predictor hidden state is reused while the history is unchanged", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		dEnc := oneHotFrames(t, drv, tiny.dims.encoderDim, []int{5, 5, 5})
		s := NewNemotronStreamState(tiny.dims.blankID)
		defer s.Close(ctx)
		_, err := s.DecodeUpTo(ctx, dEnc, 0, 3, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Equal(t, 1, s.cachedLen)
		assert.Len(t, s.history, 1)
	})
}

func TestNemotronStreamState_decodePending(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	t.Run("a non-final call withholds the margin frames", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		s := NewNemotronStreamState(tiny.dims.blankID)
		defer s.Close(ctx)
		frames := []int{1, 2, 3, 4}
		dNew := oneHotFrames(t, drv, tiny.dims.encoderDim, frames)

		text, err := s.decodePending(ctx, dNew, len(frames), 2, false, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Equal(t, "hi", text)
		assert.Equal(t, 2, s.pendingLen)
		assert.Equal(t, 2, s.pendingStartFrame)
		assert.Equal(t, 2, s.framesDecoded)
	})

	t.Run("a final call decodes everything that is pending", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		s := NewNemotronStreamState(tiny.dims.blankID)
		defer s.Close(ctx)
		frames := []int{1, 2, 3, 4}
		dNew := oneHotFrames(t, drv, tiny.dims.encoderDim, frames)

		first, err := s.decodePending(ctx, dNew, 4, 2, false, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		rest, err := s.decodePending(ctx, nil, 0, 2, true, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Equal(t, "hi", first)
		assert.Equal(t, " xy", rest)
		assert.Zero(t, s.pendingLen)
		assert.Equal(t, 4, s.framesDecoded)
	})

	t.Run("chunked streaming equals the one-shot decode", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		frames := []int{1, 2, 5, 3, 4, 1, 5, 2}
		oneShot, err := NemotronGreedyDecode(ctx, oneHotFrames(t, drv, tiny.dims.encoderDim, frames), len(frames), tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)

		s := NewNemotronStreamState(tiny.dims.blankID)
		defer s.Close(ctx)
		var streamed string
		for pos := 0; pos < len(frames); pos += 3 {
			end := pos + 3
			if end > len(frames) {
				end = len(frames)
			}
			dNew := oneHotFrames(t, drv, tiny.dims.encoderDim, frames[pos:end])
			part, err := s.decodePending(ctx, dNew, end-pos, 2, end == len(frames), tiny.w, tiny.dims, decodeTestVocab())
			require.NoError(t, err)
			streamed += part
		}
		assert.Equal(t, oneShot, streamed)
	})

	t.Run("a margin larger than the pending buffer decodes nothing yet", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		s := NewNemotronStreamState(tiny.dims.blankID)
		defer s.Close(ctx)
		dNew := oneHotFrames(t, drv, tiny.dims.encoderDim, []int{1, 2})
		text, err := s.decodePending(ctx, dNew, 2, 10, false, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Empty(t, text)
		assert.Equal(t, 2, s.pendingLen)
		assert.Zero(t, s.framesDecoded)
	})

	t.Run("a final call with nothing pending is a no-op", func(t *testing.T) {
		tiny := controlledRNNT(t, drv, 1)
		s := NewNemotronStreamState(tiny.dims.blankID)
		defer s.Close(ctx)
		text, err := s.decodePending(ctx, nil, 0, 4, true, tiny.w, tiny.dims, decodeTestVocab())
		require.NoError(t, err)
		assert.Empty(t, text)
	})
}

func TestNemotronStreamState_takeWholeChunks(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver
	const dim, chunk = 2, 4
	rows := func(from, n int) []float32 {
		v := make([]float32, n*dim)
		for i := range v {
			v[i] = float32(from*dim + i)
		}
		return v
	}

	t.Run("a partial chunk waits and is joined with the next frames", func(t *testing.T) {
		s := NewNemotronStreamState(0)
		defer s.Close(ctx)
		got, n, err := s.takeWholeChunks(ctx, uploadFloats(t, drv, rows(0, 3)), 3, chunk, dim, false)
		require.NoError(t, err)
		assert.Nil(t, got)
		assert.Zero(t, n)
		assert.Equal(t, 3, s.subPendingLen)

		got, n, err = s.takeWholeChunks(ctx, uploadFloats(t, drv, rows(3, 6)), 6, chunk, dim, false)
		require.NoError(t, err)
		defer ctx.FreeBuf(got)
		assert.Equal(t, 8, n)
		assert.Equal(t, rows(0, 8), readTensor(t, drv, got, 8*dim))
		assert.Equal(t, 1, s.subPendingLen)
		assert.Equal(t, rows(8, 1), readTensor(t, drv, s.subPending, dim))
	})

	t.Run("a final call returns the partial chunk", func(t *testing.T) {
		s := NewNemotronStreamState(0)
		defer s.Close(ctx)
		_, _, err := s.takeWholeChunks(ctx, uploadFloats(t, drv, rows(0, 2)), 2, chunk, dim, false)
		require.NoError(t, err)
		got, n, err := s.takeWholeChunks(ctx, nil, 0, chunk, dim, true)
		require.NoError(t, err)
		defer ctx.FreeBuf(got)
		assert.Equal(t, 2, n)
		assert.Equal(t, rows(0, 2), readTensor(t, drv, got, 2*dim))
		assert.Zero(t, s.subPendingLen)
		assert.Nil(t, s.subPending)
	})

	t.Run("nothing pending and nothing new returns nothing", func(t *testing.T) {
		s := NewNemotronStreamState(0)
		defer s.Close(ctx)
		got, n, err := s.takeWholeChunks(ctx, nil, 0, chunk, dim, true)
		require.NoError(t, err)
		assert.Nil(t, got)
		assert.Zero(t, n)
	})
}
