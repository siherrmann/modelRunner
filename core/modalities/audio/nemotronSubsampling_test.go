package audio

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

func Test_nemotronCausalPad2D(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	t.Run("pads a single channel with zeros on the requested sides", func(t *testing.T) {
		dIn := uploadFloats(t, drv, []float32{1, 2, 3, 4})
		out, h, w, err := nemotronCausalPad2D(ctx, dIn, 1, 2, 2, 1, 0, 2, 1)
		require.NoError(t, err)
		assert.Equal(t, 3, h)
		assert.Equal(t, 5, w)
		want := []float32{
			0, 0, 0, 0, 0,
			0, 0, 1, 2, 0,
			0, 0, 3, 4, 0,
		}
		assert.Equal(t, want, readTensor(t, drv, out, 15))
	})

	t.Run("each channel is padded independently", func(t *testing.T) {
		dIn := uploadFloats(t, drv, []float32{1, 2, 3, 4, 5, 6, 7, 8})
		out, h, w, err := nemotronCausalPad2D(ctx, dIn, 2, 2, 2, 0, 1, 1, 0)
		require.NoError(t, err)
		assert.Equal(t, 3, h)
		assert.Equal(t, 3, w)
		want := []float32{
			0, 1, 2,
			0, 3, 4,
			0, 0, 0,
			0, 5, 6,
			0, 7, 8,
			0, 0, 0,
		}
		assert.Equal(t, want, readTensor(t, drv, out, 18))
	})

	t.Run("zero padding copies the input", func(t *testing.T) {
		in := []float32{1, 2, 3, 4, 5, 6}
		out, h, w, err := nemotronCausalPad2D(ctx, uploadFloats(t, drv, in), 1, 2, 3, 0, 0, 0, 0)
		require.NoError(t, err)
		assert.Equal(t, 2, h)
		assert.Equal(t, 3, w)
		assert.Equal(t, in, readTensor(t, drv, out, 6))
	})
}

func Test_causalOutLen(t *testing.T) {
	tests := []struct {
		name                            string
		in, kernel, stride, left, right int
		want                            int
	}{
		{"one stage of the dw_striding stem", 128, 3, 2, 2, 1, 65},
		{"stride one keeps the length with full causal padding", 10, 3, 1, 2, 0, 10},
		{"input equal to the kernel", 3, 3, 1, 0, 0, 1},
		{"single frame with causal padding", 1, 3, 2, 2, 1, 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, causalOutLen(tc.in, tc.kernel, tc.stride, tc.left, tc.right))
		})
	}

	t.Run("three causal dw_striding stages take 128 mel bins to 17", func(t *testing.T) {
		const kernel, stride = 3, 2
		const padLeft, padRight = kernel - 1, stride - 1
		freq := 128
		for i := 0; i < 3; i++ {
			freq = causalOutLen(freq, kernel, stride, padLeft, padRight)
		}
		assert.Equal(t, 17, freq, "must match the real checkpoint's pre_encode.out.weight width (256*17=4352)")
	})
}

func TestNemotronEncoderFrameCount(t *testing.T) {
	tests := []struct {
		name string
		in   int
		want int
	}{
		{"zero", 0, 0},
		{"negative", -5, 0},
		{"one frame", 1, 1},
		{"eight frames", 8, 2},
		{"one hundred frames", 100, 14},
		{"one thousand frames", 1000, 126},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, NemotronEncoderFrameCount(tc.in))
		})
	}

	t.Run("is monotonic non-decreasing", func(t *testing.T) {
		prev := 0
		for n := 0; n < 300; n++ {
			cur := NemotronEncoderFrameCount(n)
			assert.GreaterOrEqual(t, cur, prev, "n=%d", n)
			prev = cur
		}
	})
}

func TestNemotronSubsampling(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	t.Run("output frames follow NemotronEncoderFrameCount and values are finite", func(t *testing.T) {
		const nMels, convChannels, encoderDim = 16, 4, 8
		freq := nMels
		for i := 0; i < 3; i++ {
			freq = causalOutLen(freq, 3, 2, 2, 1)
		}
		w := newNemotronSubsamplingTestWeights(t, drv, nMels, convChannels, encoderDim, freq)
		for _, numFrames := range []int{1, 7, 8, 33, 100} {
			dMel := uploadRand(t, drv, numFrames*nMels, 13)
			out, n, err := NemotronSubsampling(ctx, dMel, w, numFrames, nMels, convChannels, encoderDim)
			require.NoError(t, err)
			assert.Equal(t, NemotronEncoderFrameCount(numFrames), n, "numFrames=%d", numFrames)
			assertFinite(t, drv, out, n*encoderDim)
		}
	})

	t.Run("shape check on the real mel width", func(t *testing.T) {
		const numFrames, nMels, convChannels, encoderDim, freqOut = 40, 128, 8, 16, 17
		w := newNemotronSubsamplingTestWeights(t, drv, nMels, convChannels, encoderDim, freqOut)
		dMel := uploadRand(t, drv, numFrames*nMels, 13)
		out, subLen, err := NemotronSubsampling(ctx, dMel, w, numFrames, nMels, convChannels, encoderDim)
		require.NoError(t, err)
		require.Greater(t, subLen, 0)
		assertFinite(t, drv, out, subLen*encoderDim)
	})

	t.Run("causal: a later mel frame does not alter earlier output frames", func(t *testing.T) {
		const nMels, convChannels, encoderDim, numFrames = 16, 4, 8, 64
		w := newNemotronSubsamplingTestWeights(t, drv, nMels, convChannels, encoderDim, 3)
		mel := readTensor(t, drv, uploadRand(t, drv, numFrames*nMels, 5), numFrames*nMels)
		outA, nA, err := NemotronSubsampling(ctx, uploadFloats(t, drv, mel), w, numFrames, nMels, convChannels, encoderDim)
		require.NoError(t, err)
		a := readTensor(t, drv, outA, nA*encoderDim)

		changed := append([]float32(nil), mel...)
		for m := 0; m < nMels; m++ {
			changed[(numFrames-1)*nMels+m] += 2
		}
		outB, nB, err := NemotronSubsampling(ctx, uploadFloats(t, drv, changed), w, numFrames, nMels, convChannels, encoderDim)
		require.NoError(t, err)
		b := readTensor(t, drv, outB, nB*encoderDim)
		require.Equal(t, nA, nB)
		// The last few output frames can see the perturbed frame; the first
		// half must be identical.
		half := (nA / 2) * encoderDim
		assert.Equal(t, a[:half], b[:half])
	})

	t.Run("fails without a math engine", func(t *testing.T) {
		_, _, err := NemotronSubsampling(core.GPUContext{}, nil, &NemotronSubsamplingWeights{}, 8, 16, 4, 8)
		assert.ErrorContains(t, err, "MathEngine")
	})
}

func TestNewNemotronSubsamplingCache(t *testing.T) {
	t.Run("starts empty", func(t *testing.T) {
		c := NewNemotronSubsamplingCache()
		require.NotNil(t, c)
		assert.Zero(t, c.lookbackFrames)
		assert.Zero(t, c.totalMelFrames)
		assert.Zero(t, c.emittedOutFrames)
	})

	t.Run("each call returns an independent cache", func(t *testing.T) {
		a, b := NewNemotronSubsamplingCache(), NewNemotronSubsamplingCache()
		a.totalMelFrames = 5
		assert.Zero(t, b.totalMelFrames)
	})
}

func TestNemotronSubsamplingCached(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	t.Run("chunked evaluation reproduces the whole-window output exactly", func(t *testing.T) {
		const (
			nMels        = 128
			convChannels = 256
			encoderDim   = 1024
			numFrames    = 320
		)
		freq := nMels
		for i := 0; i < 3; i++ {
			freq = causalOutLen(freq, 3, 2, 2, 1)
		}
		w := newNemotronSubsamplingTestWeights(t, drv, nMels, convChannels, encoderDim, freq)

		mel := randMelFrames(numFrames, nMels, 7)
		flat := make([]float32, numFrames*nMels)
		for i, row := range mel {
			copy(flat[i*nMels:(i+1)*nMels], row)
		}
		dMelWhole, err := backend.AllocSlice(drv, flat)
		require.NoError(t, err)
		wantPtr, wantFrames, err := NemotronSubsampling(ctx, dMelWhole, w, numFrames, nMels, convChannels, encoderDim)
		require.NoError(t, err)
		ctx.FreeBuf(dMelWhole)
		want := make([]float32, wantFrames*encoderDim)
		require.NoError(t, backend.ReadSlice(drv, wantPtr, want))
		ctx.FreeBuf(wantPtr)

		chunk40 := make([]int, 40)
		for i := range chunk40 {
			chunk40[i] = 8
		}

		for _, chunkSizes := range [][]int{
			{numFrames},
			{50, 50, 50, 50, 50, 50, 20},
			chunk40,
			{100, 220},
			{127, 1, 1, 1, 1, 1, 1, 1, 1, 185},
			{47, 50, 50, 50, 50, 50, 23},
		} {
			total := 0
			for _, c := range chunkSizes {
				total += c
			}
			require.Equalf(t, numFrames, total, "chunkSizes %v must partition numFrames exactly", chunkSizes)

			cache := NewNemotronSubsamplingCache()
			var got []float32
			pos := 0
			for i, n := range chunkSizes {
				isFinal := i == len(chunkSizes)-1
				chunk := mel[pos : pos+n]
				outPtr, numNew, err := NemotronSubsamplingCached(ctx, chunk, w, cache, nMels, convChannels, encoderDim, isFinal)
				require.NoError(t, err)
				if numNew > 0 {
					buf := make([]float32, numNew*encoderDim)
					require.NoError(t, backend.ReadSlice(drv, outPtr, buf))
					got = append(got, buf...)
				}
				if outPtr != nil {
					ctx.FreeBuf(outPtr)
				}
				pos += n
			}

			require.Equalf(t, len(want), len(got), "chunking %v: total confirmed output length must match the whole-window call (got %d frames, want %d)", chunkSizes, len(got)/encoderDim, len(want)/encoderDim)
			for i := range want {
				assert.Equalf(t, want[i], got[i], "chunking %v: element %d (frame %d, channel %d) diverged from the whole-window output", chunkSizes, i, i/encoderDim, i%encoderDim)
			}
		}
	})

	t.Run("many repeated lookback trim cycles stay bit-identical", func(t *testing.T) {
		const (
			nMels        = 128
			convChannels = 256
			encoderDim   = 1024
			numFrames    = 4160
		)
		freq := nMels
		for i := 0; i < 3; i++ {
			freq = causalOutLen(freq, 3, 2, 2, 1)
		}
		w := newNemotronSubsamplingTestWeights(t, drv, nMels, convChannels, encoderDim, freq)

		mel := randMelFrames(numFrames, nMels, 13)
		flat := make([]float32, numFrames*nMels)
		for i, row := range mel {
			copy(flat[i*nMels:(i+1)*nMels], row)
		}
		dMelWhole, err := backend.AllocSlice(drv, flat)
		require.NoError(t, err)
		wantPtr, wantFrames, err := NemotronSubsampling(ctx, dMelWhole, w, numFrames, nMels, convChannels, encoderDim)
		require.NoError(t, err)
		ctx.FreeBuf(dMelWhole)
		want := make([]float32, wantFrames*encoderDim)
		require.NoError(t, backend.ReadSlice(drv, wantPtr, want))
		ctx.FreeBuf(wantPtr)

		const chunkSize = 50
		var chunkSizes []int
		for total := 0; total < numFrames; {
			n := chunkSize
			if total+n > numFrames {
				n = numFrames - total
			}
			chunkSizes = append(chunkSizes, n)
			total += n
		}

		cache := NewNemotronSubsamplingCache()
		var got []float32
		pos := 0
		for i, n := range chunkSizes {
			isFinal := i == len(chunkSizes)-1
			chunk := mel[pos : pos+n]
			outPtr, numNew, err := NemotronSubsamplingCached(ctx, chunk, w, cache, nMels, convChannels, encoderDim, isFinal)
			require.NoError(t, err)
			if numNew > 0 {
				buf := make([]float32, numNew*encoderDim)
				require.NoError(t, backend.ReadSlice(drv, outPtr, buf))
				got = append(got, buf...)
			}
			if outPtr != nil {
				ctx.FreeBuf(outPtr)
			}
			pos += n
		}

		require.Equalf(t, len(want), len(got), "total confirmed output length must match the whole-window call (got %d frames, want %d)", len(got)/encoderDim, len(want)/encoderDim)
		mismatches := 0
		var maxDiff float32
		for i := range want {
			d := want[i] - got[i]
			if d < 0 {
				d = -d
			}
			if d > maxDiff {
				maxDiff = d
			}
			if want[i] != got[i] {
				mismatches++
			}
		}
		assert.Zerof(t, mismatches, "cached subsampling diverged over many trim cycles: %d/%d elements differ, maxAbsDiff=%v", mismatches, len(want), maxDiff)
		assert.LessOrEqual(t, cache.lookbackFrames, NEMOTRON_SUBSAMPLING_LOOKBACK_FRAMES, "the lookback must stay bounded")
	})

	t.Run("nothing to do for an empty non-final chunk", func(t *testing.T) {
		w := newNemotronSubsamplingTestWeights(t, drv, 16, 4, 8, 3)
		cache := NewNemotronSubsamplingCache()
		out, n, err := NemotronSubsamplingCached(ctx, nil, w, cache, 16, 4, 8, false)
		require.NoError(t, err)
		assert.Nil(t, out)
		assert.Zero(t, n)
	})

	t.Run("an empty final chunk on a fresh cache yields nothing", func(t *testing.T) {
		w := newNemotronSubsamplingTestWeights(t, drv, 16, 4, 8, 3)
		cache := NewNemotronSubsamplingCache()
		out, n, err := NemotronSubsamplingCached(ctx, nil, w, cache, 16, 4, 8, true)
		require.NoError(t, err)
		assert.Nil(t, out)
		assert.Zero(t, n)
	})

	t.Run("a short non-final chunk withholds the pending frames until the final call", func(t *testing.T) {
		const nMels, convChannels, encoderDim = 16, 4, 8
		w := newNemotronSubsamplingTestWeights(t, drv, nMels, convChannels, encoderDim, 3)
		mel := randMelFrames(24, nMels, 3)
		cache := NewNemotronSubsamplingCache()

		out, n, err := NemotronSubsamplingCached(ctx, mel, w, cache, nMels, convChannels, encoderDim, false)
		require.NoError(t, err)
		assert.Nil(t, out, "no buffer when no frame is complete")
		assert.Equal(t, 0, n, "fewer frames than the pending margin must not be confirmed yet")

		out, n, err = NemotronSubsamplingCached(ctx, nil, w, cache, nMels, convChannels, encoderDim, true)
		require.NoError(t, err)
		require.NotNil(t, out)
		assert.Equal(t, NemotronEncoderFrameCount(24), n)
	})

	t.Run("the lookback tracks the absolute mel frame count", func(t *testing.T) {
		const nMels, convChannels, encoderDim = 16, 4, 8
		w := newNemotronSubsamplingTestWeights(t, drv, nMels, convChannels, encoderDim, 3)
		cache := NewNemotronSubsamplingCache()
		mel := randMelFrames(40, nMels, 9)
		out, _, err := NemotronSubsamplingCached(ctx, mel, w, cache, nMels, convChannels, encoderDim, false)
		require.NoError(t, err)
		if out != nil {
			ctx.FreeBuf(out)
		}
		assert.Equal(t, 40, cache.totalMelFrames)
		assert.Equal(t, 40, cache.lookbackFrames)
	})
}
