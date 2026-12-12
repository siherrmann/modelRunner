package audio

import (
	"context"
	"io"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/model"
)

const (
	tinyRunnerMels = 16
	tinyConvChans  = 256 // runRNNT and StreamChunk hard-code 256 conv channels
)

// newTinyRNNTRunner builds an AudioModelRunner with a complete but tiny RNNT
// weight set on the CPU backend. The joint network ignores the encoder and
// predictor and always prefers token 1 ("h"), so every encoder frame decodes
// to exactly one "h" (maxSymbolsPerStep=1) and the transcript length equals
// the encoder frame count.
func newTinyRNNTRunner(t *testing.T) (*AudioModelRunner, core.GPUContext) {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Close() })
	drv := g.Driver

	const encoderDim = 16
	freq := tinyRunnerMels
	for i := 0; i < 3; i++ {
		freq = causalOutLen(freq, 3, 2, 2, 1)
	}
	enc := newSmallEncoder(t, drv, 1)
	w := enc.w
	w.Subsampling = *newNemotronSubsamplingTestWeights(t, drv, tinyRunnerMels, tinyConvChans, encoderDim, freq)
	tiny := newTinyRNNT(t, drv)
	w.Predictor = tiny.w.Predictor
	d := tiny.dims
	outB := make([]float32, d.vocabSize)
	outB[1] = 10
	w.Joint = NemotronJointWeights{
		EncW:  uploadFloats(t, drv, make([]float32, d.jointDim*d.encoderDim)),
		PredW: uploadFloats(t, drv, make([]float32, d.jointDim*d.predHidden)),
		OutW:  uploadFloats(t, drv, make([]float32, d.vocabSize*d.jointDim)),
		OutB:  uploadFloats(t, drv, outB),
	}

	spec := model.PresetNemotron35ASRStreaming()
	spec.Audio.NMels = tinyRunnerMels
	spec.Audio.EncoderDim = encoderDim
	spec.Audio.NumHeads = enc.numHeads
	spec.Audio.ConvKernelSize = enc.kernel
	spec.Audio.EncoderLayers = 1
	spec.Audio.LeftContext = enc.leftContext
	spec.Audio.RightContext = enc.rightContext
	spec.Audio.NumPrompts = enc.numPrompts
	spec.Audio.PromptIntermediateSize = enc.promptInter
	spec.Audio.DefaultPromptID = enc.promptID
	spec.Audio.PredHidden = d.predHidden
	spec.Audio.JointDim = d.jointDim
	spec.Audio.VocabSize = d.vocabSize
	spec.Audio.BlankID = d.blankID
	spec.Audio.MaxSymbolsPerStep = 1

	r := &AudioModelRunner{
		Driver: drv, Engine: g.Engine, Spec: spec,
		Vocab:            decodeTestVocab(),
		RNNT:             w,
		PromptDictionary: map[string]int{"fr": 5},
	}
	gctx := core.GPUContext{
		Driver:  drv,
		Weights: core.NewWeightManagerWithProvider(&core.BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: drv, Engine: g.Engine}}, nil, nil),
	}
	return r, gctx
}

// melChannelMajor builds a [nMels][frames] spectrogram.
func melChannelMajor(frames [][]float32) [][]float32 {
	out := make([][]float32, len(frames[0]))
	for m := range out {
		out[m] = make([]float32, len(frames))
		for f := range frames {
			out[m][f] = frames[f][m]
		}
	}
	return out
}

// captureStderr runs fn and returns what it wrote to os.Stderr.
func captureStderr(t *testing.T, fn func()) string {
	t.Helper()
	old := os.Stderr
	r, w, err := os.Pipe()
	require.NoError(t, err)
	os.Stderr = w
	defer func() { os.Stderr = old }()
	fn()
	require.NoError(t, w.Close())
	b, err := io.ReadAll(r)
	require.NoError(t, err)
	return string(b)
}

func TestAudioModelRunner_runRNNT(t *testing.T) {
	t.Run("without loaded weights", func(t *testing.T) {
		r := &AudioModelRunner{Spec: model.PresetNemotron35ASRStreaming()}
		_, err := r.runRNNT(context.Background(), [][]float32{{0.1}}, "")
		assert.ErrorContains(t, err, "rnnt weights not loaded")
	})

	t.Run("one h per encoder frame with the controlled joint", func(t *testing.T) {
		r, _ := newTinyRNNTRunner(t)
		const numFrames = 40
		mel := melChannelMajor(randMelFrames(numFrames, tinyRunnerMels, 3))
		text, err := r.runRNNT(context.Background(), mel, "")
		require.NoError(t, err)
		assert.Equal(t, strings.Repeat("h", NemotronEncoderFrameCount(numFrames)), text)
	})

	t.Run("a known language selects a prompt, an unknown one falls back to the default", func(t *testing.T) {
		r, _ := newTinyRNNTRunner(t)
		mel := melChannelMajor(randMelFrames(24, tinyRunnerMels, 4))
		for _, lang := range []string{"fr", "zz", ""} {
			text, err := r.runRNNT(context.Background(), mel, lang)
			require.NoErrorf(t, err, "language %q", lang)
			assert.NotEmptyf(t, text, "language %q", lang)
		}
	})

	t.Run("the public Run entry point dispatches to the rnnt path", func(t *testing.T) {
		r, _ := newTinyRNNTRunner(t)
		mel := melChannelMajor(randMelFrames(24, tinyRunnerMels, 5))
		viaRun, err := r.Run(context.Background(), mel, "en")
		require.NoError(t, err)
		direct, err := r.runRNNT(context.Background(), mel, "en")
		require.NoError(t, err)
		assert.Equal(t, direct, viaRun)
	})

	t.Run("a stem without weights is reported", func(t *testing.T) {
		r, _ := newTinyRNNTRunner(t)
		r.RNNT.Subsampling = NemotronSubsamplingWeights{}
		mel := melChannelMajor(randMelFrames(24, tinyRunnerMels, 6))
		_, err := r.runRNNT(context.Background(), mel, "")
		assert.Error(t, err)
	})
}

func TestAudioModelRunner_StreamChunk(t *testing.T) {
	ctx := context.Background()

	newState := func(t *testing.T, r *AudioModelRunner, gctx core.GPUContext) *NemotronStreamState {
		t.Helper()
		s, err := NewNemotronCacheAwareStreamState(gctx, r.Spec.Audio.BlankID, len(r.RNNT.Layers), r.Spec.Audio.EncoderDim, r.Spec.Audio.ConvKernelSize)
		require.NoError(t, err)
		t.Cleanup(func() { s.Close(gctx) })
		return s
	}

	t.Run("without loaded weights", func(t *testing.T) {
		r := &AudioModelRunner{Spec: model.PresetNemotron35ASRStreaming()}
		_, err := r.StreamChunk(ctx, nil, NewNemotronStreamState(1), false, "", 0)
		assert.ErrorContains(t, err, "rnnt weights not loaded")
	})

	t.Run("a state not built for cache-aware streaming is rejected", func(t *testing.T) {
		r, _ := newTinyRNNTRunner(t)
		_, err := r.StreamChunk(ctx, nil, NewNemotronStreamState(1), false, "", 0)
		assert.ErrorContains(t, err, "NewNemotronCacheAwareStreamState")
	})

	t.Run("an empty non-final chunk returns nothing", func(t *testing.T) {
		r, gctx := newTinyRNNTRunner(t)
		s := newState(t, r, gctx)
		text, err := r.StreamChunk(ctx, nil, s, false, "", 0)
		require.NoError(t, err)
		assert.Empty(t, text)
	})

	t.Run("an empty final chunk on a fresh stream returns nothing", func(t *testing.T) {
		r, gctx := newTinyRNNTRunner(t)
		s := newState(t, r, gctx)
		text, err := r.StreamChunk(ctx, nil, s, true, "", 0)
		require.NoError(t, err)
		assert.Empty(t, text)
	})

	t.Run("streamed chunks produce as many tokens as the one-shot run", func(t *testing.T) {
		r, gctx := newTinyRNNTRunner(t)
		const numFrames = 72
		frames := randMelFrames(numFrames, tinyRunnerMels, 8)
		oneShot, err := r.Run(ctx, melChannelMajor(frames), "")
		require.NoError(t, err)
		require.Equal(t, NemotronEncoderFrameCount(numFrames), len(oneShot))

		s := newState(t, r, gctx)
		var streamed string
		for pos := 0; pos < numFrames; pos += 24 {
			end := pos + 24
			part, err := r.StreamChunk(ctx, frames[pos:end], s, end == numFrames, "", 2)
			require.NoError(t, err)
			streamed += part
		}
		assert.Equal(t, oneShot, streamed)
	})

	t.Run("a smaller finalisation margin never changes the final transcript", func(t *testing.T) {
		r, gctx := newTinyRNNTRunner(t)
		const numFrames = 48
		frames := randMelFrames(numFrames, tinyRunnerMels, 9)
		var results []string
		for _, margin := range []int{0, 4, NEMOTRON_FINALIZATION_MARGIN_FRAMES} {
			s := newState(t, r, gctx)
			var streamed string
			for pos := 0; pos < numFrames; pos += 16 {
				end := pos + 16
				part, err := r.StreamChunk(ctx, frames[pos:end], s, end == numFrames, "", margin)
				require.NoError(t, err)
				streamed += part
			}
			results = append(results, streamed)
		}
		assert.Equal(t, results[0], results[1])
		assert.Equal(t, results[0], results[2])
	})

}
