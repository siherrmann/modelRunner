package vlm

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/model"
)

// tinyModelSpec maps tinyGemma4Spec onto a model.ModelSpec.
func tinyModelSpec() *model.ModelSpec {
	s := tinyGemma4Spec()
	return &model.ModelSpec{Vision: &model.VisionSpec{
		VisionDim: s.HiddenDim, NumVisionLayers: s.NumLayers, NumHeads: s.NumHeads,
		HeadDim: s.HeadDim, IntermediateSize: s.IntermediateSize, PatchSize: s.PatchSize,
		PoolingKernelSize: s.PoolingKernelSize, RMSNormEps: s.RMSNormEps, RopeTheta: s.RopeTheta,
		LLMHiddenDim: s.LLMHiddenDim, PositionEmbeddingSize: s.PositionEmbeddingSize,
		MaxSoftTokens: s.MaxSoftTokens,
	}}
}

func newTinyGemma4Adapter(t *testing.T, env *cpuEnv) *Gemma4MultimodalAdapter {
	t.Helper()
	a, err := NewGemma4MultimodalAdapter(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4Provider(), tinyModelSpec())
	require.NoError(t, err)
	return a
}

func TestNewGemma4MultimodalAdapter(t *testing.T) {
	env := newCPUEnv(t)
	t.Run("requires a spec", func(t *testing.T) {
		_, err := NewGemma4MultimodalAdapter(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4Provider(), nil)
		assert.ErrorContains(t, err, "spec.Vision is required")
	})
	t.Run("constructor requires a Vision spec", func(t *testing.T) {
		_, err := NewGemma4MultimodalAdapter(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4Provider(), &model.ModelSpec{})
		assert.Error(t, err)
	})
	t.Run("copies spec fields into the encoder", func(t *testing.T) {
		a := newTinyGemma4Adapter(t, env)
		defer a.Close()
		require.NotNil(t, a.Encoder)
		assert.Equal(t, 8, a.Encoder.HiddenDim)
		assert.Equal(t, 6, a.Encoder.LLMHiddenDim)
		assert.Equal(t, 4, a.Encoder.MaxSoftTokens)
	})
	t.Run("real checkpoint metadata", func(t *testing.T) {
		reader := requireGemma4VisionCheckpoint(t)
		adapter, err := NewGemma4MultimodalAdapter(env.G.Driver, env.G.Engine, env.Stream, reader, gemma4TestSpec())
		require.NoError(t, err)
		defer adapter.Close()
		assert.Equal(t, 768, adapter.Encoder.HiddenDim)
		assert.Equal(t, 2560, adapter.Encoder.LLMHiddenDim)
	})
}

func TestNewGemma4MultimodalAdapterWithSpec(t *testing.T) {
	env := newCPUEnv(t)
	t.Run("requires a spec", func(t *testing.T) {
		_, err := NewGemma4MultimodalAdapterWithSpec(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4Provider(), nil)
		assert.ErrorContains(t, err, "spec is required")
	})
	t.Run("wraps encoder load errors", func(t *testing.T) {
		_, err := NewGemma4MultimodalAdapterWithSpec(env.G.Driver, env.G.Engine, env.Stream, &mockTensorProvider{tensors: map[string][]float32{}}, tinyGemma4Spec())
		require.Error(t, err)
		assert.ErrorContains(t, err, "gemma4 multimodal adapter")
	})
	t.Run("builds adapter", func(t *testing.T) {
		a, err := NewGemma4MultimodalAdapterWithSpec(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4Provider(), tinyGemma4Spec())
		require.NoError(t, err)
		defer a.Close()
		assert.NotNil(t, a.Encoder)
	})
	t.Run("synthetic adapter reports vision only", func(t *testing.T) {
		a, err := NewGemma4MultimodalAdapterWithSpec(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4Provider(), tinyGemma4Spec())
		require.NoError(t, err)
		defer a.Close()
		assert.Equal(t, "gemma4", a.Name())
		assert.True(t, a.SupportsVision())
		assert.False(t, a.SupportsAudio())
	})
}

func TestGemma4MultimodalAdapter_Name(t *testing.T) {
	assert.Equal(t, "gemma4", (&Gemma4MultimodalAdapter{}).Name())
}

func TestGemma4MultimodalAdapter_SupportsVision(t *testing.T) {
	assert.True(t, (&Gemma4MultimodalAdapter{}).SupportsVision())
}

func TestGemma4MultimodalAdapter_SupportsAudio(t *testing.T) {
	t.Run("false until the audio tower is attached", func(t *testing.T) {
		assert.False(t, (&Gemma4MultimodalAdapter{}).SupportsAudio())
	})
	t.Run("true once attached", func(t *testing.T) {
		env := newCPUEnv(t)
		a := newTinyGemma4Adapter(t, env)
		defer a.Close()
		spec := tinyGemma4AudioSpec()
		require.NoError(t, a.AttachAudio(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(spec, false), spec))
		assert.True(t, a.SupportsAudio())
	})
}

func TestGemma4MultimodalAdapter_AttachAudio(t *testing.T) {
	env := newCPUEnv(t)
	spec := tinyGemma4AudioSpec()

	t.Run("loads the tower", func(t *testing.T) {
		a := newTinyGemma4Adapter(t, env)
		defer a.Close()
		require.NoError(t, a.AttachAudio(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(spec, false), spec))
		assert.NotNil(t, a.Audio)
	})
	t.Run("a second attach is refused", func(t *testing.T) {
		a := newTinyGemma4Adapter(t, env)
		defer a.Close()
		require.NoError(t, a.AttachAudio(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(spec, false), spec))
		err := a.AttachAudio(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(spec, false), spec)
		assert.ErrorContains(t, err, "already attached")
	})
	t.Run("a broken tower leaves the adapter without audio", func(t *testing.T) {
		a := newTinyGemma4Adapter(t, env)
		defer a.Close()
		err := a.AttachAudio(env.G.Driver, env.G.Engine, env.Stream, &mockTensorProvider{}, spec)
		require.Error(t, err)
		assert.False(t, a.SupportsAudio())
	})
}

func TestGemma4MultimodalAdapter_EncodeVision(t *testing.T) {
	env := newCPUEnv(t)
	ctx := backend.DriverContext{Driver: env.G.Driver, Stream: env.Stream}

	t.Run("errors without an encoder", func(t *testing.T) {
		_, err := (&Gemma4MultimodalAdapter{}).EncodeVision(ctx, image.ImageTensor{})
		assert.ErrorContains(t, err, "not loaded")
	})
	t.Run("encodes a synthetic image into tokens", func(t *testing.T) {
		a := newTinyGemma4Adapter(t, env)
		defer a.Close()
		// 8x8 RGB CHW image -> resized to the soft-token budget
		img := image.ImageTensor{Width: 8, Height: 8, Channels: 3, Data: detVals(3*8*8, 61)}
		for i := range img.Data {
			img.Data[i] += 0.5
		}
		res, err := a.EncodeVision(ctx, img)
		require.NoError(t, err)
		require.NotNil(t, res)
		defer env.G.Driver.Free(res.TokensPtr)
		assert.Equal(t, 8, res.Dim)
		assert.Greater(t, res.NumTokens, 0)
		requireFinite(t, downloadF32(t, env.G.Driver, res.TokensPtr, res.NumTokens*res.Dim))
	})
	t.Run("real gemma4 checkpoint adapter encodes a real image", func(t *testing.T) {
		reader := requireGemma4VisionCheckpoint(t)
		a, err := NewGemma4MultimodalAdapter(env.G.Driver, env.G.Engine, env.Stream, reader, gemma4TestSpec())
		require.NoError(t, err)
		defer a.Close()
		img, err := image.LoadImage("../../../.cache/test_mountain.jpg")
		if err != nil {
			t.Skipf("test image not available: %v", err)
		}
		vRes, err := a.EncodeVision(ctx, *img)
		require.NoError(t, err)
		assert.Equal(t, 768, vRes.Dim)
		assert.Greater(t, vRes.NumTokens, 0)
		env.G.Driver.Free(vRes.TokensPtr)

		_, errA := a.EncodeAudio(ctx, make([]float32, 16000), 16000)
		assert.Error(t, errA)
	})
}

func TestGemma4MultimodalAdapter_EncodeAudio(t *testing.T) {
	t.Run("errors without an audio tower", func(t *testing.T) {
		a := &Gemma4MultimodalAdapter{}
		res, err := a.EncodeAudio(backend.DriverContext{}, make([]float32, 160), 16000)
		assert.Nil(t, res)
		require.Error(t, err)
		assert.ErrorContains(t, err, "audio tower not loaded")
	})
	t.Run("encodes a synthetic clip into raw tower tokens", func(t *testing.T) {
		env := newCPUEnv(t)
		a := newTinyGemma4Adapter(t, env)
		defer a.Close()
		spec := tinyGemma4AudioSpec()
		require.NoError(t, a.AttachAudio(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(spec, false), spec))
		res, err := a.EncodeAudio(backend.DriverContext{Driver: env.G.Driver, Stream: env.Stream}, synthPCM(8000), 16000)
		require.NoError(t, err)
		defer env.G.Driver.Free(res.TokensPtr)
		assert.Equal(t, 13, res.NumTokens)
		assert.Equal(t, spec.OutputDim, res.Dim)
		requireFinite(t, downloadF32(t, env.G.Driver, res.TokensPtr, res.NumTokens*res.Dim))
	})
	t.Run("a clip shorter than one frame is an error", func(t *testing.T) {
		env := newCPUEnv(t)
		a := newTinyGemma4Adapter(t, env)
		defer a.Close()
		spec := tinyGemma4AudioSpec()
		require.NoError(t, a.AttachAudio(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(spec, false), spec))
		_, err := a.EncodeAudio(backend.DriverContext{}, synthPCM(10), 16000)
		assert.ErrorContains(t, err, "too short")
	})
}

func TestGemma4MultimodalAdapter_ProjectToLLM(t *testing.T) {
	env := newCPUEnv(t)
	ctx := backend.DriverContext{Driver: env.G.Driver, Stream: env.Stream}

	t.Run("rejects an unknown modality", func(t *testing.T) {
		_, err := (&Gemma4MultimodalAdapter{}).ProjectToLLM(ctx, nil, 1, "video")
		require.Error(t, err)
		assert.ErrorContains(t, err, "unsupported modality")
	})
	t.Run("audio without a tower is an error", func(t *testing.T) {
		_, err := (&Gemma4MultimodalAdapter{}).ProjectToLLM(ctx, nil, 1, "audio")
		assert.ErrorContains(t, err, "audio tower not loaded")
	})
	t.Run("projects raw audio tokens into the LLM space", func(t *testing.T) {
		a := newTinyGemma4Adapter(t, env)
		defer a.Close()
		spec := tinyGemma4AudioSpec()
		require.NoError(t, a.AttachAudio(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(spec, false), spec))
		raw, err := a.EncodeAudio(ctx, synthPCM(8000), 16000)
		require.NoError(t, err)
		out, err := a.ProjectToLLM(ctx, raw.TokensPtr, raw.NumTokens, "audio")
		require.NoError(t, err)
		defer env.G.Driver.Free(out)
		vals := downloadF32(t, env.G.Driver, out, raw.NumTokens*spec.LLMHiddenDim)
		requireFinite(t, vals)
		assert.NotEqual(t, make([]float32, len(vals)), vals)
	})
	t.Run("errors without an encoder", func(t *testing.T) {
		_, err := (&Gemma4MultimodalAdapter{}).ProjectToLLM(ctx, nil, 1, "vision")
		assert.ErrorContains(t, err, "not loaded")
	})
	t.Run("projects encoded tokens into the LLM space", func(t *testing.T) {
		a := newTinyGemma4Adapter(t, env)
		defer a.Close()
		raw, err := a.EncodeVision(ctx, image.ImageTensor{Width: 8, Height: 8, Channels: 3, Data: detVals(3*8*8, 62)})
		require.NoError(t, err)
		out, err := a.ProjectToLLM(ctx, raw.TokensPtr, raw.NumTokens, "vision")
		require.NoError(t, err)
		defer env.G.Driver.Free(out)
		vals := downloadF32(t, env.G.Driver, out, raw.NumTokens*6)
		requireFinite(t, vals)
	})
	t.Run("real checkpoint end to end on a real image", func(t *testing.T) {
		reader := requireGemma4VisionCheckpoint(t)
		adapter, err := NewGemma4MultimodalAdapter(env.G.Driver, env.G.Engine, env.Stream, reader, gemma4TestSpec())
		require.NoError(t, err)
		defer adapter.Close()
		img, err := image.LoadImage("../../../.cache/test_mountain.jpg")
		if err != nil {
			t.Skipf("test image not available: %v", err)
		}
		raw, err := adapter.EncodeVision(ctx, *img)
		require.NoError(t, err)
		require.Greater(t, raw.NumTokens, 0)
		assert.Equal(t, 768, raw.Dim)

		projected, err := adapter.ProjectToLLM(ctx, raw.TokensPtr, raw.NumTokens, "vision")
		require.NoError(t, err)
		defer env.G.Driver.Free(projected)

		out := make([]float32, raw.NumTokens*2560)
		require.NoError(t, backend.ReadSlice(env.G.Driver, projected, out))
		requireFinite(t, out)
		var maxAbs float32
		for _, v := range out {
			if v > maxAbs {
				maxAbs = v
			} else if -v > maxAbs {
				maxAbs = -v
			}
		}
		assert.Greater(t, maxAbs, float32(0.01), "projected embedding must not be all-zero")
	})
}

func TestGemma4MultimodalAdapter_Close(t *testing.T) {
	env := newCPUEnv(t)
	t.Run("nil adapter", func(t *testing.T) {
		var a *Gemma4MultimodalAdapter
		assert.NotPanics(t, a.Close)
	})
	t.Run("adapter without encoder", func(t *testing.T) {
		assert.NotPanics(t, (&Gemma4MultimodalAdapter{}).Close)
	})
	t.Run("real adapter", func(t *testing.T) {
		a := newTinyGemma4Adapter(t, env)
		assert.NotPanics(t, a.Close)
	})
	t.Run("adapter with an audio tower releases it too", func(t *testing.T) {
		a := newTinyGemma4Adapter(t, env)
		spec := tinyGemma4AudioSpec()
		require.NoError(t, a.AttachAudio(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(spec, false), spec))
		audio := a.Audio
		a.Close()
		assert.Nil(t, audio.owned)
	})
}
