package vlm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

func constF32(n int, v float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = v
	}
	return out
}

func TestNewIdefics3ProjectorWithProvider(t *testing.T) {
	env := newCPUEnv(t)

	t.Run("defaults match Idefics3", func(t *testing.T) {
		p, err := NewIdefics3ProjectorWithProvider(env.G.Driver, env.G.Engine, env.Stream, env.Pool, nil)
		require.NoError(t, err)
		require.NotNil(t, p)
		assert.Equal(t, 4, p.ScaleFactor)
		assert.Equal(t, 768, p.InDim)
		assert.Equal(t, 576, p.OutDim)
		assert.Nil(t, p.Weights.FCWeight)
		assert.Nil(t, p.Weights.FCBias)
	})
	t.Run("loads weight and bias from the provider", func(t *testing.T) {
		provider := &mockTensorProvider{tensors: map[string][]float32{
			"mm.core.fc.weight": make([]float32, 12288*576),
			"mm.core.fc.bias":   make([]float32, 576),
		}}
		p, err := NewIdefics3ProjectorWithProvider(env.G.Driver, env.G.Engine, env.Stream, env.Pool, provider)
		require.NoError(t, err)
		assert.NotNil(t, p.Weights.FCWeight)
		assert.NotNil(t, p.Weights.FCBias)
		env.G.Driver.Free(p.Weights.FCWeight)
		env.G.Driver.Free(p.Weights.FCBias)
	})
	t.Run("nil driver skips weight loading", func(t *testing.T) {
		provider := &mockTensorProvider{tensors: map[string][]float32{"mm.core.fc.weight": {1}}}
		p, err := NewIdefics3ProjectorWithProvider(nil, env.G.Engine, env.Stream, env.Pool, provider)
		require.NoError(t, err)
		assert.Nil(t, p.Weights.FCWeight)
	})
}

func TestNewIdefics3Projector(t *testing.T) {
	env := newCPUEnv(t)
	t.Run("nil reader yields a projector without weights", func(t *testing.T) {
		var reader *gguf.Reader
		p, err := NewIdefics3Projector(env.G.Driver, env.G.Engine, env.Stream, env.Pool, reader)
		require.NoError(t, err)
		require.NotNil(t, p)
		assert.Nil(t, p.Weights.FCWeight)
	})
	t.Run("keeps the supplied driver engine stream and pool", func(t *testing.T) {
		p, err := NewIdefics3Projector(env.G.Driver, env.G.Engine, env.Stream, env.Pool, nil)
		require.NoError(t, err)
		assert.Equal(t, env.G.Driver, p.Driver)
		assert.Equal(t, env.G.Engine, p.Engine)
		assert.Equal(t, env.Stream, p.Stream)
		assert.Same(t, env.Pool, p.BufferPool)
	})
}

func TestIdefics3MultimodalProjector_loadWeights(t *testing.T) {
	env := newCPUEnv(t)
	d := env.G.Driver
	newProj := func() *Idefics3MultimodalProjector {
		return &Idefics3MultimodalProjector{Driver: d, Engine: env.G.Engine}
	}

	t.Run("prefers mm.model.fc over mm.core.fc over mm.0", func(t *testing.T) {
		p := newProj()
		p.loadWeights(&mockTensorProvider{tensors: map[string][]float32{
			"mm.model.fc.weight": {1, 1}, "mm.core.fc.weight": {2, 2}, "mm.0.weight": {3, 3},
			"mm.model.fc.bias": {4}, "mm.core.fc.bias": {5}, "mm.0.bias": {6},
		}})
		assert.Equal(t, []float32{1, 1}, downloadF32(t, d, p.Weights.FCWeight, 2))
		assert.Equal(t, []float32{4}, downloadF32(t, d, p.Weights.FCBias, 1))
	})
	t.Run("falls back through the alternative names", func(t *testing.T) {
		p := newProj()
		p.loadWeights(&mockTensorProvider{tensors: map[string][]float32{
			"mm.core.fc.weight": {2, 2}, "mm.0.bias": {6},
		}})
		assert.Equal(t, []float32{2, 2}, downloadF32(t, d, p.Weights.FCWeight, 2))
		assert.Equal(t, []float32{6}, downloadF32(t, d, p.Weights.FCBias, 1))
	})
	t.Run("last fallback", func(t *testing.T) {
		p := newProj()
		p.loadWeights(&mockTensorProvider{tensors: map[string][]float32{"mm.0.weight": {3}}})
		assert.Equal(t, []float32{3}, downloadF32(t, d, p.Weights.FCWeight, 1))
		assert.Nil(t, p.Weights.FCBias)
	})
	t.Run("empty and missing tensors leave pointers nil", func(t *testing.T) {
		p := newProj()
		p.loadWeights(&mockTensorProvider{tensors: map[string][]float32{"mm.model.fc.weight": {}}})
		assert.Nil(t, p.Weights.FCWeight)
		assert.Nil(t, p.Weights.FCBias)
	})
}

func TestIdefics3MultimodalProjector_Forward(t *testing.T) {
	env := newCPUEnv(t)
	d := env.G.Driver

	// miniature projector: 2x2 spatial merge, 3 input dims -> 12 merged -> 2 outputs
	newTiny := func(weights, bias []float32) *Idefics3MultimodalProjector {
		p := &Idefics3MultimodalProjector{Driver: d, Engine: env.G.Engine, Stream: env.Stream, BufferPool: env.Pool, ScaleFactor: 2, InDim: 3, OutDim: 2}
		p.Weights.FCWeight = uploadF32(t, d, weights)
		if bias != nil {
			p.Weights.FCBias = uploadF32(t, d, bias)
		}
		return p
	}

	t.Run("invalid arguments", func(t *testing.T) {
		_, err := (&Idefics3MultimodalProjector{}).Forward(core.GPUContext{}, nil, 32, 32)
		assert.Error(t, err)

		p := newTiny(make([]float32, 24), nil)
		_, err = p.Forward(env.Ctx, nil, 4, 4)
		assert.Error(t, err, "nil features")
		_, err = p.Forward(core.GPUContext{}, uploadF32(t, d, make([]float32, 48)), 4, 4)
		assert.Error(t, err, "context without driver")

		noWeights := newTiny(make([]float32, 24), nil)
		noWeights.Weights.FCWeight = nil
		_, err = noWeights.Forward(env.Ctx, uploadF32(t, d, make([]float32, 48)), 4, 4)
		assert.Error(t, err, "missing projection weight")
	})
	t.Run("projects merged constant features exactly", func(t *testing.T) {
		// W[j][k] = j+1 over 12 merged inputs, constant features 0.5, bias [10, 20]
		w := make([]float32, 24)
		for j := 0; j < 2; j++ {
			for k := 0; k < 12; k++ {
				w[j*12+k] = float32(j + 1)
			}
		}
		p := newTiny(w, []float32{10, 20})
		feats := uploadF32(t, d, constF32(4*4*3, 0.5)) // 4x4 grid, 3 dims
		out, err := p.Forward(env.Ctx, feats, 4, 4)
		require.NoError(t, err)
		defer env.Ctx.FreeBuf(out)

		got := downloadF32(t, d, out, 4*2) // 2x2 output tokens
		for tok := 0; tok < 4; tok++ {
			assert.InDelta(t, 12*0.5*1+10, got[tok*2], 1e-4, "token %d out 0", tok)
			assert.InDelta(t, 12*0.5*2+20, got[tok*2+1], 1e-4, "token %d out 1", tok)
		}
	})
	t.Run("distinct features reach distinct tokens", func(t *testing.T) {
		// identity-like weights summing everything per output; token sums must differ
		p := newTiny(constF32(24, 1), nil)
		feats := make([]float32, 4*4*3)
		for i := range feats {
			feats[i] = float32(i)
		}
		out, err := p.Forward(env.Ctx, uploadF32(t, d, feats), 4, 4)
		require.NoError(t, err)
		defer env.Ctx.FreeBuf(out)
		got := downloadF32(t, d, out, 8)
		var total float32
		for tok := 0; tok < 4; tok++ {
			assert.Equal(t, got[tok*2], got[tok*2+1], "both outputs sum the same inputs")
			total += got[tok*2]
		}
		var want float32
		for _, v := range feats {
			want += v
		}
		assert.InDelta(t, want, total, 1e-2, "the merge must neither drop nor duplicate features")
		assert.NotEqual(t, got[0], got[2], "different spatial groups must produce different tokens")
	})
	t.Run("without bias", func(t *testing.T) {
		p := newTiny(constF32(24, 1), nil)
		out, err := p.Forward(env.Ctx, uploadF32(t, d, constF32(48, 1)), 4, 4)
		require.NoError(t, err)
		defer env.Ctx.FreeBuf(out)
		for _, v := range downloadF32(t, d, out, 8) {
			assert.InDelta(t, 12, v, 1e-4)
		}
	})
	t.Run("full size idefics3 geometry", func(t *testing.T) {
		provider := &mockTensorProvider{tensors: map[string][]float32{
			"mm.core.fc.weight": make([]float32, 12288*576),
			"mm.core.fc.bias":   make([]float32, 576),
		}}
		proj, err := NewIdefics3ProjectorWithProvider(d, env.G.Engine, env.Stream, env.Pool, provider)
		require.NoError(t, err)
		defer d.Free(proj.Weights.FCWeight)
		defer d.Free(proj.Weights.FCBias)
		gridH, gridW := 32, 32
		dFeatures := uploadF32(t, d, make([]float32, gridH*gridW*768))
		dTokens, err := proj.Forward(env.Ctx, dFeatures, gridH, gridW)
		require.NoError(t, err)
		require.NotNil(t, dTokens)
		env.Ctx.FreeBuf(dTokens)
	})
	t.Run("engine only context", func(t *testing.T) {
		weights := make([]float32, 12288*576)
		for i := range weights {
			weights[i] = 1
		}
		provider := &mockTensorProvider{tensors: map[string][]float32{"mm.model.fc.weight": weights}}
		proj, err := NewIdefics3ProjectorWithProvider(d, env.G.Engine, nil, env.Pool, provider)
		require.NoError(t, err)
		defer d.Free(proj.Weights.FCWeight)

		dFeat := uploadF32(t, d, constF32(32*32*768, 0.5))
		ctx := core.GPUContext{Driver: d, BufferPool: env.Pool}
		dOut, err := proj.Forward(ctx, dFeat, 32, 32)
		require.NoError(t, err)
		require.NoError(t, d.SynchronizeDevice())
		out := downloadF32(t, d, dOut, 64*576)
		for _, i := range []int{0, 575, 64*576 - 1} {
			assert.InDelta(t, 6144.0, float64(out[i]), 1.0, "projector output[%d]", i)
		}
		ctx.FreeBuf(dOut)
	})
}
