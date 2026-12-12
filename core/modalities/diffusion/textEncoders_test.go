package diffusion

import (
	"context"
	"math/rand"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
)

func newTestCLIP(t *testing.T) *CLIPTextEncoder {
	t.Helper()
	clip := NewCLIPTextEncoder(newCPUBase(t), nil)
	require.NotNil(t, clip)
	t.Cleanup(func() { _ = clip.Close() })
	return clip
}

func TestNewCLIPTextEncoder(t *testing.T) {
	t.Run("a CPU base wires the device handles and the SD1.5 spec", func(t *testing.T) {
		clip := newTestCLIP(t)
		assert.NotNil(t, clip.Driver)
		assert.NotNil(t, clip.Engine)
		assert.NotNil(t, clip.BufferPool)
		assert.NotNil(t, clip.Weights)
		assert.NotNil(t, clip.Spec)
		assert.Nil(t, clip.GGUFReader)
	})

	t.Run("a GGUF reader is kept and yields a resolver", func(t *testing.T) {
		reader := parseTinyGGUF(t, map[string][]float32{"a": {1}})
		clip := NewCLIPTextEncoder(newCPUBase(t), reader)
		defer clip.Close()
		assert.Same(t, reader, clip.GGUFReader)
		assert.NotNil(t, clip.Resolver)
	})

	t.Run("a nil base leaves the device handles empty", func(t *testing.T) {
		clip := NewCLIPTextEncoder(nil, nil)
		require.NotNil(t, clip)
		assert.Nil(t, clip.Driver)
		assert.Nil(t, clip.BufferPool)
	})
}

func TestNewCLIPTextEncoderWithProvider(t *testing.T) {
	t.Run("a non-GGUF provider yields a resolver but no GGUF reader", func(t *testing.T) {
		prov := &mockTensorProvider{names: []string{"x"}, tensors: map[string][]float32{"x": {1}}}
		clip := NewCLIPTextEncoderWithProvider(newCPUBase(t), prov)
		require.NotNil(t, clip)
		defer clip.Close()
		assert.NotNil(t, clip.Resolver)
		assert.Nil(t, clip.GGUFReader)
	})

	t.Run("a nil provider has no resolver", func(t *testing.T) {
		clip := NewCLIPTextEncoderWithProvider(newCPUBase(t), nil)
		defer clip.Close()
		assert.Nil(t, clip.Resolver)
	})
}

func TestCLIPTextEncoder_SetVocabularyFiles(t *testing.T) {
	clip := newTestCLIP(t)
	clip.SetVocabularyFiles("vocab.json", "merges.txt")
	assert.Equal(t, "vocab.json", clip.VocabPath)
	assert.Equal(t, "merges.txt", clip.MergesPath)
	clip.SetVocabularyFiles("", "")
	assert.Empty(t, clip.VocabPath)
	assert.Empty(t, clip.MergesPath)
}

func TestCLIPTextEncoder_gpuCtx(t *testing.T) {
	clip := newTestCLIP(t)
	ctx := clip.gpuCtx()
	assert.Equal(t, clip.Driver, ctx.Driver)
	assert.Equal(t, clip.BufferPool, ctx.BufferPool)
	assert.Equal(t, clip.Weights, ctx.Weights)
}

func TestCLIPTextEncoder_FreeBufForTest(t *testing.T) {
	clip := newTestCLIP(t)
	p, err := clip.gpuCtx().AllocBuf(64)
	require.NoError(t, err)
	assert.NotPanics(t, func() { clip.FreeBufForTest(p) })
}

func TestCLIPTextEncoder_initPreResolved(t *testing.T) {
	clip := newTestCLIP(t)

	t.Run("prepares one slot per transformer layer", func(t *testing.T) {
		r := clip.initPreResolved()
		require.NotNil(t, r)
		assert.Len(t, r.LN1W, 12)
		assert.Len(t, r.QW, 12)
		assert.Len(t, r.MLP2B, 12)
	})

	t.Run("the result is cached", func(t *testing.T) {
		assert.Same(t, clip.initPreResolved(), clip.initPreResolved())
	})
}

func TestCLIPTextEncoder_EncodePromptDev(t *testing.T) {
	clip := newTestCLIP(t)

	t.Run("returns a 77x768 embedding buffer", func(t *testing.T) {
		dEmb, err := clip.EncodePromptDev(context.Background(), "a photo of a cat")
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, dEmb)
		defer clip.FreeBufForTest(dEmb)
		vals := devRead(t, clip.Driver, dEmb, 77*768)
		assert.True(t, allFinite(vals))
	})

	t.Run("an empty prompt is accepted", func(t *testing.T) {
		dEmb, err := clip.EncodePromptDev(context.Background(), "")
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		clip.FreeBufForTest(dEmb)
	})

	t.Run("an encoder without a device is rejected", func(t *testing.T) {
		bare := NewCLIPTextEncoder(nil, nil)
		_, err := bare.EncodePromptDev(context.Background(), "x")
		assert.ErrorContains(t, err, "requires")
	})
}

func TestCLIPTextEncoder_EncodeTokensDev(t *testing.T) {
	t.Run("a token list shorter or longer than 77 is padded or truncated", func(t *testing.T) {
		clip := newTestCLIP(t)
		for _, n := range []int{0, 5, 77, 200} {
			dEmb, err := clip.EncodeTokensDev(make([]int, n), "p")
			skipIfNoCompiledPath(t, err)
			require.NoError(t, err)
			require.NotNil(t, dEmb)
			clip.FreeBufForTest(dEmb)
		}
	})

	t.Run("out-of-range token ids are tolerated", func(t *testing.T) {
		clip := newTestCLIP(t)
		dEmb, err := clip.EncodeTokensDev([]int{-5, 49408, 1 << 30}, "p")
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		clip.FreeBufForTest(dEmb)
	})

	t.Run("an encoder without a device or weights is rejected", func(t *testing.T) {
		_, err := NewCLIPTextEncoder(nil, nil).EncodeTokensDev(nil, "p")
		assert.ErrorContains(t, err, "requires")
	})

	t.Run("a full transformer forward over injected weight buffers", func(t *testing.T) {
		clip := newTestCLIP(t)
		r := clip.initPreResolved()
		dBufAttn, err := clip.gpuCtx().AllocBuf(768 * 768 * 4)
		require.NoError(t, err)
		defer clip.gpuCtx().FreeBuf(dBufAttn)
		dBufMLP, err := clip.gpuCtx().AllocBuf(3072 * 768 * 4)
		require.NoError(t, err)
		defer clip.gpuCtx().FreeBuf(dBufMLP)

		for i := 0; i < 12; i++ {
			r.LN1W[i], r.LN1B[i] = dBufAttn, dBufAttn
			r.QW[i], r.KW[i], r.VW[i], r.OutW[i] = dBufAttn, dBufAttn, dBufAttn, dBufAttn
			r.LN2W[i], r.LN2B[i] = dBufAttn, dBufAttn
			r.MLP1W[i], r.MLP2W[i] = dBufMLP, dBufMLP
		}
		r.FinalNormW, r.FinalNormB = dBufAttn, dBufAttn

		dOut, err := clip.EncodeTokensDev(make([]int, 77), "test prompt")
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, dOut)
		clip.FreeBufForTest(dOut)
	})
}

func TestCLIPTextEncoder_EncodePrompt(t *testing.T) {
	clip := newTestCLIP(t)

	t.Run("returns the 77x768 embedding on the host", func(t *testing.T) {
		emb, err := clip.EncodePrompt("a dog running in a field")
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Len(t, emb, 77*768)
		assert.True(t, allFinite(emb))
	})

	t.Run("encoding is deterministic", func(t *testing.T) {
		a, err := clip.EncodePrompt("same prompt")
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		b, err := clip.EncodePrompt("same prompt")
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})

	t.Run("an encoder without a device errors", func(t *testing.T) {
		_, err := NewCLIPTextEncoder(nil, nil).EncodePrompt("x")
		assert.Error(t, err)
	})
}

func TestCLIPTextEncoder_EncodePromptPair(t *testing.T) {
	clip := newTestCLIP(t)

	t.Run("returns distinct conditional and unconditional buffers", func(t *testing.T) {
		dCond, dUncond, err := clip.EncodePromptPair("positive prompt", "negative prompt")
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, dCond)
		require.NotNil(t, dUncond)
		defer clip.FreeBufForTest(dCond)
		defer clip.FreeBufForTest(dUncond)
		assert.NotSame(t, dCond, dUncond)
	})

	t.Run("an empty negative prompt is accepted", func(t *testing.T) {
		dCond, dUncond, err := clip.EncodePromptPair("p", "")
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		clip.FreeBufForTest(dCond)
		clip.FreeBufForTest(dUncond)
	})

	t.Run("a device-less encoder errors without returning buffers", func(t *testing.T) {
		a, b, err := NewCLIPTextEncoder(nil, nil).EncodePromptPair("p", "n")
		assert.Error(t, err)
		assert.Nil(t, a)
		assert.Nil(t, b)
	})
}

func TestCLIPTextEncoder_Close(t *testing.T) {
	t.Run("frees weights and is repeatable", func(t *testing.T) {
		clip := NewCLIPTextEncoder(newCPUBase(t), nil)
		assert.NoError(t, clip.Close())
		assert.NoError(t, clip.Close())
	})

	t.Run("the compiled encoder is released", func(t *testing.T) {
		clip := NewCLIPTextEncoder(newCPUBase(t), nil)
		clip.graphCache.entry = &compiledCLIPGraph{g: ggraph.NewGraph(&ggraph.PlannedExecutor{}, nil)}
		require.NoError(t, clip.Close())
		assert.Nil(t, clip.graphCache.entry)
	})

	t.Run("an encoder without weights closes cleanly", func(t *testing.T) {
		assert.NoError(t, (&CLIPTextEncoder{}).Close())
	})
}

func TestCLIPConfig_withDefaults(t *testing.T) {
	t.Run("the zero value is the SD 1.5 text encoder", func(t *testing.T) {
		got := CLIPConfig{}.withDefaults()
		assert.Equal(t, CLIPConfig{Hidden: 768, Heads: 12, Layers: 12, MLP: 3072, SeqLen: 77}, got)
	})
	t.Run("set fields are kept", func(t *testing.T) {
		got := CLIPConfig{Hidden: 8, Heads: 2, Layers: 3, MLP: 16, SeqLen: 6, ExactGELU: true, Penultimate: true}.withDefaults()
		assert.Equal(t, 8, got.Hidden)
		assert.Equal(t, 6, got.SeqLen)
		assert.True(t, got.ExactGELU)
		assert.True(t, got.Penultimate)
	})
	t.Run("a projection gets the default tensor name", func(t *testing.T) {
		assert.Equal(t, "text_projection.weight", CLIPConfig{ProjDim: 5}.withDefaults().ProjName)
		assert.Equal(t, "custom", CLIPConfig{ProjDim: 5, ProjName: "custom"}.withDefaults().ProjName)
		assert.Empty(t, CLIPConfig{}.withDefaults().ProjName)
	})
}

func TestCLIPTextEncoder_SetPadToken(t *testing.T) {
	clip := newTestCLIP(t)
	clip.tok = nil
	clip.SetPadToken(0)
	require.NotNil(t, clip.padToken)
	assert.Equal(t, 0, *clip.padToken)
	assert.Nil(t, clip.tok, "a cached tokenizer is dropped so the pad token takes effect")
}

func TestCLIPTextEncoder_cfg(t *testing.T) {
	clip := newTestCLIP(t)
	assert.Equal(t, 768, clip.cfg().Hidden)
	clip.Config = CLIPConfig{Hidden: 16, Heads: 2}
	assert.Equal(t, 16, clip.cfg().Hidden)
	assert.Equal(t, 12, clip.cfg().Layers)
}

func TestCLIPTextEncoder_weightName(t *testing.T) {
	clip := newTestCLIP(t)
	t.Run("the default prefix is the SD 1.5 checkpoint layout", func(t *testing.T) {
		assert.Equal(t, "cond_stage_model.transformer.text_model.final_layer_norm", clip.weightName("final_layer_norm"))
	})
	t.Run("a diffusers prefix", func(t *testing.T) {
		clip.Prefix = "text_model"
		assert.Equal(t, "text_model.encoder.layers.3.mlp.fc1", clip.weightName("encoder.layers.3.mlp.fc1"))
	})
}

func TestCLIPTextEncoder_Tokenizer(t *testing.T) {
	t.Run("an explicit vocabulary that does not exist is an error naming it, not a fallback", func(t *testing.T) {
		clip := newTestCLIP(t)
		missing := filepath.Join(t.TempDir(), "nope", "vocab.json")
		clip.SetVocabularyFiles(missing, "")
		tok, err := clip.Tokenizer()
		assert.Nil(t, tok)
		require.Error(t, err)
		assert.ErrorContains(t, err, "CLIP tokenizer")
		assert.ErrorContains(t, err, "nope")
	})
	t.Run("the repository vocabulary is found from the working directory", func(t *testing.T) {
		clip := newTestCLIP(t)
		tok, err := clip.Tokenizer()
		require.NoError(t, err)
		assert.Equal(t, 49406, tok.Tokenize("a")[0])
		again, err := clip.Tokenizer()
		require.NoError(t, err)
		assert.Same(t, tok, again, "the tokenizer is cached")
	})
	t.Run("the pad token is applied", func(t *testing.T) {
		clip := newTestCLIP(t)
		clip.SetPadToken(0)
		tok, err := clip.Tokenizer()
		require.NoError(t, err)
		assert.Equal(t, 0, tok.Tokenize("a")[76])
	})
	t.Run("a missing vocabulary makes EncodePromptDev fail instead of encoding junk", func(t *testing.T) {
		clip := newTestCLIP(t)
		clip.SetVocabularyFiles(filepath.Join(t.TempDir(), "vocab.json"), "")
		dEmb, err := clip.EncodePromptDev(context.Background(), "a lake")
		assert.Nil(t, dEmb)
		assert.ErrorContains(t, err, "CLIP tokenizer")
	})
}

func newTinyCLIPEncoder(t *testing.T, tc *tinyCLIP, cfg CLIPConfig) *CLIPTextEncoder {
	t.Helper()
	clip := NewCLIPTextEncoder(newCPUBase(t), parseTinyGGUF(t, tc.t))
	clip.Prefix = "text_model"
	clip.Config = cfg
	t.Cleanup(func() { _ = clip.Close() })
	return clip
}

func TestCLIPTextEncoder_embedTokens(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	tc := newTinyCLIP(rng, 8, 2, 2, 16, 6, 40, 0)
	clip := newTinyCLIPEncoder(t, tc, CLIPConfig{Hidden: 8, Heads: 2, Layers: 2, MLP: 16, SeqLen: 6})
	t.Run("token plus position embedding", func(t *testing.T) {
		tokens := []int{5, 9, 0, 33, 2, 7}
		d, err := clip.embedTokens(tokens)
		require.NoError(t, err)
		defer clip.FreeBufForTest(d)
		got := devRead(t, clip.Driver, d, 6*8)
		tok, pos := tc.t["text_model.embeddings.token_embedding.weight"], tc.t["text_model.embeddings.position_embedding.weight"]
		for i, id := range tokens {
			for k := 0; k < 8; k++ {
				assert.InDelta(t, tok[id*8+k]+pos[i*8+k], got[i*8+k], 1e-6, "row %d col %d", i, k)
			}
		}
	})
	t.Run("a bare encoder is rejected", func(t *testing.T) {
		_, err := NewCLIPTextEncoder(nil, nil).embedTokens(nil)
		assert.ErrorContains(t, err, "requires")
	})
}

func TestCLIPTextEncoder_EncodeSDXLTokens(t *testing.T) {
	tokens := []int{3, 17, 25, 8, 39, 1}
	cases := []struct {
		name  string
		quick bool
		exact bool
		proj  int
	}{
		{"quick-GELU CLIP ViT-L style, no projection", true, false, 0},
		{"exact-GELU OpenCLIP bigG style with projection", false, true, 5},
	}
	for _, tcse := range cases {
		t.Run(tcse.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(11))
			tc := newTinyCLIP(rng, 8, 2, 3, 16, 6, 40, tcse.proj)
			clip := newTinyCLIPEncoder(t, tc, CLIPConfig{Hidden: 8, Heads: 2, Layers: 3, MLP: 16, SeqLen: 6,
				ExactGELU: tcse.exact, ProjDim: tcse.proj, Penultimate: true})
			const eos = 4
			hidden, pooled, err := clip.EncodeSDXLTokens(tokens, eos)
			skipIfNoCompiledPath(t, err)
			require.NoError(t, err)
			defer clip.FreeBufForTest(hidden)
			pen, _, rows := tc.forward(tokens, tcse.quick)
			assertClose(t, f32s(pen), devRead(t, clip.Driver, hidden, 6*8), "penultimate hidden state")
			if tcse.proj == 0 {
				assert.Nil(t, pooled, "no projection, no pooled output")
				return
			}
			require.NotNil(t, pooled)
			defer clip.FreeBufForTest(pooled)
			assertClose(t, f32s(rows[eos*tcse.proj:(eos+1)*tcse.proj]), devRead(t, clip.Driver, pooled, tcse.proj), "pooled projection at the end token")
		})
	}

	t.Run("an encoder that is not in the penultimate mode is rejected", func(t *testing.T) {
		clip := newTestCLIP(t)
		_, _, err := clip.EncodeSDXLTokens(make([]int, 77), 3)
		assert.ErrorContains(t, err, "Penultimate")
	})
	t.Run("an end position outside the sequence is rejected", func(t *testing.T) {
		clip := newTestCLIP(t)
		clip.Config = CLIPConfig{Penultimate: true}
		_, _, err := clip.EncodeSDXLTokens(make([]int, 77), 77)
		assert.ErrorContains(t, err, "outside")
		_, _, err = clip.EncodeSDXLTokens(make([]int, 77), -1)
		assert.ErrorContains(t, err, "outside")
	})
	t.Run("EncodeTokensDev refuses a penultimate-mode encoder", func(t *testing.T) {
		clip := newTestCLIP(t)
		clip.Config = CLIPConfig{Penultimate: true}
		_, err := clip.EncodeTokensDev(make([]int, 77), "p")
		assert.ErrorContains(t, err, "EncodeSDXLTokens")
	})
	t.Run("a bare encoder is rejected", func(t *testing.T) {
		bare := NewCLIPTextEncoder(nil, nil)
		bare.Config = CLIPConfig{Penultimate: true}
		_, _, err := bare.EncodeSDXLTokens(nil, 1)
		assert.ErrorContains(t, err, "requires")
	})
}

func TestCLIPTextEncoder_Unload(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	tc := newTinyCLIP(rng, 8, 2, 2, 16, 6, 40, 0)
	clip := newTinyCLIPEncoder(t, tc, CLIPConfig{Hidden: 8, Heads: 2, Layers: 2, MLP: 16, SeqLen: 6, Penultimate: true})
	hidden, _, err := clip.EncodeSDXLTokens([]int{1, 2, 3, 4, 5, 6}, 2)
	skipIfNoCompiledPath(t, err)
	require.NoError(t, err)
	clip.FreeBufForTest(hidden)
	require.NotNil(t, clip.resolved)
	require.NotNil(t, clip.graphCache.entry)

	clip.Unload()
	assert.Nil(t, clip.resolved, "the resolved weights are dropped")
	assert.Nil(t, clip.graphCache.entry, "the compiled program is released")

	t.Run("the encoder works again after an unload", func(t *testing.T) {
		hidden2, _, err := clip.EncodeSDXLTokens([]int{1, 2, 3, 4, 5, 6}, 2)
		require.NoError(t, err)
		clip.FreeBufForTest(hidden2)
	})
}
