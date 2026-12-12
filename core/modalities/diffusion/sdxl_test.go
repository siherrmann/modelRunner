package diffusion

import (
	"context"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
	"github.com/siherrmann/modelrunner/model"
)

func newTestSDXL(t *testing.T) *SDXLRunner {
	t.Helper()
	runner, err := NewSDXLRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false, nil)
	require.NoError(t, err)
	require.NotNil(t, runner)
	t.Cleanup(func() { _ = runner.Close() })
	return runner
}

func TestNewSDXLRunner(t *testing.T) {
	t.Run("builds both text encoders, the UNet and the VAE on one base", func(t *testing.T) {
		runner := newTestSDXL(t)
		assert.NotNil(t, runner.Base)
		assert.NotNil(t, runner.CLIP1)
		assert.NotNil(t, runner.CLIP2)
		assert.NotSame(t, runner.CLIP1, runner.CLIP2)
		assert.NotNil(t, runner.UNet)
		assert.NotNil(t, runner.VAE)
		assert.NotNil(t, runner.tensorCache)
		assert.Nil(t, runner.GGUFReader)
	})

	t.Run("the reader is handed to the components", func(t *testing.T) {
		reader := parseTinyGGUF(t, map[string][]float32{"a": {1}})
		runner, err := NewSDXLRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false, reader)
		require.NoError(t, err)
		defer runner.Close()
		assert.Same(t, reader, runner.GGUFReader)
		assert.Same(t, reader, runner.UNet.GGUFReader)
	})

	t.Run("an unknown platform is an error", func(t *testing.T) {
		runner, err := NewSDXLRunner(gpuer.Platform(999), core.OFFLOAD_RAM, false, nil)
		assert.Error(t, err)
		assert.Nil(t, runner)
	})
}

func TestSDXLRunner_EncodeDualPrompt(t *testing.T) {
	runner := newTestSDXL(t)

	t.Run("returns a 77 x 2048 context buffer", func(t *testing.T) {
		dEmb, err := runner.EncodeDualPrompt(context.Background(), "a hyperrealistic portrait")
		require.NoError(t, err)
		require.NotNil(t, dEmb)
		defer runner.UNet.FreeBufForTest(dEmb)
		assert.Equal(t, int64(77*2048*4), dEmb.Size())
		assert.True(t, allFinite(devRead(t, runner.Base.Gpuer.Driver, dEmb, 77*2048)))
	})

	t.Run("encoding is deterministic", func(t *testing.T) {
		a, err := runner.EncodeDualPrompt(context.Background(), "same")
		require.NoError(t, err)
		defer runner.UNet.FreeBufForTest(a)
		b, err := runner.EncodeDualPrompt(context.Background(), "same")
		require.NoError(t, err)
		defer runner.UNet.FreeBufForTest(b)
		drv := runner.Base.Gpuer.Driver
		assert.Equal(t, devRead(t, drv, a, 77*2048), devRead(t, drv, b, 77*2048))
	})

	t.Run("each row is the first encoder penultimate row followed by the second", func(t *testing.T) {
		dEmb, err := runner.EncodeDualPrompt(context.Background(), "row check")
		require.NoError(t, err)
		defer runner.UNet.FreeBufForTest(dEmb)
		drv := runner.Base.Gpuer.Driver
		got := devRead(t, drv, dEmb, 77*2048)

		tok, err := runner.CLIP1.Tokenizer()
		require.NoError(t, err)
		tokens := tok.Tokenize("row check")
		d1, pooled1, err := runner.CLIP1.EncodeSDXLTokens(tokens, tok.EndIndex(tokens))
		require.NoError(t, err)
		defer runner.CLIP1.FreeBufForTest(d1)
		assert.Nil(t, pooled1, "the first encoder has no text projection")
		first := devRead(t, drv, d1, 77*768)
		for row := 0; row < 77; row++ {
			assert.Equal(t, first[row*768:(row+1)*768], got[row*2048:row*2048+768], "row %d", row)
		}
	})

	t.Run("a cancelled context is an error", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		dEmb, err := runner.EncodeDualPrompt(ctx, "cancelled")
		assert.Error(t, err)
		assert.Nil(t, dEmb)
	})
}

func Test_copyRowsPadded(t *testing.T) {
	env := newCPUEnv(t)

	t.Run("each source row lands at the start of its wider destination row", func(t *testing.T) {
		src := env.up(t, []float32{1, 2, 3, 4, 5, 6}) // 3 rows x 2
		dst := env.up(t, fill(3*4, 9))                // 3 rows x 4, pre-filled with 9
		require.NoError(t, copyRowsPadded(env.g.Driver, dst, src, 3, 2, 4))
		assert.Equal(t, []float32{1, 2, 9, 9, 3, 4, 9, 9, 5, 6, 9, 9}, env.down(t, dst, 12))
	})

	t.Run("a source wider than the destination is an error", func(t *testing.T) {
		src := env.up(t, fill(8, 1))
		dst := env.up(t, fill(4, 0))
		assert.Error(t, copyRowsPadded(env.g.Driver, dst, src, 2, 4, 2))
	})
}

func TestSDXLRunner_GenerateImageSDXL(t *testing.T) {
	runner := newTestSDXL(t)

	t.Run("returns an RGB tensor of the requested size in [0,1]", func(t *testing.T) {
		img, err := runner.GenerateImageSDXL(context.Background(), "test prompt", 64, 64, 2, 7.5)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, img)
		assert.Equal(t, 64, img.Width)
		assert.Equal(t, 64, img.Height)
		assert.Equal(t, 3, img.Channels)
		require.Len(t, img.Data, 3*64*64)
		assert.True(t, inUnit(img.Data))
	})

	t.Run("a cancelled context is an error", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := runner.GenerateImageSDXL(ctx, "test prompt", 64, 64, 2, 7.5)
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("the UNet is run for the denoising steps", func(t *testing.T) {
		fresh := newTestSDXL(t)
		_, err := fresh.GenerateImageSDXL(context.Background(), "p", 64, 64, 2, 7.5)
		require.NoError(t, err)
		assert.NotEmpty(t, fresh.UNet.graphCache.entries)
	})
}

func TestSDXLRunner_Close(t *testing.T) {
	t.Run("releases the components and is repeatable", func(t *testing.T) {
		runner, err := NewSDXLRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false, nil)
		require.NoError(t, err)
		assert.NoError(t, runner.Close())
		assert.NoError(t, runner.Close())
	})

	t.Run("a nil runner closes cleanly", func(t *testing.T) {
		var runner *SDXLRunner
		assert.NoError(t, runner.Close())
	})

	t.Run("a bare runner closes cleanly", func(t *testing.T) {
		assert.NoError(t, (&SDXLRunner{}).Close())
	})
}

// tinySDXL is an SDXL runner whose two text encoders are tiny transformers with
// random weights (hidden 8 and 12, full 77-token sequence, the real 49408-token
// vocabulary), so the dual-encoder plumbing can be checked against a float64
// reference. The U-Net and the VAE have no weights.
type tinySDXL struct {
	runner   *SDXLRunner
	l, g     *tinyCLIP
	lCfg, gC CLIPConfig
}

const tinyPooledDim, tinyTimeIDDim = 20, 8

func newTinySDXL(t *testing.T) *tinySDXL {
	t.Helper()
	rng := rand.New(rand.NewSource(77))
	ts := &tinySDXL{runner: newTestSDXL(t)}
	ts.l = newTinyCLIP(rng, 8, 2, 3, 16, 77, 49408, 0)
	ts.g = newTinyCLIP(rng, 12, 3, 3, 24, 77, 49408, tinyPooledDim)
	ts.lCfg = CLIPConfig{Hidden: 8, Heads: 2, Layers: 3, MLP: 16, SeqLen: 77, Penultimate: true}
	ts.gC = CLIPConfig{Hidden: 12, Heads: 3, Layers: 3, MLP: 24, SeqLen: 77, ExactGELU: true, ProjDim: tinyPooledDim, Penultimate: true}
	s := ts.runner
	s.CLIP1 = newTinyCLIPEncoder(t, ts.l, ts.lCfg)
	s.CLIP2 = newTinyCLIPEncoder(t, ts.g, ts.gC)
	s.Config.CLIP1, s.Config.CLIP2 = ts.lCfg, ts.gC
	s.Config.CLIP2PadToken = 0
	s.Config.AddTimeEmbedDim = tinyTimeIDDim
	s.Config.UNet = UNetConfig{HeadDim: 64, ContextDim: 20}
	s.applyConfig()
	return ts
}

// reference encodes a prompt in float64: the tokens of both tokenizers (pad 49407 and 0),
// the penultimate states and the projected end-of-text row.
func (ts *tinySDXL) reference(t *testing.T, prompt string) (ctx []float32, pooled []float32) {
	t.Helper()
	tok1, err := ts.runner.CLIP1.Tokenizer()
	require.NoError(t, err)
	tok2, err := ts.runner.CLIP2.Tokenizer()
	require.NoError(t, err)
	t1, t2 := tok1.Tokenize(prompt), tok2.Tokenize(prompt)
	p1, _, _ := ts.l.forward(t1, true)
	p2, _, rows := ts.g.forward(t2, false)
	for r := 0; r < 77; r++ {
		ctx = append(ctx, f32s(p1[r*8:(r+1)*8])...)
		ctx = append(ctx, f32s(p2[r*12:(r+1)*12])...)
	}
	eos := tok2.EndIndex(t2)
	return ctx, f32s(rows[eos*tinyPooledDim : (eos+1)*tinyPooledDim])
}

func TestSDXLRunner_applyConfig(t *testing.T) {
	s := newTestSDXL(t)
	s.Config.VAEScale = 0.5
	s.Config.CLIP2PadToken = 3
	s.Config.UNet = UNetConfig{HeadDim: 32, ContextDim: 100, AddEmbedIn: 7}
	s.applyConfig()
	assert.Equal(t, s.Config.CLIP1, s.CLIP1.Config)
	assert.Equal(t, s.Config.CLIP2, s.CLIP2.Config)
	require.NotNil(t, s.CLIP2.padToken)
	assert.Equal(t, 3, *s.CLIP2.padToken)
	assert.Equal(t, s.Config.UNet, s.UNet.Config)
	assert.Equal(t, float32(0.5), s.VAE.ScaleFactor)
	assert.True(t, s.VAE.FullPrecisionConv, "the SDXL VAE activations exceed the fp16 range")
	assert.Equal(t, s.UNet.Stream, s.CLIP1.Stream)
	assert.Equal(t, s.UNet.Stream, s.VAE.Stream)
}

func Test_requiredSDXLTensors(t *testing.T) {
	req := requiredSDXLTensors(DefaultSDXLConfig())
	assert.Contains(t, req["text_encoder"], "text_model.encoder.layers.11.mlp.fc2.weight")
	assert.Contains(t, req["text_encoder_2"], "text_model.encoder.layers.31.mlp.fc2.weight")
	assert.Contains(t, req["text_encoder_2"], "text_projection.weight")
	assert.NotContains(t, req["text_encoder"], "text_projection.weight")
	assert.Contains(t, req["unet"], "add_embedding.linear_1.weight")
	assert.Contains(t, req["vae"], "first_stage_model.decoder.mid.attn_1.proj_out.weight")
	assert.Len(t, req, 4)
}

func Test_checkSDXLTensors(t *testing.T) {
	p := &memProvider{tensors: map[string][]float32{"a": {1}, "b": {2}}}
	assert.NoError(t, checkSDXLTensors("unet", p, []string{"a", "b"}))
	err := checkSDXLTensors("unet", p, []string{"a", "c", "d"})
	require.Error(t, err)
	assert.ErrorContains(t, err, "unet")
	assert.ErrorContains(t, err, "c, d")
	assert.NotContains(t, err.Error(), "a,")
}

// writeTinySDXLCheckpoint writes the four safetensors files of an SDXL folder with
// every required tensor present (1 value each: the loader checks names, not data).
func writeTinySDXLCheckpoint(t *testing.T, dir string, drop string) {
	t.Helper()
	cfg := DefaultSDXLConfig()
	req := requiredSDXLTensors(cfg)
	unet := map[string]stTensor{}
	for _, n := range req["unet"] {
		// the folder stores diffusers names; invert the two mappings used here
		switch n {
		case "input_blocks.0.0.weight":
			n = "conv_in.weight"
		case "time_embed.0.weight":
			n = "time_embedding.linear_1.weight"
		case "time_embed.2.weight":
			n = "time_embedding.linear_2.weight"
		case "middle_block.1.proj_in.weight":
			n = "mid_block.attentions.0.proj_in.weight"
		case "out.2.weight":
			n = "conv_out.weight"
		}
		unet[n] = stTensor{Shape: []int64{1}, Vals: []float32{1}}
	}
	vae := map[string]stTensor{}
	for _, n := range req["vae"] {
		vae[strings.NewReplacer("first_stage_model.decoder.mid.attn_1.q", "decoder.mid_block.attentions.0.to_q",
			"first_stage_model.decoder.mid.attn_1.proj_out", "decoder.mid_block.attentions.0.to_out.0",
			"first_stage_model.decoder.up.0.block.2.conv2", "decoder.up_blocks.3.resnets.2.conv2",
			"first_stage_model.decoder.norm_out", "decoder.conv_norm_out", "first_stage_model.decoder.conv_in", "decoder.conv_in", "first_stage_model.decoder.conv_out", "decoder.conv_out",
			"first_stage_model.post_quant_conv", "post_quant_conv").Replace(n)] = stTensor{Shape: []int64{1}, Vals: []float32{1}}
	}
	te := func(names []string) map[string]stTensor {
		m := map[string]stTensor{}
		for _, n := range names {
			m[n] = stTensor{Shape: []int64{1}, Vals: []float32{1}}
		}
		return m
	}
	files := map[string]map[string]stTensor{
		"unet/diffusion_pytorch_model.fp16.safetensors": unet,
		"vae/diffusion_pytorch_model.fp16.safetensors":  vae,
		"text_encoder/model.fp16.safetensors":           te(req["text_encoder"]),
		"text_encoder_2/model.fp16.safetensors":         te(req["text_encoder_2"]),
	}
	for name, tensors := range files {
		delete(tensors, drop)
		p := filepath.Join(dir, filepath.FromSlash(name))
		require.NoError(t, os.MkdirAll(filepath.Dir(p), 0o755))
		writeSafetensorsF32(t, p, tensors)
	}
}

func TestLoadSDXLRunner(t *testing.T) {
	t.Run("loads a folder, wires the configuration and the tokenizers", func(t *testing.T) {
		dir := writeSDXLFolder(t, nil)
		writeTinySDXLCheckpoint(t, dir, "")
		s, err := LoadSDXLRunner(dir, gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		require.NoError(t, err)
		defer s.Close()
		assert.True(t, s.ReleaseEncoders)
		assert.True(t, s.requireWeights)
		assert.Equal(t, "text_model", s.CLIP1.Prefix)
		assert.True(t, s.CLIP1.Weights.LazyUpload)
		assert.True(t, s.UNet.Weights.LazyUpload)
		assert.Equal(t, filepath.Join(dir, "tokenizer", "vocab.json"), s.CLIP1.VocabPath)
		assert.Equal(t, filepath.Join(dir, "tokenizer_2", "merges.txt"), s.CLIP2.MergesPath)
		require.NotNil(t, s.CLIP2.padToken)
		assert.Equal(t, 0, *s.CLIP2.padToken)
		assert.Equal(t, 2816, s.UNet.Config.AddEmbedIn)
		assert.Equal(t, float32(0.13025), s.VAE.ScaleFactor)
		assert.Len(t, s.closers, 4)
	})

	t.Run("a missing tensor is reported by name", func(t *testing.T) {
		dir := writeSDXLFolder(t, nil)
		writeTinySDXLCheckpoint(t, dir, "text_projection.weight")
		s, err := LoadSDXLRunner(dir, gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		assert.Nil(t, s)
		require.Error(t, err)
		assert.ErrorContains(t, err, "text_projection.weight")
		assert.ErrorContains(t, err, "text_encoder_2")
	})

	t.Run("a missing weights file is reported", func(t *testing.T) {
		s, err := LoadSDXLRunner(writeSDXLFolder(t, nil), gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		assert.Nil(t, s)
		assert.ErrorContains(t, err, "no weights for")
	})

	t.Run("an invalid configuration is reported", func(t *testing.T) {
		s, err := LoadSDXLRunner(t.TempDir(), gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		assert.Nil(t, s)
		assert.ErrorContains(t, err, "model_index.json")
	})

	t.Run("a corrupt weights file is reported", func(t *testing.T) {
		dir := writeSDXLFolder(t, nil)
		writeTinySDXLCheckpoint(t, dir, "")
		require.NoError(t, os.WriteFile(filepath.Join(dir, "vae", "diffusion_pytorch_model.fp16.safetensors"), []byte("not safetensors"), 0o644))
		s, err := LoadSDXLRunner(dir, gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		assert.Nil(t, s)
		assert.Error(t, err)
	})

	t.Run("an unknown platform is reported", func(t *testing.T) {
		dir := writeSDXLFolder(t, nil)
		writeTinySDXLCheckpoint(t, dir, "")
		s, err := LoadSDXLRunner(dir, gpuer.Platform(999), core.OFFLOAD_RAM, false)
		assert.Nil(t, s)
		assert.Error(t, err)
	})
}

func Test_validateUNetDepth(t *testing.T) {
	st := func(depth int) graphs.SpatialTransformerBlock {
		var b graphs.SpatialTransformerBlock
		b.Weights.ExtraBlocks = make([]model.TransformerBlockWeights, depth-1)
		return b
	}
	r := &graphs.UNetWeights{
		InputBlocks:    []graphs.UNetInputBlockConfig{{Index: 1, OutChannels: 320}, {Index: 4, OutChannels: 640, HasTransformer: true}, {Index: 7, OutChannels: 1280, HasTransformer: true}},
		InputSTBlocks:  []graphs.SpatialTransformerBlock{{}, st(2), st(10)},
		MidSTBlock1:    st(10),
		OutputBlocks:   []graphs.UNetOutputBlockConfig{{Index: 0, OutChannels: 1280, HasTransformer: true}, {Index: 3, OutChannels: 640, HasTransformer: true}},
		OutputSTBlocks: []graphs.SpatialTransformerBlock{st(10), st(2)},
	}
	depths := map[int]int{320: 1, 640: 2, 1280: 10}
	t.Run("a matching structure passes", func(t *testing.T) {
		assert.NoError(t, validateUNetDepth(r, depths, 10))
	})
	t.Run("a wrong input block depth", func(t *testing.T) {
		assert.ErrorContains(t, validateUNetDepth(r, map[int]int{640: 3, 1280: 10}, 10), "input block 4")
	})
	t.Run("a wrong output block depth", func(t *testing.T) {
		bad := *r
		bad.OutputSTBlocks = []graphs.SpatialTransformerBlock{st(10), st(5)}
		assert.ErrorContains(t, validateUNetDepth(&bad, depths, 10), "output block 3")
	})
	t.Run("a wrong middle block depth", func(t *testing.T) {
		assert.ErrorContains(t, validateUNetDepth(r, depths, 9), "middle block")
	})
	t.Run("a zero middle depth is not checked", func(t *testing.T) {
		assert.NoError(t, validateUNetDepth(r, depths, 0))
	})
}

func TestSDXLRunner_ValidateStructure(t *testing.T) {
	t.Run("a runner without a checkpoint has nothing to validate", func(t *testing.T) {
		assert.NoError(t, newTestSDXL(t).ValidateStructure())
	})
	t.Run("the resolved structure is checked against transformer_layers_per_block", func(t *testing.T) {
		s := newTestSDXL(t)
		s.requireWeights = true
		s.Config.TransformerDepth = []int{1, 2, 10}
		s.UNet.resolved = &graphs.UNetWeights{
			InputBlocks:   []graphs.UNetInputBlockConfig{{Index: 4, OutChannels: 640, HasTransformer: true}},
			InputSTBlocks: []graphs.SpatialTransformerBlock{{}},
		}
		assert.ErrorContains(t, s.ValidateStructure(), "input block 4")
		s.Config.TransformerDepth = []int{1, 1, 10}
		s.UNet.resolved.MidSTBlock1.Weights.ExtraBlocks = make([]model.TransformerBlockWeights, 9)
		assert.NoError(t, s.ValidateStructure())
	})
	t.Run("a configuration without three depths is not checked", func(t *testing.T) {
		s := newTestSDXL(t)
		s.requireWeights = true
		s.Config.TransformerDepth = nil
		assert.NoError(t, s.ValidateStructure())
	})
}

func TestSDXLRunner_EncodePrompt(t *testing.T) {
	ts := newTinySDXL(t)
	s := ts.runner
	drv := s.Base.Gpuer.Driver

	t.Run("the context is the two penultimate states side by side and the pooled output is the projected end token", func(t *testing.T) {
		dCtx, dPooled, err := s.EncodePrompt(context.Background(), "a photo of a mountain lake at sunrise")
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer s.UNet.FreeBufForTest(dCtx)
		defer s.UNet.FreeBufForTest(dPooled)
		wantCtx, wantPooled := ts.reference(t, "a photo of a mountain lake at sunrise")
		got := devRead(t, drv, dCtx, 77*20)
		assertClose(t, wantCtx, got, "context rows [CLIP-L | bigG]")
		assertClose(t, wantPooled, devRead(t, drv, dPooled, tinyPooledDim), "pooled embedding")
		// the second encoder fills its whole slot: no zero padding columns
		for r := 0; r < 77; r++ {
			var energy float32
			for _, v := range got[r*20+8 : (r+1)*20] {
				energy += v * v
			}
			assert.Greater(t, energy, float32(0), "row %d: the second encoder's columns are not zero padding", r)
		}
	})

	t.Run("the two encoders pad differently: bigG pads with token 0", func(t *testing.T) {
		tok1, err := s.CLIP1.Tokenizer()
		require.NoError(t, err)
		tok2, err := s.CLIP2.Tokenizer()
		require.NoError(t, err)
		assert.Equal(t, 49407, tok1.Tokenize("lake")[76])
		assert.Equal(t, 0, tok2.Tokenize("lake")[76])
	})

	t.Run("a cancelled context is an error", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, _, err := s.EncodePrompt(ctx, "x")
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("a missing vocabulary is an error naming the encoder", func(t *testing.T) {
		bad := newTinySDXL(t)
		bad.runner.CLIP1.SetVocabularyFiles(filepath.Join(t.TempDir(), "vocab.json"), "")
		_, _, err := bad.runner.EncodePrompt(context.Background(), "x")
		assert.ErrorContains(t, err, "first text encoder")
	})

	t.Run("an encoder without a text projection is an error", func(t *testing.T) {
		bad := newTinySDXL(t)
		bad.runner.CLIP2.Config.ProjDim = 0
		_, _, err := bad.runner.EncodePrompt(context.Background(), "x")
		assert.ErrorContains(t, err, "no pooled embedding")
	})
}

func TestSDXLRunner_releaseEncoders(t *testing.T) {
	ts := newTinySDXL(t)
	d, p, err := ts.runner.EncodePrompt(context.Background(), "lake")
	skipIfNoCompiledPath(t, err)
	require.NoError(t, err)
	ts.runner.UNet.FreeBufForTest(d)
	ts.runner.UNet.FreeBufForTest(p)
	require.NotNil(t, ts.runner.CLIP1.graphCache.entry)
	require.NotNil(t, ts.runner.CLIP2.graphCache.entry)
	ts.runner.releaseEncoders()
	assert.Nil(t, ts.runner.CLIP1.graphCache.entry)
	assert.Nil(t, ts.runner.CLIP2.graphCache.entry)
	assert.Nil(t, ts.runner.CLIP1.resolved)
	assert.NotPanics(t, func() { (&SDXLRunner{}).releaseEncoders() })
}

func TestSDXLRunner_AddConditioning(t *testing.T) {
	ts := newTinySDXL(t)
	s := ts.runner
	drv := s.Base.Gpuer.Driver
	ids := [6]float64{1024, 768, 0, 64, 512, 512}

	// float64 reference of diffusers Timesteps(dim, flip_sin_to_cos=True, freq_shift=0)
	wantIDs := func() []float32 {
		var out []float32
		half := tinyTimeIDDim / 2
		for _, v := range ids {
			for i := 0; i < half; i++ {
				out = append(out, float32(math.Cos(v*math.Exp(-math.Log(10000)*float64(i)/float64(half)))))
			}
			for i := 0; i < half; i++ {
				out = append(out, float32(math.Sin(v*math.Exp(-math.Log(10000)*float64(i)/float64(half)))))
			}
		}
		return out
	}()

	t.Run("the pooled embedding is followed by the six time-id embeddings", func(t *testing.T) {
		pooledHost := seq(tinyPooledDim, 0.5, 0.25)
		pooled, err := s.UNet.AllocBufForTest(tinyPooledDim * 4)
		require.NoError(t, err)
		defer s.UNet.FreeBufForTest(pooled)
		devWrite(t, drv, pooled, pooledHost)
		d, err := s.AddConditioning(pooled, ids)
		require.NoError(t, err)
		defer s.UNet.FreeBufForTest(d)
		got := devRead(t, drv, d, tinyPooledDim+6*tinyTimeIDDim)
		assert.Equal(t, pooledHost, got[:tinyPooledDim])
		assertClose(t, wantIDs, got[tinyPooledDim:], "time-id embeddings")
	})

	t.Run("a nil pooled embedding gives zeros for the pooled part", func(t *testing.T) {
		d, err := s.AddConditioning(nil, ids)
		require.NoError(t, err)
		defer s.UNet.FreeBufForTest(d)
		got := devRead(t, drv, d, tinyPooledDim+6*tinyTimeIDDim)
		assert.Equal(t, make([]float32, tinyPooledDim), got[:tinyPooledDim])
		assertClose(t, wantIDs, got[tinyPooledDim:], "time-id embeddings")
	})

	t.Run("the real SDXL widths give a 2816-wide vector", func(t *testing.T) {
		full := newTestSDXL(t)
		d, err := full.AddConditioning(nil, ids)
		require.NoError(t, err)
		defer full.UNet.FreeBufForTest(d)
		assert.Equal(t, int64(2816*4), d.Size())
	})

	t.Run("a pooled embedding of the wrong width is rejected", func(t *testing.T) {
		pooled, err := s.UNet.AllocBufForTest(4 * 4)
		require.NoError(t, err)
		defer s.UNet.FreeBufForTest(pooled)
		d, err := s.AddConditioning(pooled, ids)
		assert.Nil(t, d)
		assert.ErrorContains(t, err, "pooled embedding has 4 floats")
	})
}

func TestSDXLRunner_uncondConditioning(t *testing.T) {
	ts := newTinySDXL(t)
	s := ts.runner
	drv := s.Base.Gpuer.Driver

	t.Run("zero conditioning is an all-zero context and no pooled buffer", func(t *testing.T) {
		d, p, err := s.uncondConditioning(context.Background(), SDXLRequest{ZeroUncond: true})
		require.NoError(t, err)
		defer s.UNet.FreeBufForTest(d)
		assert.Nil(t, p)
		assert.Equal(t, make([]float32, 77*20), devRead(t, drv, d, 77*20))
	})

	t.Run("a negative prompt is encoded", func(t *testing.T) {
		d, p, err := s.uncondConditioning(context.Background(), SDXLRequest{NegativePrompt: "blurry"})
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer s.UNet.FreeBufForTest(d)
		defer s.UNet.FreeBufForTest(p)
		want, wantPooled := ts.reference(t, "blurry")
		assertClose(t, want, devRead(t, drv, d, 77*20), "negative context")
		assertClose(t, wantPooled, devRead(t, drv, p, tinyPooledDim), "negative pooled")
	})

	t.Run("an encoding failure is returned", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, _, err := s.uncondConditioning(ctx, SDXLRequest{NegativePrompt: "x"})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestSDXLRunner_GenerateSDXL(t *testing.T) {
	s := newTestSDXL(t)
	base := SDXLRequest{Prompt: "p", Width: 64, Height: 64, Steps: 2, Guidance: 5}

	t.Run("an image with zero conditioning for the unconditional branch and explicit micro-conditioning", func(t *testing.T) {
		req := base
		req.ZeroUncond = true
		req.OriginalSize, req.CropTopLeft, req.TargetSize = [2]int{128, 128}, [2]int{4, 8}, [2]int{64, 64}
		img, err := s.GenerateSDXL(context.Background(), req)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.Len(t, img.Data, 3*64*64)
		assert.True(t, inUnit(img.Data))
	})

	t.Run("the same request gives the same image", func(t *testing.T) {
		a, err := s.GenerateSDXL(context.Background(), base)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		b, err := s.GenerateSDXL(context.Background(), base)
		require.NoError(t, err)
		assert.Equal(t, a.Data, b.Data)
	})

	t.Run("OnStep hears every step", func(t *testing.T) {
		var heard []int
		req := base
		req.OnStep = func(step int) { heard = append(heard, step) }
		_, err := s.GenerateSDXL(context.Background(), req)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Equal(t, []int{1, 2}, heard)
	})

	t.Run("the size must be a multiple of 8", func(t *testing.T) {
		req := base
		req.Width = 70
		_, err := s.GenerateSDXL(context.Background(), req)
		assert.ErrorContains(t, err, "multiple of 8")
		req.Width, req.Height = 4, 4
		_, err = s.GenerateSDXL(context.Background(), req)
		assert.ErrorContains(t, err, "multiple of 8")
	})

	t.Run("at least one step", func(t *testing.T) {
		req := base
		req.Steps = 0
		_, err := s.GenerateSDXL(context.Background(), req)
		assert.ErrorContains(t, err, "denoising steps")
	})

	t.Run("a cancelled context is an error", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := s.GenerateSDXL(ctx, base)
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("a checkpoint without add_embedding weights is an error, not a silent skip", func(t *testing.T) {
		strict := newTestSDXL(t)
		strict.requireWeights = true
		req := base
		req.ZeroUncond = true
		_, err := strict.GenerateSDXL(context.Background(), req)
		skipIfNoCompiledPath(t, err)
		assert.ErrorContains(t, err, "add_embedding")
	})

	t.Run("a missing vocabulary stops the generation before any denoising", func(t *testing.T) {
		bad := newTestSDXL(t)
		bad.CLIP1.SetVocabularyFiles(filepath.Join(t.TempDir(), "vocab.json"), "")
		_, err := bad.GenerateSDXL(context.Background(), base)
		assert.ErrorContains(t, err, "CLIP tokenizer")
	})

	t.Run("a new resolution drops the compiled U-Net of the old one", func(t *testing.T) {
		fresh := newTestSDXL(t)
		_, err := fresh.GenerateSDXL(context.Background(), base)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.Equal(t, [2]int{8, 8}, fresh.lastLatent)
		req := base
		req.Width, req.Height = 128, 64
		_, err = fresh.GenerateSDXL(context.Background(), req)
		require.NoError(t, err)
		assert.Equal(t, [2]int{8, 16}, fresh.lastLatent)
		assert.Len(t, fresh.UNet.graphCache.entries, 1)
	})
}

func TestIsSDXLFolder(t *testing.T) {
	dir := t.TempDir()
	assert.False(t, IsSDXLFolder(dir), "no model_index.json")
	require.NoError(t, os.WriteFile(filepath.Join(dir, "model_index.json"), []byte("{}"), 0o644))
	assert.True(t, IsSDXLFolder(dir))
	assert.False(t, IsSDXLFolder(filepath.Join(dir, "model_index.json")), "a file is not a folder")
	assert.False(t, IsSDXLFolder(filepath.Join(dir, "missing")))
}
