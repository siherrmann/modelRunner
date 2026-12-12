package diffusion

import (
	"context"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

// tinyT5Config32 is a tiny T5 encoder as wide as the tiny FLUX text input (32).
func tinyT5Config32() T5Config {
	return T5Config{
		Spec:    graphs.T5Spec{Layers: 2, Dim: 32, Heads: 2, HeadDim: 16, FF: 64, Eps: 1e-6},
		Buckets: 8, Vocab: 40, SeqLen: 20,
	}
}

// writeFile writes data to dir/rel, creating the folders.
func writeFile(t *testing.T, dir, rel string, data []byte) {
	t.Helper()
	p := filepath.Join(dir, filepath.FromSlash(rel))
	require.NoError(t, os.MkdirAll(filepath.Dir(p), 0o755))
	require.NoError(t, os.WriteFile(p, data, 0o644))
}

// writeTinyFluxFolder writes a complete tiny FLUX folder: configs for the tiny
// architecture, tiny GGUF transformer and T5 files and placeholder CLIP and VAE
// safetensors (the loader checks the transformer and T5 tensors, not these).
func writeTinyFluxFolder(t *testing.T, edit func(files map[string][]byte)) string {
	t.Helper()
	cfg := tinyFluxConfig()
	ft := newFluxTiny(t, cfg, 1, nil)
	var fluxTensors []tinyTensor
	for _, tn := range fluxTinyTensors(cfg, 1) {
		fluxTensors = append(fluxTensors, ft.ts[tn.name])
	}
	t5cfg := tinyT5Config32()
	files := map[string][]byte{
		"model_index.json": []byte(fluxConfigFiles["model_index.json"]),
		"transformer/config.json": []byte(`{"_class_name": "FluxTransformer2DModel", "attention_head_dim": 16, "num_attention_heads": 2,
			"in_channels": 8, "joint_attention_dim": 32, "pooled_projection_dim": 16, "num_layers": 2, "num_single_layers": 2,
			"axes_dims_rope": [4, 6, 6]}`),
		"scheduler/scheduler_config.json": []byte(fluxConfigFiles["scheduler/scheduler_config.json"]),
		"vae/config.json": []byte(`{"block_out_channels": [128, 256, 512, 512], "latent_channels": 2, "scaling_factor": 0.5, "shift_factor": 0.25,
			"use_post_quant_conv": false, "use_quant_conv": false}`),
		"text_encoder/config.json": []byte(`{"hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 32,
			"hidden_act": "quick_gelu", "max_position_embeddings": 77}`),
		"transformer/flux1-tiny.gguf":             buildTypedGGUF(t, []tinyMeta{metaString("general.architecture", "flux")}, fluxTensors),
		"text_encoder_2/t5-tiny.gguf":             buildTypedGGUF(t, t5TinyMeta(t5cfg), t5TinyTensors(t5cfg, 2)),
		"tokenizer_2/spiece.model":                buildSPMModel(tinySPMPieces()),
		"text_encoder/model.safetensors":          nil,
		"vae/diffusion_pytorch_model.safetensors": nil,
	}
	if edit != nil {
		edit(files)
	}
	dir := t.TempDir()
	for name, data := range files {
		if data == nil && (name == "text_encoder/model.safetensors" || name == "vae/diffusion_pytorch_model.safetensors") {
			p := filepath.Join(dir, filepath.FromSlash(name))
			require.NoError(t, os.MkdirAll(filepath.Dir(p), 0o755))
			writeSafetensorsF32(t, p, map[string]stTensor{"x": {Shape: []int64{1}, Vals: []float32{1}}})
			continue
		}
		if data != nil {
			writeFile(t, dir, name, data)
		}
	}
	return dir
}

func Test_findGGUF(t *testing.T) {
	dir := t.TempDir()
	writeFile(t, dir, "transformer/a.gguf", []byte{1})
	writeFile(t, dir, "gguf/flux1.gguf", []byte{1})
	writeFile(t, dir, "gguf/t5-x.gguf", []byte{1})
	writeFile(t, dir, "gguf/t5-y.gguf", []byte{1})

	t.Run("a single match in the first pattern", func(t *testing.T) {
		got, err := findGGUF(dir, "transformer/*.gguf")
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(dir, "transformer", "a.gguf"), got)
	})

	t.Run("a single match across the patterns", func(t *testing.T) {
		got, err := findGGUF(dir, "nothing/*.gguf", "gguf/flux*.gguf")
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(dir, "gguf", "flux1.gguf"), got)
	})

	t.Run("no match is an error naming the patterns", func(t *testing.T) {
		_, err := findGGUF(dir, "nothing/*.gguf")
		assert.ErrorContains(t, err, "no GGUF file matching")
	})

	t.Run("several matches are ambiguous", func(t *testing.T) {
		_, err := findGGUF(dir, "gguf/t5*.gguf")
		assert.ErrorContains(t, err, "keep exactly one")
		_, err = findGGUF(dir, "transformer/*.gguf", "gguf/flux*.gguf")
		assert.ErrorContains(t, err, "keep exactly one", "a match in each pattern is also ambiguous")
	})
}

func TestLocateFluxFiles(t *testing.T) {
	t.Run("a folder with every file is located", func(t *testing.T) {
		dir := writeTinyFluxFolder(t, nil)
		f, err := LocateFluxFiles(dir)
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(dir, "transformer", "flux1-tiny.gguf"), f.Transformer)
		assert.Equal(t, filepath.Join(dir, "text_encoder_2", "t5-tiny.gguf"), f.T5)
		assert.Equal(t, filepath.Join(dir, "text_encoder", "model.safetensors"), f.CLIP)
		assert.Equal(t, filepath.Join(dir, "vae", "diffusion_pytorch_model.safetensors"), f.VAE)
	})

	t.Run("the GGUF files may also live in gguf/", func(t *testing.T) {
		dir := writeTinyFluxFolder(t, func(files map[string][]byte) {
			files["gguf/flux1-schnell-Q4_0.gguf"] = files["transformer/flux1-tiny.gguf"]
			files["gguf/t5-v1_1-xxl-encoder-Q4_K_M.gguf"] = files["text_encoder_2/t5-tiny.gguf"]
			delete(files, "transformer/flux1-tiny.gguf")
			delete(files, "text_encoder_2/t5-tiny.gguf")
		})
		f, err := LocateFluxFiles(dir)
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(dir, "gguf", "flux1-schnell-Q4_0.gguf"), f.Transformer)
		assert.Equal(t, filepath.Join(dir, "gguf", "t5-v1_1-xxl-encoder-Q4_K_M.gguf"), f.T5)
	})

	for _, tc := range []struct {
		name string
		drop string
		want string
	}{
		{"the transformer", "transformer/flux1-tiny.gguf", "flux transformer"},
		{"the T5 encoder", "text_encoder_2/t5-tiny.gguf", "flux t5 encoder"},
		{"the tokenizer", "tokenizer_2/spiece.model", "spiece.model"},
	} {
		t.Run("a missing "+tc.name+" is an error", func(t *testing.T) {
			dir := writeTinyFluxFolder(t, func(files map[string][]byte) { delete(files, tc.drop) })
			_, err := LocateFluxFiles(dir)
			require.Error(t, err)
			assert.ErrorContains(t, err, tc.want)
		})
	}

	t.Run("missing CLIP or VAE weights are an error", func(t *testing.T) {
		dir := writeTinyFluxFolder(t, nil)
		require.NoError(t, os.Remove(filepath.Join(dir, "vae", "diffusion_pytorch_model.safetensors")))
		_, err := LocateFluxFiles(dir)
		assert.ErrorContains(t, err, "diffusion_pytorch_model.safetensors")
	})
}

func TestIsFluxFolder(t *testing.T) {
	t.Run("a FluxPipeline index", func(t *testing.T) {
		assert.True(t, IsFluxFolder(writeFluxConfigFolder(t, nil)))
	})
	t.Run("another pipeline", func(t *testing.T) {
		assert.False(t, IsFluxFolder(writeSDXLFolder(t, nil)))
	})
	t.Run("a folder without model_index.json or a missing folder", func(t *testing.T) {
		assert.False(t, IsFluxFolder(t.TempDir()))
		assert.False(t, IsFluxFolder(filepath.Join(t.TempDir(), "missing")))
	})
}

func TestLoadFLUXRunner(t *testing.T) {
	t.Run("a complete tiny folder loads and validates", func(t *testing.T) {
		dir := writeTinyFluxFolder(t, nil)
		r, err := LoadFLUXRunner(dir, gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		require.NoError(t, err)
		defer r.Close()
		assert.Equal(t, 2, r.Config.Spec.Heads)
		assert.Equal(t, 2, r.Config.LatentChannels)
		assert.Equal(t, 32, r.T5.Config.Spec.Dim)
		assert.Equal(t, "text_model", r.CLIP.Prefix)
		assert.True(t, r.CLIP.Weights.LazyUpload)
		assert.Equal(t, filepath.Join(dir, "tokenizer", "vocab.json"), r.CLIP.VocabPath)
		assert.Equal(t, float32(0.5), r.VAE.ScaleFactor)
		assert.Equal(t, float32(0.25), r.VAE.ShiftFactor)
		assert.Equal(t, 2, r.VAE.LatentChannels)
		assert.True(t, r.VAE.FullPrecisionConv, "the VAE activations exceed the fp16 range")
		assert.Len(t, r.closers, 4)
	})

	t.Run("a folder without configs is an error", func(t *testing.T) {
		_, err := LoadFLUXRunner(t.TempDir(), gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		assert.Error(t, err)
	})

	t.Run("a folder without checkpoint files is an error", func(t *testing.T) {
		_, err := LoadFLUXRunner(writeFluxConfigFolder(t, nil), gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		assert.ErrorContains(t, err, "flux transformer")
	})

	t.Run("a transformer file of another architecture is an error", func(t *testing.T) {
		dir := writeTinyFluxFolder(t, func(files map[string][]byte) {
			files["transformer/flux1-tiny.gguf"] = buildTypedGGUF(t, []tinyMeta{metaString("general.architecture", "llama")}, t5TinyTensors(tinyT5Config32(), 1))
		})
		_, err := LoadFLUXRunner(dir, gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		assert.ErrorContains(t, err, `architecture "llama", want flux`)
	})

	t.Run("a T5 file that is not a T5 encoder is an error", func(t *testing.T) {
		dir := writeTinyFluxFolder(t, func(files map[string][]byte) {
			files["text_encoder_2/t5-tiny.gguf"] = buildTypedGGUF(t, []tinyMeta{metaString("general.architecture", "llama")}, t5TinyTensors(tinyT5Config32(), 1))
		})
		_, err := LoadFLUXRunner(dir, gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		assert.ErrorContains(t, err, "t5encoder")
	})

	t.Run("a T5 encoder of another width than the joint attention is an error", func(t *testing.T) {
		wide := tinyT5Config()
		dir := writeTinyFluxFolder(t, func(files map[string][]byte) {
			files["text_encoder_2/t5-tiny.gguf"] = buildTypedGGUF(t, t5TinyMeta(wide), t5TinyTensors(wide, 1))
		})
		_, err := LoadFLUXRunner(dir, gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		assert.ErrorContains(t, err, "does not match the transformer joint_attention_dim")
	})

	t.Run("a transformer checkpoint with missing tensors is reported by name", func(t *testing.T) {
		cfg := tinyFluxConfig()
		var kept []tinyTensor
		for _, tn := range fluxTinyTensors(cfg, 1) {
			if tn.name != "single_blocks.1.linear1.weight" {
				kept = append(kept, tn)
			}
		}
		dir := writeTinyFluxFolder(t, func(files map[string][]byte) {
			files["transformer/flux1-tiny.gguf"] = buildTypedGGUF(t, []tinyMeta{metaString("general.architecture", "flux")}, kept)
		})
		_, err := LoadFLUXRunner(dir, gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		require.Error(t, err)
		assert.ErrorContains(t, err, "single_blocks.1.linear1.weight")
	})

	t.Run("a checkpoint that cannot be parsed is an error", func(t *testing.T) {
		dir := writeTinyFluxFolder(t, func(files map[string][]byte) { files["transformer/flux1-tiny.gguf"] = []byte("not a gguf file at all") })
		_, err := LoadFLUXRunner(dir, gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		assert.ErrorContains(t, err, "flux transformer")
	})
}

// newTinyFluxRunner is a runner over the tiny checkpoints on a CPU base (nothing is executed on it).
func newTinyFluxRunner(t *testing.T) *FLUXRunner {
	t.Helper()
	r, err := LoadFLUXRunner(writeTinyFluxFolder(t, nil), gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	return r
}

func TestFLUXRunner_ValidateStructure(t *testing.T) {
	t.Run("a complete checkpoint validates", func(t *testing.T) {
		assert.NoError(t, newTinyFluxRunner(t).ValidateStructure())
	})

	t.Run("a configuration with more layers than the checkpoint fails and names the tensors", func(t *testing.T) {
		r := newTinyFluxRunner(t)
		r.Config.DoubleLayers = 3
		err := r.ValidateStructure()
		require.Error(t, err)
		assert.ErrorContains(t, err, "double_blocks.2.")
	})

	t.Run("a T5 checkpoint with missing tensors fails", func(t *testing.T) {
		r := newTinyFluxRunner(t)
		r.T5.Config.Spec.Layers = 3
		err := r.ValidateStructure()
		require.Error(t, err)
		assert.ErrorContains(t, err, "enc.blk.2.")
	})
}

func TestFLUXRunner_EncodeConditioning(t *testing.T) {
	t.Run("a T5 failure is returned before CLIP runs", func(t *testing.T) {
		r := newTinyFluxRunner(t)
		r.T5.SetTokenizerFile("")
		_, _, err := r.EncodeConditioning(context.Background(), "a b")
		require.Error(t, err)
		assert.ErrorContains(t, err, "flux t5 encoding")
	})

	t.Run("a cancelled context stops the encoding", func(t *testing.T) {
		r := newTinyFluxRunner(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, _, err := r.EncodeConditioning(ctx, "a b")
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestFLUXRunner_encodePooled(t *testing.T) {
	t.Run("a cancelled context is returned first", func(t *testing.T) {
		r := newTinyFluxRunner(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := r.encodePooled(ctx, "a")
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("a missing vocabulary is an error naming the tokenizer", func(t *testing.T) {
		r := newTinyFluxRunner(t)
		r.CLIP.SetVocabularyFiles(filepath.Join(t.TempDir(), "vocab.json"), "")
		_, err := r.encodePooled(context.Background(), "a")
		assert.ErrorContains(t, err, "flux clip tokenizer")
	})

	t.Run("the pooled vector is the final-norm state at the end-of-text token", func(t *testing.T) {
		env := newGraphTestEnv(t)
		rng := rand.New(rand.NewSource(11))
		tc := newTinyCLIP(rng, 16, 2, 2, 32, 77, 49408, 0)
		cfg := CLIPConfig{Hidden: 16, Heads: 2, Layers: 2, MLP: 32, SeqLen: 77}
		clip := NewCLIPTextEncoder(env.bmr, parseTinyGGUF(t, tc.t))
		clip.Prefix = "text_model"
		clip.Config = cfg
		t.Cleanup(func() { _ = clip.Close() })
		tok, err := clip.Tokenizer()
		if err != nil {
			t.Skipf("no CLIP vocabulary available: %v", err)
		}
		r := &FLUXRunner{Base: env.bmr, Config: FluxConfig{CLIP: cfg}, CLIP: clip}
		pooled, err := r.encodePooled(context.Background(), "a lake")
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer env.g.Driver.Free(pooled)

		tokens := tok.Tokenize("a lake")
		eos := tok.EndIndex(tokens)
		_, final, _ := tc.forward(tokens, true)
		relClose(t, final[eos*16:(eos+1)*16], env.download(t, pooled, 16), 0.02, "pooled")
	})
}

func TestFLUXRunner_GenerateImageFLUX(t *testing.T) {
	r := newTinyFluxRunner(t)
	_, err := r.GenerateImageFLUX(context.Background(), "a", 100, 100, 4)
	assert.ErrorContains(t, err, "multiple of 16", "it delegates to Generate")
}

func TestFLUXRunner_Generate(t *testing.T) {
	r := newTinyFluxRunner(t)
	ctx := context.Background()

	t.Run("a cancelled context is returned first", func(t *testing.T) {
		c, cancel := context.WithCancel(ctx)
		cancel()
		_, err := r.Generate(c, FLUXRequest{Prompt: "a", Width: 32, Height: 32})
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("sizes that are not a positive multiple of 16 are rejected", func(t *testing.T) {
		for _, wh := range [][2]int{{500, 512}, {512, 500}, {8, 8}, {0, 512}, {-16, 16}} {
			_, err := r.Generate(ctx, FLUXRequest{Prompt: "a", Width: wh[0], Height: wh[1], Steps: 4})
			assert.ErrorContains(t, err, "multiple of 16", "%v", wh)
		}
	})

	t.Run("a negative step count is rejected, zero selects the default", func(t *testing.T) {
		_, err := r.Generate(ctx, FLUXRequest{Prompt: "a", Width: 32, Height: 32, Steps: -1})
		assert.ErrorContains(t, err, "denoising steps")
	})

	t.Run("a schedule that cannot be built is an error", func(t *testing.T) {
		bad := newTinyFluxRunner(t)
		bad.Config.Scheduler.UseDynamicShifting = true
		bad.Config.Scheduler.MaxSeqLen = bad.Config.Scheduler.BaseSeqLen
		_, err := bad.Generate(ctx, FLUXRequest{Prompt: "a", Width: 32, Height: 32, Steps: 2})
		assert.ErrorContains(t, err, "max_image_seq_len")
	})
}

func TestFLUXRunner_logStage(t *testing.T) {
	r := newTinyFluxRunner(t)
	t.Run("the clock restarts", func(t *testing.T) {
		since := time.Now().Add(-time.Hour)
		r.logStage("stage", &since)
		assert.WithinDuration(t, time.Now(), since, time.Second)
	})

	t.Run("a verbose runner prints without failing", func(t *testing.T) {
		r.Base.Verbose = true
		defer func() { r.Base.Verbose = false }()
		since := time.Now().Add(-time.Hour)
		assert.NotPanics(t, func() { r.logStage("stage", &since) })
	})

	t.Run("a runner without a base still restarts the clock", func(t *testing.T) {
		since := time.Now().Add(-time.Hour)
		(&FLUXRunner{}).logStage("stage", &since)
		assert.WithinDuration(t, time.Now(), since, time.Second)
	})
}

func TestFLUXRunner_Close(t *testing.T) {
	t.Run("it releases every component and is repeatable", func(t *testing.T) {
		r := newTinyFluxRunner(t)
		assert.NoError(t, r.Close())
		assert.Nil(t, r.closers)
		assert.NoError(t, r.Close())
	})

	t.Run("a nil or bare runner closes cleanly", func(t *testing.T) {
		var r *FLUXRunner
		assert.NoError(t, r.Close())
		assert.NoError(t, (&FLUXRunner{}).Close())
	})
}
