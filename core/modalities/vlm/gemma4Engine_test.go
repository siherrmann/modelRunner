package vlm

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core"
	mediaaudio "github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/model"
)

const gemma4LLMGGUFPath = "../../../.cache/gemma-4-E4B-it-Q4_K_M.gguf"

func requireFiles(t *testing.T, paths ...string) {
	t.Helper()
	for _, p := range paths {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("required file not present at %s: %v", p, err)
		}
	}
}

func TestNewGemma4Runner(t *testing.T) {
	t.Run("missing checkpoint", func(t *testing.T) {
		r, err := NewGemma4Runner(llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, filepath.Join(t.TempDir(), "missing.safetensors"))
		assert.Nil(t, r)
		require.Error(t, err)
		assert.ErrorContains(t, err, "NewGemma4Runner")
	})
	t.Run("real checkpoint generates text from a real image", func(t *testing.T) {
		requireE2E(t)
		_ = requireGemma4VisionCheckpoint(t)
		runner, err := NewGemma4Runner(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, GEMMA_4_VISION_CHECKPOINT_PATH)
		require.NoError(t, err)
		defer runner.Close()

		out, err := runner.CreateCompletion(context.Background(), "../../../.cache/test_mountain.jpg", "", "Describe this image in one short sentence.", 64, nil, nil)
		require.NoError(t, err)
		assert.NotEmpty(t, out)
	})
}

func TestNewGemma4RunnerWithMMProj(t *testing.T) {
	t.Run("missing LLM file", func(t *testing.T) {
		r, err := NewGemma4RunnerWithMMProj(llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, filepath.Join(t.TempDir(), "none.gguf"), "")
		assert.Nil(t, r)
		require.Error(t, err)
		assert.ErrorContains(t, err, "loading LLM")
	})
	t.Run("missing mmproj for an existing LLM", func(t *testing.T) {
		llmPath := createSyntheticVLMLLM(t)
		r, err := NewGemma4RunnerWithMMProj(llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, llmPath, filepath.Join(t.TempDir(), "none.gguf"))
		assert.Nil(t, r)
		assert.Error(t, err)
	})
	t.Run("mmproj projecting into a different width is refused", func(t *testing.T) {
		llmPath := createSyntheticVLMLLM(t)
		mmprojPath, _ := syntheticGemma4MMProj(t, 128, false, nil)
		r, err := NewGemma4RunnerWithMMProj(llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, llmPath, mmprojPath)
		assert.Nil(t, r)
		require.Error(t, err)
		assert.ErrorContains(t, err, "different model sizes")
	})
	t.Run("real GGUF plus mmproj describes a real image", func(t *testing.T) {
		requireE2E(t)
		const imgPath = "../../../.cache/test_mountain.jpg"
		requireFiles(t, gemma4LLMGGUFPath, GEMMA_4_MM_PROJ_PATH, imgPath)
		runner, err := NewGemma4RunnerWithMMProj(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, gemma4LLMGGUFPath, GEMMA_4_MM_PROJ_PATH)
		require.NoError(t, err)
		defer runner.Close()
		out, err := runner.CreateCompletion(context.Background(), imgPath, "", "Describe this image in one short sentence.", 48, nil, nil)
		require.NoError(t, err)
		require.NotEmpty(t, out)
	})
	t.Run("real GGUF with another family's mmproj is refused", func(t *testing.T) {
		requireE2E(t)
		const otherMMProj = "../../../.cache/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"
		requireFiles(t, gemma4LLMGGUFPath, otherMMProj)
		_, err := NewGemma4RunnerWithMMProj(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, gemma4LLMGGUFPath, otherMMProj)
		require.Error(t, err)
	})
}

func Test_gemma4VisionSource(t *testing.T) {
	t.Run("safetensors path reads the sibling config.json", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "model.safetensors")
		// minimal valid safetensors: 8 byte little endian header length then "{}"
		require.NoError(t, os.WriteFile(path, append([]byte{2, 0, 0, 0, 0, 0, 0, 0}, []byte("{}")...), 0o644))
		cfgDoc := gemma4ConfigMap(2560, 768, 16, 12, 64, 3072, 16, 280)
		b, errJ := json.Marshal(cfgDoc)
		require.NoError(t, errJ)
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644))
		provider, closer, spec, err := gemma4VisionSource(path, "")
		require.NoError(t, err)
		defer closer.Close()
		assert.NotNil(t, provider)
		v := model.PresetGemma4E4B().Vision
		assert.Equal(t, v.VisionDim, spec.HiddenDim)
		assert.Equal(t, v.NumVisionLayers, spec.NumLayers)
		assert.Equal(t, v.LLMHiddenDim, spec.LLMHiddenDim)
		assert.Equal(t, v.MaxSoftTokens, spec.MaxSoftTokens)
	})
	t.Run("safetensors without config.json is an error", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "model.safetensors")
		require.NoError(t, os.WriteFile(path, append([]byte{2, 0, 0, 0, 0, 0, 0, 0}, []byte("{}")...), 0o644))
		_, _, _, err := gemma4VisionSource(path, "")
		require.Error(t, err)
		assert.ErrorContains(t, err, "config.json")
	})
	t.Run("E2B like config yields a smaller spec", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "model.safetensors")
		require.NoError(t, os.WriteFile(path, append([]byte{2, 0, 0, 0, 0, 0, 0, 0}, []byte("{}")...), 0o644))
		b, errJ := json.Marshal(gemma4ConfigMap(1536, 512, 12, 8, 64, 2048, 14, 140))
		require.NoError(t, errJ)
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644))
		_, closer, spec, err := gemma4VisionSource(path, "")
		require.NoError(t, err)
		defer closer.Close()
		assert.Equal(t, 1536, spec.LLMHiddenDim)
		assert.Equal(t, 512, spec.HiddenDim)
		assert.Equal(t, 14, spec.PatchSize)
	})
	t.Run("missing safetensors file", func(t *testing.T) {
		_, _, _, err := gemma4VisionSource(filepath.Join(t.TempDir(), "none.safetensors"), "")
		require.Error(t, err)
		assert.ErrorContains(t, err, "loading vision checkpoint")
	})
	t.Run("mmproj path builds provider and spec", func(t *testing.T) {
		path, _ := syntheticGemma4MMProj(t, 64, false, nil)
		provider, closer, spec, err := gemma4VisionSource("ignored", path)
		require.NoError(t, err)
		defer closer.Close()
		assert.True(t, provider.HasTensor("model.vision_tower.patch_embedder.input_proj.weight"))
		assert.Equal(t, 64, spec.LLMHiddenDim)
	})
	t.Run("missing mmproj file", func(t *testing.T) {
		_, _, _, err := gemma4VisionSource("ignored", filepath.Join(t.TempDir(), "none.gguf"))
		assert.Error(t, err)
	})
	t.Run("mmproj with the wrong projector type is closed and rejected", func(t *testing.T) {
		path, _ := syntheticGemma4MMProj(t, 64, false, func(m map[string]any) { m["clip.vision.projector_type"] = "idefics3" })
		_, _, _, err := gemma4VisionSource("ignored", path)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not gemma4v")
	})
}

func Test_buildGemma4Prompt(t *testing.T) {
	t.Run("zero image tokens", func(t *testing.T) {
		assert.Equal(t, "<|turn>user\n<|image><image|>hi<turn|>\n<|turn>model\n", buildGemma4Prompt("hi", gemma4ImageBlock(0)))
	})
	t.Run("repeats the image placeholder", func(t *testing.T) {
		p := buildGemma4Prompt("describe", gemma4ImageBlock(3))
		assert.Equal(t, 3, strings.Count(p, "<|image|>"))
		assert.True(t, strings.HasPrefix(p, "<|turn>user\n<|image>"))
		assert.True(t, strings.HasSuffix(p, "describe<turn|>\n<|turn>model\n"))
	})
	t.Run("trims the instruction", func(t *testing.T) {
		assert.Contains(t, buildGemma4Prompt("  \n padded \t ", gemma4ImageBlock(1)), "<image|>padded<turn|>")
	})
	t.Run("empty instruction", func(t *testing.T) {
		assert.Contains(t, buildGemma4Prompt("", gemma4ImageBlock(1)), "<image|><turn|>")
	})
	t.Run("audio block", func(t *testing.T) {
		assert.Equal(t, "<|turn>user\n<|audio><|audio|><|audio|><audio|>transcribe<turn|>\n<|turn>model\n", buildGemma4Prompt("transcribe", gemma4AudioBlock(2)))
	})
	t.Run("blocks keep their order", func(t *testing.T) {
		p := buildGemma4Prompt("go", gemma4ImageBlock(1), gemma4AudioBlock(1))
		assert.Equal(t, "<|turn>user\n<|image><|image|><image|><|audio><|audio|><audio|>go<turn|>\n<|turn>model\n", p)
	})
	t.Run("text only", func(t *testing.T) {
		assert.Equal(t, "<|turn>user\nhi<turn|>\n<|turn>model\n", buildGemma4Prompt("hi"))
	})
}

func TestGemma4ImageBlock(t *testing.T) {
	b := gemma4ImageBlock(7)
	assert.Equal(t, gemma4PromptBlock{open: "<|image>", token: "<|image|>", close: "<image|>", n: 7}, b)
	assert.Equal(t, gemma4ImageToken, b.token)
}

func TestGemma4AudioBlock(t *testing.T) {
	b := gemma4AudioBlock(5)
	assert.Equal(t, gemma4PromptBlock{open: "<|audio>", token: "<|audio|>", close: "<audio|>", n: 5}, b)
	assert.Equal(t, gemma4AudioToken, b.token)
}

func TestGemma4Runner_Close(t *testing.T) {
	t.Run("nil runner", func(t *testing.T) {
		var r *Gemma4Runner
		assert.NoError(t, r.Close())
	})
	t.Run("empty runner", func(t *testing.T) {
		assert.NoError(t, (&Gemma4Runner{}).Close())
	})
	t.Run("releases adapter, source, stream and GPU context", func(t *testing.T) {
		base, err := core.NewBaseModelRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		require.NoError(t, err)
		stream, err := base.Gpuer.Driver.CreateStream()
		require.NoError(t, err)
		a, err := NewGemma4MultimodalAdapterWithSpec(base.Gpuer.Driver, base.Gpuer.Engine, stream, tinyGemma4Provider(), tinyGemma4Spec())
		require.NoError(t, err)
		r := &Gemma4Runner{VisionBase: base, Stream: stream, Adapter: a}
		assert.NoError(t, r.Close())
	})
}

func TestGemma4Runner_projectedEmbedDim(t *testing.T) {
	t.Run("nothing loaded is an error", func(t *testing.T) {
		_, err := (&Gemma4Runner{}).projectedEmbedDim()
		require.Error(t, err)
		assert.ErrorContains(t, err, "cannot determine the embedding dimension")
	})
	t.Run("falls back to the vision tower width without an LLM config", func(t *testing.T) {
		env := newCPUEnv(t)
		a := newTinyGemma4Adapter(t, env)
		defer a.Close()
		dim, err := (&Gemma4Runner{Adapter: a}).projectedEmbedDim()
		require.NoError(t, err)
		assert.Equal(t, 6, dim, "tinyGemma4Spec projects into 6 dimensions")
	})
}

// writeTinySafetensors writes a minimal valid safetensors file plus a sibling
// config.json document and returns the safetensors path.
func writeTinySafetensors(t *testing.T, cfgDoc map[string]any) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "model.safetensors")
	require.NoError(t, os.WriteFile(path, append([]byte{2, 0, 0, 0, 0, 0, 0, 0}, []byte("{}")...), 0o644))
	if cfgDoc != nil {
		b, err := json.Marshal(cfgDoc)
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644))
	}
	return path
}

func Test_gemma4AudioSource(t *testing.T) {
	t.Run("safetensors path reads the audio block of the sibling config.json", func(t *testing.T) {
		path := writeTinySafetensors(t, gemma4AudioConfigDoc())
		provider, closer, spec, err := gemma4AudioSource(path, "")
		require.NoError(t, err)
		defer closer.Close()
		assert.NotNil(t, provider)
		assert.Equal(t, 1024, spec.HiddenDim)
		assert.Equal(t, 2560, spec.LLMHiddenDim)
	})
	t.Run("a config without an audio block is an error", func(t *testing.T) {
		doc := gemma4AudioConfigDoc()
		delete(doc, "audio_config")
		_, _, _, err := gemma4AudioSource(writeTinySafetensors(t, doc), "")
		assert.ErrorContains(t, err, "no audio tower")
	})
	t.Run("safetensors without config.json is an error", func(t *testing.T) {
		_, _, _, err := gemma4AudioSource(writeTinySafetensors(t, nil), "")
		assert.ErrorContains(t, err, "config.json")
	})
	t.Run("missing safetensors file", func(t *testing.T) {
		dir := t.TempDir()
		b, err := json.Marshal(gemma4AudioConfigDoc())
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644))
		_, _, _, err = gemma4AudioSource(filepath.Join(dir, "none.safetensors"), "")
		assert.ErrorContains(t, err, "loading audio checkpoint")
	})
	t.Run("mmproj path builds provider and spec", func(t *testing.T) {
		path, _ := syntheticGemma4MMProj(t, 64, true, nil)
		provider, closer, spec, err := gemma4AudioSource("ignored", path)
		require.NoError(t, err)
		defer closer.Close()
		assert.True(t, provider.HasTensor("model.audio_tower.layers.0.norm_out.weight"))
		assert.Equal(t, 64, spec.LLMHiddenDim)
	})
	t.Run("mmproj without an audio tower is rejected", func(t *testing.T) {
		path, _ := syntheticGemma4MMProj(t, 64, false, nil)
		_, _, _, err := gemma4AudioSource("ignored", path)
		assert.ErrorContains(t, err, "no audio encoder")
	})
	t.Run("missing mmproj file", func(t *testing.T) {
		_, _, _, err := gemma4AudioSource("ignored", filepath.Join(t.TempDir(), "none.gguf"))
		assert.Error(t, err)
	})
}

// newMediaRunner is a Gemma4Runner without an LLM around a tiny vision adapter on the CPU platform.
func newMediaRunner(t *testing.T, env *cpuEnv) *Gemma4Runner {
	t.Helper()
	a := newTinyGemma4Adapter(t, env)
	t.Cleanup(a.Close)
	return &Gemma4Runner{VisionBase: &core.BaseModelRunner{Gpuer: env.G}, Adapter: a, Stream: env.Stream}
}

// writeTestWAV writes n samples of a tone at sampleRate as a 16-bit mono WAV.
func writeTestWAV(t *testing.T, n, sampleRate int) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "clip.wav")
	f, err := os.Create(path)
	require.NoError(t, err)
	require.NoError(t, mediaaudio.WriteWAV(f, synthPCM(n), sampleRate, 1))
	require.NoError(t, f.Close())
	return path
}

func TestGemma4Runner_encodeImage(t *testing.T) {
	env := newCPUEnv(t)
	t.Run("encodes and projects a synthetic image", func(t *testing.T) {
		r := newMediaRunner(t, env)
		m, err := r.encodeImage(writeSolidPNG(t, 8, 8))
		require.NoError(t, err)
		defer env.G.Driver.Free(m.embeds)
		assert.Equal(t, gemma4ImageToken, m.token)
		assert.Positive(t, m.n)
		requireFinite(t, downloadF32(t, env.G.Driver, m.embeds, m.n*6))
	})
	t.Run("a missing image is an error", func(t *testing.T) {
		_, err := newMediaRunner(t, env).encodeImage(filepath.Join(t.TempDir(), "none.png"))
		assert.ErrorContains(t, err, "loading image")
	})
}

func TestGemma4Runner_encodeAudio(t *testing.T) {
	env := newCPUEnv(t)
	spec := tinyGemma4AudioSpec()
	withTower := func(t *testing.T) *Gemma4Runner {
		r := newMediaRunner(t, env)
		require.NoError(t, r.Adapter.AttachAudio(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(spec, false), spec))
		return r
	}
	t.Run("encodes and projects a synthetic clip", func(t *testing.T) {
		m, err := withTower(t).encodeAudio(writeTestWAV(t, 8000, 16000))
		require.NoError(t, err)
		defer env.G.Driver.Free(m.embeds)
		assert.Equal(t, gemma4AudioToken, m.token)
		assert.Equal(t, 13, m.n)
		requireFinite(t, downloadF32(t, env.G.Driver, m.embeds, m.n*spec.LLMHiddenDim))
	})
	t.Run("other sample rates are resampled", func(t *testing.T) {
		m, err := withTower(t).encodeAudio(writeTestWAV(t, 4000, 8000))
		require.NoError(t, err)
		defer env.G.Driver.Free(m.embeds)
		assert.Equal(t, 13, m.n)
	})
	t.Run("a missing clip is an error", func(t *testing.T) {
		_, err := withTower(t).encodeAudio(filepath.Join(t.TempDir(), "none.wav"))
		assert.ErrorContains(t, err, "loading audio")
	})
	t.Run("a clip shorter than a frame is an error", func(t *testing.T) {
		_, err := withTower(t).encodeAudio(writeTestWAV(t, 10, 16000))
		assert.ErrorContains(t, err, "audio encoding")
	})
	t.Run("without a tower or a source the load error surfaces", func(t *testing.T) {
		_, err := newMediaRunner(t, env).encodeAudio(writeTestWAV(t, 8000, 16000))
		assert.Error(t, err)
	})
}

func TestGemma4Runner_ensureAudio(t *testing.T) {
	env := newCPUEnv(t)
	t.Run("already attached is a no-op", func(t *testing.T) {
		r := newMediaRunner(t, env)
		spec := tinyGemma4AudioSpec()
		require.NoError(t, r.Adapter.AttachAudio(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(spec, false), spec))
		assert.NoError(t, r.ensureAudio())
		assert.Nil(t, r.audioSource, "nothing was opened")
	})
	t.Run("a missing source is an error", func(t *testing.T) {
		r := newMediaRunner(t, env)
		r.mmprojPath = filepath.Join(t.TempDir(), "none.gguf")
		assert.Error(t, r.ensureAudio())
	})
	t.Run("a tower the adapter cannot host is closed and reported", func(t *testing.T) {
		r := newMediaRunner(t, env)
		r.mmprojPath, _ = syntheticGemma4MMProj(t, 64, true, nil)
		err := r.ensureAudio()
		require.Error(t, err, "the synthetic mmproj has 16 mel bins, the extractor produces 128")
		assert.False(t, r.Adapter.SupportsAudio())
		assert.Nil(t, r.audioSource)
	})
}

func TestGemma4Runner_CreateCompletion(t *testing.T) {
	t.Run("nil runner", func(t *testing.T) {
		var r *Gemma4Runner
		_, err := r.CreateCompletion(context.Background(), "x.png", "x.wav", "hi", 4, nil, nil)
		assert.ErrorContains(t, err, "not fully initialized")
	})
	t.Run("neither image nor audio", func(t *testing.T) {
		_, err := (&Gemma4Runner{}).CreateCompletion(context.Background(), "", "", "hi", 4, nil, nil)
		assert.ErrorContains(t, err, "need an image, an audio clip")
	})
	t.Run("runner without an LLM", func(t *testing.T) {
		env := newCPUEnv(t)
		_, err := newMediaRunner(t, env).CreateCompletion(context.Background(), "x.png", "x.wav", "hi", 4, nil, nil)
		assert.ErrorContains(t, err, "not fully initialized")
	})

	t.Run("nil runner", func(t *testing.T) {
		var r *Gemma4Runner
		_, err := r.CreateCompletion(context.Background(), "x.png", "", "hi", 4, nil, nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not fully initialized")
	})
	t.Run("zero value runner", func(t *testing.T) {
		_, err := (&Gemma4Runner{}).CreateCompletion(context.Background(), "x.png", "", "hi", 4, nil, nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not fully initialized")
	})
	t.Run("runner without an LLM", func(t *testing.T) {
		env := newCPUEnv(t)
		a := newTinyGemma4Adapter(t, env)
		defer a.Close()
		r := &Gemma4Runner{VisionBase: &core.BaseModelRunner{Gpuer: env.G}, Adapter: a, Stream: env.Stream}
		_, err := r.CreateCompletion(context.Background(), "x.png", "", "hi", 4, nil, nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not fully initialized")
	})

	t.Run("nil runner", func(t *testing.T) {
		var r *Gemma4Runner
		_, err := r.CreateCompletion(context.Background(), "", "x.wav", "hi", 4, nil, nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not fully initialized")
	})
	t.Run("an empty path is refused", func(t *testing.T) {
		_, err := (&Gemma4Runner{}).CreateCompletion(context.Background(), "", "", "hi", 4, nil, nil)
		assert.ErrorContains(t, err, "need an image, an audio clip")
	})
	t.Run("runner without an LLM", func(t *testing.T) {
		env := newCPUEnv(t)
		_, err := newMediaRunner(t, env).CreateCompletion(context.Background(), "", "x.wav", "hi", 4, nil, nil)
		assert.ErrorContains(t, err, "not fully initialized")
	})
}

func TestGemma4Runner_textHiddenDim(t *testing.T) {
	t.Run("zero without an LLM", func(t *testing.T) {
		assert.Zero(t, (&Gemma4Runner{}).textHiddenDim())
	})
}
