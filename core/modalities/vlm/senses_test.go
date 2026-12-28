package vlm

import (
	"maps"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
	fmocks "github.com/siherrmann/modelrunner/core/formats/mocks"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// The toy language model names its five tokens like the family it plays; it always answers with token 0.
var (
	qwenToy        = []string{"<unk>", "<|image_pad|>", "<|vision_start|>", "hello", "<|vision_end|>"}
	mistralToy     = []string{"<unk>", "[IMG]", "[IMG_BREAK]", "hello", "[IMG_END]"}
	gemma4Toy      = []string{"<unk>", "<|image|>", "<|image>", "hello", "<image|>"}
	gemma4AudioToy = []string{"<unk>", "<|audio|>", "<|audio>", "hello", "<audio|>"}
	smolToy        = []string{"<unk>", "<image>", "<fake_token_around_image>", "hello", "<global-img>"}
)

// toyModel loads the toy (width 64, one layer) and lets it claim to be of architecture arch.
func toyModel(t *testing.T, path, arch string) *llm.ModelRunner {
	t.Helper()
	mr, err := llm.NewModelRunner(path, llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVBudgetBytes: 16 << 20})
	require.NoError(t, err)
	t.Cleanup(func() { _ = mr.Close() })
	mr.Tokenizer.SetBOS(3)
	claim(t, mr, arch)
	return mr
}

// claim lets mr be of architecture arch.
func claim(t *testing.T, mr *llm.ModelRunner, arch string) {
	cfg := mr.Extractor.GetModelConfig()
	cfg.Architecture = arch
	ext := fmocks.NewMockLayerWeightExtractor(t)
	ext.EXPECT().GetModelConfig().Return(cfg).Maybe()
	mr.Extractor = ext
}

// writeQwen4Checkpoint writes a tower with rows of width 64 for a language model of one layer.
func writeQwen4Checkpoint(t *testing.T, dir string) string {
	t.Helper()
	require.NoError(t, os.MkdirAll(dir, 0o755))
	cfg := tinyQwen3VL
	cfg.OutHiddenDim = 64
	writeQwen3VLTower(t, dir, cfg)
	config := strings.Replace(qwen3VLTestConfig, `"text_config": {`, `"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 1, `, 1)
	return writeQwen3VLConfig(t, dir, config, qwen3VLTestPreprocessor)
}

// writeTensors writes a safetensors file. Tensors without a shape in shapes are flat.
func writeTensors(t *testing.T, path string, tensors map[string][]float32, shapes map[string][]int64) {
	t.Helper()
	var entries []safetensors.Entry
	for name, v := range tensors {
		shape := shapes[name]
		if shape == nil {
			shape = []int64{int64(len(v))}
		}
		entries = append(entries, safetensors.Entry{Name: name, DType: "F32", Shape: shape, Data: core.Float32ToBytes(v)})
	}
	require.NoError(t, safetensors.WriteFile(path, entries))
}

// writeGemma4Checkpoint writes the towers of tinyGemma4Spec and tinyGemma4AudioSpec with rows of width 64 for a language model of one layer
// and returns the weight file.
func writeGemma4Checkpoint(t *testing.T) string {
	t.Helper()
	s, a := tinyGemma4Spec(), tinyGemma4AudioSpec()
	a.LLMHiddenDim = 64
	config := gemma4AudioConfigDoc()
	for key, value := range gemma4ConfigMap(64, s.HiddenDim, s.NumLayers, s.NumHeads, s.HeadDim, s.IntermediateSize, s.PatchSize, s.MaxSoftTokens) {
		config[key] = value
	}
	config["text_config"].(map[string]any)["num_hidden_layers"] = 1
	config["vision_config"].(map[string]any)["position_embedding_size"] = s.PositionEmbeddingSize
	for key, value := range map[string]any{"hidden_size": a.HiddenDim, "num_hidden_layers": a.NumLayers, "num_attention_heads": a.NumHeads,
		"output_proj_dims": a.OutputDim, "conv_kernel_size": a.ConvKernelSize, "subsampling_conv_channels": a.ConvChannels[:], "use_clipped_linears": false} {
		config["audio_config"].(map[string]any)[key] = value
	}
	path := writeTinySafetensors(t, config)
	tensors := tinyGemma4Provider().tensors
	tensors["model.embed_vision.embedding_projection.weight"] = detVals(64*s.HiddenDim, 3)
	maps.Copy(tensors, tinyGemma4AudioProvider(a, false).tensors)
	writeTensors(t, path, tensors, nil)
	return path
}

func TestGiveSenses(t *testing.T) {
	t.Run("a tower next to the model, found by its content", func(t *testing.T) {
		dir := t.TempDir()
		model := createSyntheticVLMLLMWith(t, dir, qwenToy)
		writeQwen4Checkpoint(t, filepath.Join(dir, "Original"))
		mr := toyModel(t, model, "qwen4")
		require.NoError(t, GiveSenses(mr, model))
		assert.NotNil(t, mr.Sight)
		assert.Nil(t, mr.Hearing)
	})
	t.Run("a model without one stays a text model", func(t *testing.T) {
		model := createSyntheticVLMLLM(t)
		mr := toyModel(t, model, "llama")
		require.NoError(t, GiveSenses(mr, model))
		assert.Nil(t, mr.Sight)
	})
	t.Run("the vocabulary has no token for images", func(t *testing.T) {
		dir := t.TempDir()
		model := createSyntheticVLMLLMIn(t, dir)
		writeQwen4Checkpoint(t, filepath.Join(dir, "Original"))
		mr := toyModel(t, model, "qwen4")
		require.NoError(t, GiveSenses(mr, model))
		assert.Nil(t, mr.Sight)
	})
	t.Run("a broken tower is reported and the next one is taken", func(t *testing.T) {
		dir := t.TempDir()
		model := createSyntheticVLMLLMWith(t, dir, qwenToy)
		require.NoError(t, os.WriteFile(filepath.Join(dir, "mmproj-vlm_llm.gguf"), []byte("x"), 0o644))
		mr := toyModel(t, model, "qwen4")
		assert.ErrorContains(t, GiveSenses(mr, model), "mmproj-vlm_llm.gguf")
		assert.Nil(t, mr.Sight)
		writeQwen4Checkpoint(t, filepath.Join(dir, "Original"))
		assert.NoError(t, GiveSenses(mr, model))
		assert.NotNil(t, mr.Sight)
	})
	t.Run("rows of another width", func(t *testing.T) {
		mr := toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), gemma4Toy), "gemma4")
		path, _ := syntheticGemma4MMProj(t, 32, false, nil)
		require.NoError(t, giveSenses(mr, []string{path}))
		assert.Nil(t, mr.Sight)
	})
	t.Run("each sense needs its token in the vocabulary", func(t *testing.T) {
		checkpoint := filepath.Dir(writeGemma4Checkpoint(t))
		sees := toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), gemma4Toy), "gemma4")
		require.NoError(t, giveSenses(sees, []string{checkpoint}))
		assert.NotNil(t, sees.Sight)
		assert.Nil(t, sees.Hearing)
		hears := toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), gemma4AudioToy), "gemma4")
		require.NoError(t, giveSenses(hears, []string{checkpoint}))
		assert.Nil(t, hears.Sight)
		assert.NotNil(t, hears.Hearing)
	})
	t.Run("no model", func(t *testing.T) {
		assert.Error(t, giveSenses(nil, nil))
		assert.Error(t, giveSenses(&llm.ModelRunner{}, nil))
	})
}

func TestGiveSensesFrom(t *testing.T) {
	mr := toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), qwenToy), "qwen4")
	t.Run("a tower of another model", func(t *testing.T) {
		path, _ := syntheticGemma4MMProj(t, 64, false, nil)
		assert.ErrorContains(t, GiveSensesFrom(mr, path), "no tower for this model")
	})
	t.Run("nothing there", func(t *testing.T) {
		assert.Error(t, GiveSensesFrom(mr, filepath.Join(t.TempDir(), "none.gguf")))
	})
	t.Run("the tower of the model", func(t *testing.T) {
		require.NoError(t, GiveSensesFrom(mr, writeQwen4Checkpoint(t, t.TempDir())))
		assert.NotNil(t, mr.Sight)
	})
}

func TestTowerPaths(t *testing.T) {
	dir := t.TempDir()
	touch := func(name string) string {
		path := filepath.Join(dir, name)
		require.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
		require.NoError(t, os.WriteFile(path, nil, 0o644))
		return path
	}
	model := touch("olmOCR-2-7B-Q4.gguf")
	other, own := touch("mmproj-Gemma-4-F16.gguf"), touch("mmproj-olmOCR-2-7B-F16.gguf")
	checkpoint := filepath.Dir(touch("olmOCR/config.json"))
	touch("notes/readme.txt")
	t.Run("files and checkpoints next to a model, the closest name first", func(t *testing.T) {
		assert.Equal(t, []string{own, checkpoint, other}, towerPaths(model))
	})
	t.Run("a checkpoint has its own", func(t *testing.T) {
		assert.Equal(t, []string{checkpoint}, towerPaths(checkpoint))
		assert.Equal(t, []string{checkpoint}, towerPaths(filepath.Join(checkpoint, "config.json")))
	})
	t.Run("no model", func(t *testing.T) { assert.Empty(t, towerPaths(filepath.Join(dir, "none.gguf"))) })
}

func TestIsCheckpoint(t *testing.T) {
	t.Run("a directory with a config", func(t *testing.T) {
		dir := t.TempDir()
		assert.False(t, isCheckpoint(dir))
		writeConfigJSON(t, dir, "{}")
		assert.True(t, isCheckpoint(dir))
	})
}

func TestCommonPrefix(t *testing.T) {
	for name, c := range map[string]struct {
		a, b string
		want int
	}{"none": {"a", "b", 0}, "some": {"abc", "abd", 2}, "all": {"ab", "abc", 2}} {
		t.Run(name, func(t *testing.T) { assert.Equal(t, c.want, commonPrefix(c.a, c.b)) })
	}
}

func TestOpenSenses(t *testing.T) {
	mr := toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), gemma4Toy), "gemma4")
	t.Run("a file and a directory", func(t *testing.T) {
		path, _ := syntheticGemma4MMProj(t, 64, false, nil)
		for _, at := range []string{path, filepath.Dir(writeGemma4Checkpoint(t))} {
			got, err := openSenses(at, mr)
			require.NoError(t, err)
			assert.NotNil(t, got.eyes)
		}
	})
}

func TestOpenProjector(t *testing.T) {
	mr := toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), qwenToy), "qwen4")
	t.Run("the towers of every family, only for its architecture", func(t *testing.T) {
		gemma, _ := syntheticGemma4MMProj(t, 64, true, nil)
		mistral, _ := writePixtral(t)
		for arch, path := range map[string]string{"gemma4": gemma, "llama": writeIdefics3MMProj(t, 12).Path, "nemochonk": mistral.Path} {
			claim(t, mr, arch)
			got, err := openProjector(path, mr)
			require.NoError(t, err, arch)
			assert.Equal(t, 64, got.eyes.width, arch)
			assert.Equal(t, arch == "gemma4", got.ears != nil, arch)
			claim(t, mr, "flint")
			got, err = openProjector(path, mr)
			assert.NoError(t, err)
			assert.Equal(t, senses{}, got, "not a tower for this architecture")
		}
	})
	t.Run("a tower that lacks something is reported", func(t *testing.T) {
		qwen, _ := syntheticQwenMMProj(t, 2, nil)
		claim(t, mr, "qwen2vl")
		_, err := openProjector(qwen, mr)
		assert.ErrorContains(t, err, "rope.dimension_sections", "the toy has no split of its frequencies")
	})
	t.Run("rows of another width", func(t *testing.T) {
		path, _ := syntheticGemma4MMProj(t, 32, true, nil)
		claim(t, mr, "gemma4")
		got, err := openProjector(path, mr)
		assert.NoError(t, err)
		assert.Equal(t, senses{}, got)
	})
	t.Run("no file", func(t *testing.T) {
		_, err := openProjector(filepath.Join(t.TempDir(), "none.gguf"), mr)
		assert.Error(t, err)
	})
}

func TestOpenCheckpoint(t *testing.T) {
	mr := toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), qwenToy), "qwen4")
	config := func(json string) string { d := t.TempDir(); writeConfigJSON(t, d, json); return d }
	for name, path := range map[string]string{
		"a text checkpoint":           config(`{"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 1}}`),
		"a text checkpoint with null": config(`{"model_type": "qwen4_moe", "vision_config": null, "num_hidden_layers": 1}`),
		"another size of the family":  config(`{"model_type": "qwen4_moe", "vision_config": {}, "text_config": {"num_hidden_layers": 9}}`),
		"another family":              config(`{"model_type": "gemma4", "vision_config": {}, "audio_config": {}, "text_config": {"num_hidden_layers": 1}}`),
		"a family without a tower":    config(`{"model_type": "mllama", "vision_config": {}, "text_config": {"num_hidden_layers": 1}}`),
	} {
		t.Run(name, func(t *testing.T) {
			got, err := openCheckpoint(path, mr)
			assert.NoError(t, err)
			assert.Equal(t, senses{}, got)
		})
	}
	t.Run("the towers of every family", func(t *testing.T) {
		for arch, dir := range map[string]string{"qwen4": writeQwen4Checkpoint(t, t.TempDir()), "qwen2vl": writeQwen25Checkpoint(t), "gemma4": filepath.Dir(writeGemma4Checkpoint(t))} {
			claim(t, mr, arch)
			got, err := openCheckpoint(dir, mr)
			require.NoError(t, err, arch)
			assert.Equal(t, 64, got.eyes.width, arch)
			assert.Equal(t, arch == "gemma4", got.ears != nil, arch)
		}
	})
	t.Run("a broken config", func(t *testing.T) {
		_, err := openCheckpoint(config("{"), mr)
		assert.ErrorContains(t, err, "config.json")
		_, err = openCheckpoint(t.TempDir(), mr)
		assert.Error(t, err)
	})
}

func TestIsArch(t *testing.T) {
	for arch, want := range map[string]bool{"gemma4": true, "Gemma-4-A": true, "gemma2": false, "": false} {
		t.Run(arch, func(t *testing.T) { assert.Equal(t, want, isArch(formats.ModelConfig{Architecture: arch}, "gemma4")) })
	}
}
