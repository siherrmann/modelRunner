package vlm

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	mediaaudio "github.com/siherrmann/modelrunner/core/media/audio"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// answers asks the toy about media that take rows rows, which runs its towers and the decoder on them.
func answers(t *testing.T, mr *llm.ModelRunner, rows int, row llm.Row) {
	t.Helper()
	claim(t, mr, "llama") // the graph is that of the toy
	row.Prompt = "<raw>hello"
	var stats llm.BatchedStats
	out, _, err := mr.CreateCompletion(context.Background(), []llm.Row{row}, llm.CompletionOptions{Config: text.SamplingConfig{TopP: 1}, MaxTokens: 2}, nil, &stats)
	skipIfNoCompiledPath(t, err)
	require.NoError(t, err)
	assert.Equal(t, "hellohello", out[0], "the head of the toy only knows this token")
	assert.Greater(t, stats.PrefillTokens, rows, "the rows and the text around them")
}

// describes asks the toy about two images it sees with e.
func describes(t *testing.T, mr *llm.ModelRunner, e *eyes) {
	t.Helper()
	mr.Sight = newSight(mr.Gpuer, e)
	images, rows := []*mediaimage.File{openPNG(t, 24, 12), openPNG(t, 12, 12)}, 0
	for _, img := range images {
		l, err := e.layout(img.Width, img.Height)
		require.NoError(t, err)
		rows += l.Rows
	}
	answers(t, mr, rows, llm.Row{Images: images})
}

func TestDecoded(t *testing.T) {
	t.Run("a file that is no image", func(t *testing.T) {
		_, err := decoded(nil)(&mediaimage.File{Data: []byte("x"), Width: 4, Height: 2})
		assert.Error(t, err)
	})
}

func TestQwenLayout(t *testing.T) {
	p := mediaimage.Qwen2VLPreprocessConfig{PatchSize: 2, MergeSize: 2, TemporalPatchSize: 2, MinPixels: 16, MaxPixels: 1 << 20, ImageMean: []float32{0, 0, 0}, ImageStd: []float32{1, 1, 1}}
	t.Run("the rows the preprocessing makes", func(t *testing.T) {
		for _, size := range [][2]int{{24, 12}, {13, 31}, {400, 30}, {3, 3}} {
			l, err := qwenLayout(p, 100)(size[0], size[1])
			require.NoError(t, err)
			patched, err := mediaimage.PreprocessQwen2VL(resizeLongSide(mediaimage.NewImageTensor(3, size[1], size[0]), 100), p)
			require.NoError(t, err)
			assert.Equal(t, []int{patched.NumTokens(), patched.GridT, patched.GridH, patched.GridW}, []int{l.Rows, l.GridT, l.GridH, l.GridW}, "%v", size)
		}
	})
	t.Run("a strip no tower takes", func(t *testing.T) {
		_, err := qwenLayout(p, 0)(1000, 1)
		assert.ErrorContains(t, err, "aspect ratio")
	})
}

func TestQwenEncode(t *testing.T) {
	t.Run("a preprocessing that fails", func(t *testing.T) {
		_, err := qwenEncode(mediaimage.Qwen2VLPreprocessConfig{}, 0, nil)(mediaimage.NewImageTensor(3, 4, 4))
		assert.ErrorContains(t, err, "invalid config")
	})
}

func TestQwen4Eyes(t *testing.T) {
	t.Run("answers about images", func(t *testing.T) {
		mr := toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), qwenToy), "qwen4")
		e, err := qwen4Eyes(writeQwen4Checkpoint(t, t.TempDir()))
		require.NoError(t, err)
		describes(t, mr, e)
	})
	t.Run("no checkpoint", func(t *testing.T) {
		_, err := qwen4Eyes(t.TempDir())
		assert.Error(t, err)
	})
}

// writeQwen25Checkpoint writes the config and the weights of the miniature tower, with rows of width 64 for a language model of one layer.
func writeQwen25Checkpoint(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"model_type": "qwen2_5_vl", "num_hidden_layers": 1, "rope_scaling": {"mrope_section": [2, 3, 3]},
		"vision_config": {"depth": 2, "fullatt_block_indexes": [1], "hidden_act": "silu", "hidden_size": 16, "intermediate_size": 12, "num_heads": 2, "out_hidden_size": 64, "patch_size": 2, "window_size": 8}}`)
	writeTensors(t, filepath.Join(dir, "model.safetensors"), tinyQwenCanonical(2).tensors,
		map[string][]int64{"visual.blocks.0.attn.qkv.weight": {48, 16}, "visual.blocks.1.attn.qkv.weight": {48, 16}})
	return dir
}

func TestProjectorQwen25(t *testing.T) {
	path, _ := syntheticQwenMMProj(t, 2, nil)
	source := projectorQwen25(path)
	t.Run("the tower of the file", func(t *testing.T) {
		f, cfg, provider, err := source.open()
		require.NoError(t, err)
		defer f.Close()
		assert.Equal(t, 64, cfg.OutHiddenDim)
		assert.NotNil(t, provider)
	})
	mr := toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), qwenToy), "qwen2vl")
	t.Run("the language model has no split of its frequencies", func(t *testing.T) {
		_, err := source.sections(mr)
		assert.ErrorContains(t, err, "rope.dimension_sections")
	})
	t.Run("the split of the language model", func(t *testing.T) {
		withSplit(t, mr, "qwen2vl")
		got, err := source.sections(mr)
		require.NoError(t, err)
		assert.Equal(t, [2]int{2, 3}, got)
	})
}

// withSplit gives mr the metadata of a model of architecture arch with a split of the rotary frequencies.
func withSplit(t *testing.T, mr *llm.ModelRunner, arch string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "split.gguf")
	require.NoError(t, os.WriteFile(path, createTestGGUF(t, map[string]any{"general.alignment": uint64(32), arch + ".rope.dimension_sections": []uint32{2, 3, 3}}, nil), 0o644))
	own := mr.Reader
	mr.Reader = openGGUFReader(t, path)
	t.Cleanup(func() { mr.Reader = own })
}

func TestCheckpointQwen25(t *testing.T) {
	t.Run("the tower and the split of the directory", func(t *testing.T) {
		source := checkpointQwen25(writeQwen25Checkpoint(t))
		f, cfg, provider, err := source.open()
		require.NoError(t, err)
		defer f.Close()
		assert.Equal(t, *tinyQwenCfg(), *cfg)
		assert.True(t, provider.HasTensor("visual.patch_embed.proj.weight"))
		got, err := source.sections(nil)
		require.NoError(t, err)
		assert.Equal(t, [2]int{2, 3}, got)
	})
	t.Run("no checkpoint", func(t *testing.T) {
		_, _, _, err := checkpointQwen25(t.TempDir()).open()
		assert.Error(t, err)
	})
	t.Run("a checkpoint without weights", func(t *testing.T) {
		dir := writeQwen25Checkpoint(t)
		require.NoError(t, os.Remove(filepath.Join(dir, "model.safetensors")))
		_, _, _, err := checkpointQwen25(dir).open()
		assert.Error(t, err)
	})
}

func TestQwen25Eyes(t *testing.T) {
	path, _ := syntheticQwenMMProj(t, 2, nil)
	toy := func(t *testing.T) *llm.ModelRunner {
		mr := toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), qwenToy), "qwen2vl")
		withSplit(t, mr, "qwen2vl")
		return mr
	}
	for name, source := range map[string]qwen25Source{"an mmproj file": projectorQwen25(path), "a checkpoint": checkpointQwen25(writeQwen25Checkpoint(t))} {
		t.Run("answers about images with the tower of "+name, func(t *testing.T) {
			mr := toy(t)
			e, err := qwen25Eyes(source, mr)
			require.NoError(t, err)
			assert.Equal(t, [2]int{2, 3}, e.sections)
			assert.Equal(t, DEFAULT_OLM_OCR_2_PROMPT, e.prompt)
			describes(t, mr, e)
		})
	}
	t.Run("reads images as large as the model is told to", func(t *testing.T) {
		mr := toy(t)
		rows := func() int {
			e, err := qwen25Eyes(projectorQwen25(path), mr)
			require.NoError(t, err)
			l, err := e.layout(1200, 1800)
			require.NoError(t, err)
			return l.Rows
		}
		small := rows()
		mr.ImageLongSide = 1800
		assert.Greater(t, rows(), 2*small)
	})
	t.Run("no tower", func(t *testing.T) {
		_, err := qwen25Eyes(projectorQwen25(filepath.Join(t.TempDir(), "none.gguf")), toy(t))
		assert.Error(t, err)
	})
}

func TestGemma4Eyes(t *testing.T) {
	t.Run("answers about images", func(t *testing.T) {
		e, err := gemma4Eyes(writeGemma4Checkpoint(t), "")
		require.NoError(t, err)
		assert.Nil(t, e.positions)
		describes(t, toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), gemma4Toy), "gemma4"), e)
	})
	t.Run("no tower", func(t *testing.T) {
		_, err := gemma4Eyes(filepath.Join(t.TempDir(), "none.safetensors"), "")
		assert.Error(t, err)
	})
}

func TestGemma4Ears(t *testing.T) {
	path := writeGemma4Checkpoint(t)
	t.Run("answers about a clip", func(t *testing.T) {
		e, err := gemma4Ears(path, "")
		require.NoError(t, err)
		mr := toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), gemma4AudioToy), "gemma4")
		mr.Hearing = newHearing(mr.Gpuer, e)
		for name, clip := range map[string]*mediaaudio.Clip{
			"at the rate of the tower": {PCM: synthPCM(8000), SampleRate: 16000, Hash: [32]byte{1}},
			"at another rate":          {PCM: synthPCM(4000), SampleRate: 8000, Hash: [32]byte{2}},
		} {
			l, err := e.layout(len(clip.PCM), clip.SampleRate)
			require.NoError(t, err)
			assert.Equal(t, llm.MediaLayout{Open: "<|audio>", Close: "<audio|>", Rows: 13}, l, name)
			answers(t, mr, l.Rows, llm.Row{Audio: []*mediaaudio.Clip{clip}})
		}
	})
	t.Run("a clip shorter than a frame", func(t *testing.T) {
		e, err := gemma4Ears(path, "")
		require.NoError(t, err)
		_, err = e.layout(10, 16000)
		assert.ErrorContains(t, err, "too short")
	})
	t.Run("no tower", func(t *testing.T) {
		_, err := gemma4Ears(filepath.Join(t.TempDir(), "none.safetensors"), "")
		assert.Error(t, err)
	})
}

func TestPixtralEyes(t *testing.T) {
	f, _ := writePixtral(t)
	t.Run("answers about images", func(t *testing.T) {
		e, err := pixtralEyes(f.Path)
		require.NoError(t, err)
		assert.Nil(t, e.positions)
		l, err := e.layout(24, 12)
		require.NoError(t, err)
		assert.Equal(t, llm.MediaLayout{Close: "[IMG_END]", Rows: 2*4 + 1}, l)
		describes(t, toyModel(t, createSyntheticVLMLLMWith(t, t.TempDir(), mistralToy), "nemochonk"), e)
	})
	t.Run("no tower", func(t *testing.T) {
		_, err := pixtralEyes(filepath.Join(t.TempDir(), "none.gguf"))
		assert.Error(t, err)
	})
}

func TestOpenPixtral(t *testing.T) {
	t.Run("tower and images", func(t *testing.T) {
		written, _ := writePixtral(t)
		f, cfg, pre, err := openPixtral(written.Path)
		require.NoError(t, err)
		defer f.Close()
		assert.Equal(t, tinyPixtral, cfg)
		assert.Equal(t, [3]int{2, 2, 16}, [3]int{pre.PatchSize, pre.MergeSize, pre.LongestEdge})
	})
	t.Run("a tower that says too little", func(t *testing.T) {
		_, _, _, err := openPixtral(writeIdefics3MMProj(t, 12).Path)
		assert.Error(t, err)
	})
}

// writeIdefics3MMProj writes the description of a SigLIP tower without its weights.
func writeIdefics3MMProj(t *testing.T, blocks int) *mmproj.File {
	return writeSyntheticMMProj(t, map[string]any{
		"general.architecture": "clip", "general.alignment": uint64(32), "clip.has_vision_encoder": true, "clip.projector_type": "idefics3",
		"clip.vision.embedding_length": uint32(768), "clip.vision.block_count": uint32(blocks), "clip.vision.patch_size": uint32(16),
		"clip.vision.image_size": uint32(512), "clip.vision.projection_dim": uint32(64),
	}, []testTensorInfo{f32TensorInfo("v.post_ln.weight", 768)})
}

func TestIdefics3Eyes(t *testing.T) {
	f := writeIdefics3MMProj(t, 12)
	t.Run("one square for every image", func(t *testing.T) {
		e, err := idefics3Eyes(f.Path, f.Config(mmproj.VISION), 64)
		require.NoError(t, err)
		l, err := e.layout(1000, 10)
		require.NoError(t, err)
		assert.Equal(t, llm.MediaLayout{Open: "<fake_token_around_image><global-img>", Close: "<fake_token_around_image>", Rows: 64}, l)
	})
	t.Run("a file without the weights of the tower", func(t *testing.T) {
		e, err := idefics3Eyes(f.Path, f.Config(mmproj.VISION), 64)
		require.NoError(t, err)
		tw, err := e.load(newCPUEnv(t).G)
		require.NoError(t, err)
		defer tw.close()
		_, err = tw.encode(openPNG(t, 8, 8))
		assert.ErrorContains(t, err, "weights not loaded")
	})
	t.Run("another SigLIP", func(t *testing.T) {
		other := writeIdefics3MMProj(t, 27)
		_, err := idefics3Eyes(other.Path, other.Config(mmproj.VISION), 64)
		assert.ErrorContains(t, err, "27 layers")
	})
}
