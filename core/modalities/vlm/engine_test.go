package vlm

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/siherrmann/gpuer"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	SMOLVLM_LLM_PATH    = "../../../.cache/SmolVLM-256M-Instruct-Q8_0.gguf"
	SMOLVLM_MMPROJ_PATH = "../../../.cache/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"
)

func TestNewVisionLanguageRunner(t *testing.T) {
	t.Run("a missing language model is an error", func(t *testing.T) {
		dir := t.TempDir()
		r, err := NewVisionLanguageRunner(llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, filepath.Join(dir, "absent.gguf"), filepath.Join(dir, "mmproj.gguf"))
		require.Error(t, err)
		assert.ErrorContains(t, err, "SmolVLM language model")
		assert.Nil(t, r)
	})
	t.Run("a missing projector is an error", func(t *testing.T) {
		llmPath := createSyntheticVLMLLM(t)
		r, err := NewVisionLanguageRunner(llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, llmPath, filepath.Join(t.TempDir(), "mmproj.gguf"))
		require.Error(t, err)
		assert.ErrorContains(t, err, "SmolVLM projector")
		assert.Nil(t, r)
	})
}

func Test_newVisionLanguageRunner(t *testing.T) {
	t.Run("defaults match SmolVLM", func(t *testing.T) {
		r, err := newVisionLanguageRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		require.NoError(t, err)
		require.NotNil(t, r)
		defer r.Close()
		assert.Equal(t, 512, r.VisionWidth)
		assert.Equal(t, 512, r.VisionH)
		assert.Equal(t, 16, r.PatchSize)
		assert.Equal(t, 576, r.HiddenDim)
		assert.Equal(t, 768, r.VisionDim)
		assert.NotNil(t, r.Spec)
		assert.NotNil(t, r.Base)
	})
	t.Run("wires driver engine and pool", func(t *testing.T) {
		r, err := newVisionLanguageRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		require.NoError(t, err)
		defer r.Close()
		assert.NotNil(t, r.Driver)
		assert.NotNil(t, r.Engine)
		assert.NotNil(t, r.BufferPool)
	})
}

func TestVisionLanguageRunner_gpuCtx(t *testing.T) {
	r, _ := newSyntheticVLMRunner(t)
	ctx := r.gpuCtx()
	assert.Equal(t, r.Driver, ctx.Driver)
	assert.Equal(t, r.Stream, ctx.Stream)
	assert.Equal(t, r.BufferPool, ctx.BufferPool)
	assert.Nil(t, ctx.Weights)
}

func TestVisionLanguageRunner_CreateCompletion(t *testing.T) {
	t.Run("requires driver and engine", func(t *testing.T) {
		_, err := (&VisionLanguageRunner{}).CreateCompletion(context.Background(), "x.png", "hi", 4, nil, nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "requires active GPUDriver")
	})

	t.Run("missing image file", func(t *testing.T) {
		r, _ := newSyntheticVLMRunner(t)
		_, err := r.CreateCompletion(context.Background(), filepath.Join(t.TempDir(), "non_existent.png"), "Describe", 16, nil, nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "failed to load image")
	})

	t.Run("nil LLM runner is an error", func(t *testing.T) {
		r, imgPath := newSyntheticVLMRunner(t)
		require.NoError(t, r.LLMRunner.Close())
		r.LLMRunner = nil
		r.VisionEncoder, r.Projector = nil, nil
		_, err := r.CreateCompletion(context.Background(), imgPath, "Describe", 4, nil, nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "LLMRunner is nil")
	})

	t.Run("full synthetic pipeline streams tokens", func(t *testing.T) {
		r, imgPath := newSyntheticVLMRunner(t)
		var streamed []string
		out, err := r.CreateCompletion(context.Background(), imgPath, "<user> Describe this <image> for me <assistant>", 2, func(s string) {
			streamed = append(streamed, s)
		}, nil)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.LessOrEqual(t, len(streamed), 2)
		assert.Equal(t, strings.Join(streamed, ""), out)
	})

	t.Run("non positive maxTokens falls back to default", func(t *testing.T) {
		r, imgPath := newSyntheticVLMRunner(t)
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		_, err := r.CreateCompletion(ctx, imgPath, "hello", 0, nil, nil)
		skipIfNoCompiledPath(t, err)
		// either completes or is cut by the context; it must not reject maxTokens <= 0
		if err != nil {
			assert.NotContains(t, err.Error(), "maxTokens")
		}
	})

	t.Run("real SmolVLM describes real images", func(t *testing.T) {
		requireE2E(t)
		for _, p := range []string{SMOLVLM_LLM_PATH, SMOLVLM_MMPROJ_PATH, "../../../.cache/test_mountain.jpg", "../../../.cache/test_document.png"} {
			if _, err := os.Stat(p); err != nil {
				t.Skipf("%s not available: %v", p, err)
			}
		}
		if _, err := gpuer.New(gpuer.PLATFORM_AUTO); err != nil {
			t.Skipf("no GPU platform: %v", err)
		}
		r, err := NewVisionLanguageRunner(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, SMOLVLM_LLM_PATH, SMOLVLM_MMPROJ_PATH)
		require.NoError(t, err)
		defer r.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancel()

		out, err := r.CreateCompletion(ctx, "../../../.cache/test_mountain.jpg", "Describe this image.", 48, nil, nil)
		require.NoError(t, err)
		assert.Contains(t, strings.ToLower(out), "mountain")

		out, err = r.CreateCompletion(ctx, "../../../.cache/test_document.png", "What text is written in this image?", 40, nil, nil)
		require.NoError(t, err)
		assert.Contains(t, strings.ToLower(out), "quarterly report")
	})
}

func TestVisionLanguageRunner_Close(t *testing.T) {
	t.Run("empty runner", func(t *testing.T) {
		assert.NoError(t, (&VisionLanguageRunner{}).Close())
	})
	t.Run("clears the buffer pool", func(t *testing.T) {
		env := newCPUEnv(t)
		pool := gkvcache.NewBufferPool(env.G.Driver)
		r := &VisionLanguageRunner{BufferPool: pool}
		assert.NoError(t, r.Close())
	})
	t.Run("closes the LLM runner", func(t *testing.T) {
		r, _ := newSyntheticVLMRunner(t)
		assert.NoError(t, r.Close())
	})
}

func TestVisionLanguageRunner_encodeSmolVLMPrompt(t *testing.T) {
	t.Run("nil runner and missing LLM", func(t *testing.T) {
		var nilRunner *VisionLanguageRunner
		_, ok := nilRunner.encodeSmolVLMPrompt("x", 2)
		assert.False(t, ok)
		_, ok = (&VisionLanguageRunner{}).encodeSmolVLMPrompt("x", 2)
		assert.False(t, ok)
	})
	t.Run("tokenizer without image tokens is not usable", func(t *testing.T) {
		r, _ := newSyntheticVLMRunner(t)
		ids, ok := r.encodeSmolVLMPrompt("hello", 2)
		assert.False(t, ok)
		assert.Nil(t, ids)
	})
	t.Run("real SmolVLM tokenizer produces the reference ids", func(t *testing.T) {
		if _, err := os.Stat(SMOLVLM_LLM_PATH); err != nil {
			t.Skipf("SmolVLM weights not available at %s: %v", SMOLVLM_LLM_PATH, err)
		}
		reader, err := gguf.ParseFileWithDirectDisk(SMOLVLM_LLM_PATH, false)
		require.NoError(t, err)
		defer reader.Close()
		tk, err := llm.LoadTokenizer(reader)
		require.NoError(t, err)

		r := &VisionLanguageRunner{LLMRunner: &llm.ModelRunner{Tokenizer: tk}}
		got, ok := r.encodeSmolVLMPrompt("Describe this image.", 2)
		require.True(t, ok)
		want := []int{
			1, 11126, 42,
			49189, 49152, 49190, 49190, 49189,
			37964, 451, 2443, 30,
			49279, 198, 9519, 9531, 42,
		}
		assert.Equal(t, want, got)
	})
}
