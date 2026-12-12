package tests

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/vlm"
)

// olmocrSafetensorsDir is the HF-native olmOCR-2-7B-1025 checkpoint directory
// (config.json + model.safetensors.index.json + 4 sharded .safetensors files
// + tokenizer.json), downloaded per the model card's own instructions. Tests
// in this file skip (not fail) when it's absent, matching every other
// real-model test in this package's convention (see olmocrLLMPath in
// olmocr2_realimage_test.go).
const olmocrSafetensorsDir = "../.cache/olmOCR-2-7B-1025"

func olmocrSafetensorsAvailable(t *testing.T) string {
	t.Helper()
	shards := []string{
		"model-00001-of-00004.safetensors",
		"model-00002-of-00004.safetensors",
		"model-00003-of-00004.safetensors",
		"model-00004-of-00004.safetensors",
	}
	for _, s := range shards {
		if _, err := os.Stat(filepath.Join(olmocrSafetensorsDir, s)); err != nil {
			t.Skipf("olmOCR-2 safetensors checkpoint not fully downloaded (missing %s), skipping", s)
		}
	}
	return olmocrSafetensorsDir
}

// TODO: add comment
func TestOlmOCR2Safetensors_TextOnly_CapitalOfFrance(t *testing.T) {
	requireE2E(t)
	dir := olmocrSafetensorsAvailable(t)

	runner, err := llm.NewModelRunner(dir, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
	require.NoError(t, err, "NewModelRunner(%q)", dir)
	defer runner.Close()
	require.NotNil(t, runner.Tokenizer, "safetensors checkpoint loaded with no tokenizer")
	require.Nil(t, runner.Reader, "expected a nil GGUF Reader for a safetensors-loaded model")

	prompt := "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n" +
		"<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n" +
		"<|im_start|>assistant\n"
	toks, err := runner.Tokenizer.Encode(prompt, false, true)
	require.NoError(t, err, "Encode")
	require.NotEmpty(t, toks, "Encode produced zero tokens")

	samp := text.SamplingConfig{Temperature: 0, TopP: 1.0, RepetitionPenalty: 1.0, TopK: 1}
	outs, err := runner.GenerateBatched(context.Background(), [][]int32{toks}, samp, 32, nil, nil, nil)
	require.NoError(t, err, "GenerateBatched")
	require.Len(t, outs, 1, "expected 1 output")
	t.Logf("output: %q", outs[0])
	require.NotEmpty(t, strings.TrimSpace(outs[0]), "empty generation output")
	assert.Contains(t, outs[0], "Paris", "expected output to mention Paris")
}

// TODO: add comment
func TestOlmOCR2Safetensors_RealImage_EndToEnd(t *testing.T) {
	requireE2E(t)
	dir := olmocrSafetensorsAvailable(t)

	imgPath := "../.cache/test_mountain.jpg"
	if _, err := os.Stat(imgPath); err != nil {
		t.Skipf("test image not found at %s, skipping", imgPath)
	}

	runner, err := vlm.NewOlmOCR2RunnerFromSafetensors(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, dir)
	require.NoError(t, err, "NewOlmOCR2RunnerFromSafetensors")
	defer runner.Close()

	outs, err := runner.CreateCompletion(context.Background(), []vlm.OlmOCR2Request{{ImagePath: imgPath, UserText: "Describe this image in one sentence.", MaxTokens: 64}}, nil, nil)
	require.NoError(t, err, "CreateCompletion")
	out := outs[0]
	t.Logf("output: %q", out)
	require.NotEmpty(t, strings.TrimSpace(out), "empty generation output")
	lower := strings.ToLower(out)
	assert.Regexp(t, "mountain|landscape|hill|peak", lower, "output does not mention anything mountain/landscape-like, suggesting the model never actually saw the image: %q", out)
}
