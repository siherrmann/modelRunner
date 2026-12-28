package tests

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	mediaAudio "github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/vlm"
)

// requireE2E skips the calling test unless CODER_E2E=1. Every test in this
// folder loads real checkpoints and/or a real GPU backend, so each one starts
// with this guard; model-file existence checks follow in the test itself.
func requireE2E(t testing.TB) {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoints and a real backend: set CODER_E2E=1")
	}
}

// cachedModelPath returns the path of a checkpoint in the repo .cache folder
// and skips the calling test when the file is missing.
func cachedModelPath(t testing.TB, name string) string {
	t.Helper()
	p := filepath.Join("..", ".cache", name)
	if st, err := os.Stat(p); err != nil || st.Size() <= 1<<20 {
		t.Skipf("model file %s not present or a placeholder: %v", p, err)
	}
	return p
}

// QWEN_HYBRID_MODEL is the Qwen3.5/3.8 hybrid (Gated DeltaNet) checkpoint of
// the .cache folder, GEMMA_MODEL the Gemma 4 one.
const (
	QWEN_HYBRID_MODEL = "Qwen3.8-27B-Q4_0.gguf"
	GEMMA_MODEL       = "gemma-4-E4B-it-Q4_K_M.gguf"
)

// SPEECH_SNIPPET is the speech recording the repository carries as a test
// fixture.
const SPEECH_SNIPPET = "../core/media/audio/testdata/speech_snippet.mp3"

// greedy is plain greedy decoding without a repetition penalty.
var greedy = text.SamplingConfig{TopP: 1, RepetitionPenalty: 1, TopK: 1}

// completeOne completes one prompt, formatted by the chat template of the
// model, and returns its text; stats (may be nil) gets what the call cost.
func completeOne(ctx context.Context, mr *llm.ModelRunner, prompt string, o llm.CompletionOptions, stats *llm.BatchedStats) (string, error) {
	out, _, err := mr.CreateCompletion(ctx, []llm.Row{{Prompt: prompt}}, o, nil, stats)
	if err != nil {
		return "", err
	}
	return out[0], nil
}

// newMelProcessor is a 16 kHz log-mel processor of nMels bands wired to the CPU engine: the front end has no host
// path, every Process call runs on an engine.
func newMelProcessor(t *testing.T, nMels int) *mediaAudio.AudioProcessor {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	t.Cleanup(func() { g.Close() })
	stream, err := g.Driver.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { g.Driver.DestroyStream(stream) })
	ap := mediaAudio.NewAudioProcessor(16000, nMels, 512, 160)
	ap.UseGPU(g.Engine, backend.DriverContext{Driver: g.Driver, Stream: stream})
	return ap
}

// sensing loads the model at path with its towers: those of tower, or with ""
// those that lie next to it.
func sensing(t *testing.T, path, tower string, o llm.RunnerOptions) *llm.ModelRunner {
	t.Helper()
	r, err := llm.NewModelRunner(path, o)
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	if tower == "" {
		require.NoError(t, vlm.GiveSenses(r, path))
	} else {
		require.NoError(t, vlm.GiveSensesFrom(r, tower))
	}
	return r
}

// ask is what r greedily answers to prompt about an image and an audio clip
// ("" for none).
func ask(t *testing.T, r *llm.ModelRunner, img, clip, prompt string, maxTokens int) (string, llm.BatchedStats) {
	t.Helper()
	row := llm.Row{Prompt: prompt}
	if img != "" {
		f, err := image.OpenFile(img)
		require.NoError(t, err)
		row.Images = []*image.File{f}
	}
	if clip != "" {
		c, err := mediaAudio.OpenClip(clip)
		require.NoError(t, err)
		row.Audio = []*mediaAudio.Clip{c}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	var st llm.BatchedStats
	out, _, err := r.CreateCompletion(ctx, []llm.Row{row}, llm.CompletionOptions{MaxTokens: maxTokens, Config: greedy}, nil, &st)
	require.NoError(t, err)
	t.Logf("answer: %q", out[0])
	return out[0], st
}
