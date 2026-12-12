package closeleak

// Every model pipeline of the modelrunner gives its device memory back in Close: load, run, Close, Close again, three cycles per component with
// the device memory in use read through a long-lived probe handle (AllocatedMemoryReporter). Real local checkpoints, GPU platform: CODER_E2E=1 (a
// component whose checkpoint is not in .cache is skipped).

import (
	"context"
	"math"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/modalities/audio"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion"
	"github.com/siherrmann/modelrunner/core/modalities/embed"
	"github.com/siherrmann/modelrunner/core/modalities/extract"
	"github.com/siherrmann/modelrunner/core/modalities/rerank"
	"github.com/siherrmann/modelrunner/core/modalities/segment"
	"github.com/siherrmann/modelrunner/core/modalities/tts"
)

// cache is the model folder: the modelrunner's .cache.
const cache = "../../.cache/"

// need returns the path of p in the .cache, or skips naming the missing file.
func need(t *testing.T, p string) string {
	t.Helper()
	if _, err := os.Stat(cache + p); err != nil {
		t.Skipf("no %s: %v", cache+p, err)
	}
	return cache + p
}

type probe struct {
	mr backend.AllocatedMemoryReporter
}

func (p probe) usedKiB() int64 { return p.mr.AllocatedMemory() >> 10 }

// cycles loads a component five times. The first two cycles pay one-time process-level driver costs (module load, BLAS init, allocator
// quanta of 64 MiB; 0-140 MiB in total), so cycle 2 sets the reference: after Close the memory of cycles 3-5 must return to the level after
// cycle 2 (72 MiB: one 64 MiB allocator quantum of the Windows driver, which flickers between runs), i.e. a component that leaks 50-100 MiB per load fails after three more cycles.
func cycles(t *testing.T, pr probe, name string, load func(t *testing.T) (run func(), closeFn func())) {
	t.Helper()
	start := pr.usedKiB()
	var ref int64
	for i := 0; i < 5; i++ {
		run, closeFn := load(t)
		run()
		loaded := pr.usedKiB()
		closeFn()
		closeFn() // a second Close is harmless
		a := pr.usedKiB()
		if i == 1 {
			ref = a
		}
		t.Logf("WF %s cycle %d: loaded %d MiB in use, in use after Close %+d MiB vs start (%+d MiB vs cycle 2)", name, i+1, (loaded-start)>>10, (a-start)>>10, func() int64 {
			if i < 1 {
				return 0
			}
			return (a - ref) >> 10
		}())
		if i > 1 {
			assert.LessOrEqual(t, math.Abs(float64(a-ref)), float64(72<<10), "%s: cycle %d does not return to the level of cycle 2", name, i+1)
		}
	}
}

func setup(t *testing.T) probe {
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real-model scenario: set CODER_E2E=1")
	}
	g, err := gpuer.New(gpuer.PLATFORM_AUTO)
	if err != nil {
		t.Skipf("no GPU: %v", err)
	}
	t.Cleanup(func() { _ = g.Close() })
	mr, ok := g.Driver.(backend.AllocatedMemoryReporter)
	if !ok {
		t.Skipf("driver %T reports no allocated device memory", g.Driver)
	}
	return probe{mr}
}

func TestCloseLeakEmbedGemma2(t *testing.T) {
	pr := setup(t)
	dir := need(t, "embeddinggemma-2")
	cycles(t, pr, "embed (EmbeddingGemma 2)", func(t *testing.T) (func(), func()) {
		p := embed.NewEmbedPipeline(gpuer.PLATFORM_AUTO, dir)
		return func() {
			_, err := p.CreateEmbedding(context.Background(), embed.EmbedInput{Texts: []string{"hello world", "the capital of France"}})
			require.NoError(t, err)
		}, func() { _ = p.Close() }
	})
}

func TestCloseLeakEmbedMiniLM(t *testing.T) {
	pr := setup(t)
	dir := need(t, "grapher-models/all-MiniLM-L6-v2")
	cycles(t, pr, "embed (MiniLM, encoder)", func(t *testing.T) (func(), func()) {
		p := embed.NewEmbedPipeline(gpuer.PLATFORM_AUTO, dir)
		return func() {
			_, err := p.CreateEmbedding(context.Background(), embed.EmbedInput{Texts: []string{"hello world", "the capital of France"}})
			require.NoError(t, err)
		}, func() { _ = p.Close() }
	})
}

func TestCloseLeakRerank(t *testing.T) {
	pr := setup(t)
	dir := need(t, "grapher-models/ms-marco-MiniLM-L6-v2")
	cycles(t, pr, "rerank (ms-marco MiniLM)", func(t *testing.T) (func(), func()) {
		p := rerank.NewRerankPipeline(gpuer.PLATFORM_AUTO, dir)
		return func() {
			_, err := p.CreateRanking(context.Background(), rerank.RerankInput{Query: "capital of France", Documents: []string{"Paris is the capital.", "Bananas are yellow."}})
			require.NoError(t, err)
		}, func() { _ = p.Close() }
	})
}

func TestCloseLeakExtract(t *testing.T) {
	pr := setup(t)
	dir := need(t, "grapher-models/gliner-small-v2.1")
	cycles(t, pr, "extract (GLiNER small)", func(t *testing.T) (func(), func()) {
		p := extract.NewExtractPipeline(gpuer.PLATFORM_AUTO, dir)
		return func() {
			_, err := p.CreateExtraction(context.Background(), extract.ExtractInput{Texts: []string{"Marie Curie worked in Paris."}, Labels: []string{"person", "city"}, Threshold: 0.3})
			require.NoError(t, err)
		}, func() { _ = p.Close() }
	})
}

func TestCloseLeakSegment(t *testing.T) {
	pr := setup(t)
	dir := need(t, "grapher-models/sat-3l-sm")
	cycles(t, pr, "segment (SaT 3l)", func(t *testing.T) (func(), func()) {
		p := segment.NewSegmentPipeline(gpuer.PLATFORM_AUTO, dir)
		return func() {
			_, err := p.CreateSegmentation(context.Background(), segment.SegmentInput{Text: "This is one sentence. Here is another one.", Threshold: 0.5})
			require.NoError(t, err)
		}, func() { _ = p.Close() }
	})
}

func TestCloseLeakAudioSTT(t *testing.T) {
	pr := setup(t)
	model := need(t, "nemotron-3.5-asr-streaming-0.6b/model.q8_0.gguf")
	cycles(t, pr, "audio STT (Nemotron)", func(t *testing.T) (func(), func()) {
		p := audio.NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_AUTO, model)
		require.NotNil(t, p.Runner)
		return func() {
			pcm := make([]float32, 16000*2)
			for i := range pcm {
				pcm[i] = float32(math.Sin(float64(i)*0.05)) * 0.1
			}
			_, err := p.Run(context.Background(), audio.AudioInput{PCM: pcm, Task: "stt", ModelPath: model})
			require.NoError(t, err)
		}, func() { _ = p.Close() }
	})
}

func TestCloseLeakAudioParakeet(t *testing.T) {
	pr := setup(t)
	model := need(t, "parakeet-ctc-0.6b-q4_k.gguf")
	cycles(t, pr, "audio STT (Parakeet CTC)", func(t *testing.T) (func(), func()) {
		p := audio.NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_AUTO, model)
		require.NotNil(t, p.Runner)
		return func() {
			pcm := make([]float32, 16000*2)
			for i := range pcm {
				pcm[i] = float32(math.Sin(float64(i)*0.05)) * 0.1
			}
			_, err := p.Run(context.Background(), audio.AudioInput{PCM: pcm, Task: "stt", ModelPath: model})
			require.NoError(t, err)
		}, func() { _ = p.Close() }
	})
}

func TestCloseLeakTTS(t *testing.T) {
	pr := setup(t)
	dir := need(t, "pocket-tts")
	cycles(t, pr, "tts (pocket-tts)", func(t *testing.T) (func(), func()) {
		s, err := tts.NewSynthesizer(dir, gpuer.PLATFORM_AUTO)
		require.NoError(t, err)
		return func() {
			ch, _, err := s.CreateSpeech(context.Background(), "Hello.", tts.Options{})
			require.NoError(t, err)
			for range ch {
			}
		}, func() { _ = s.Close() }
	})
}

func TestCloseLeakDiffusionTinySD(t *testing.T) {
	pr := setup(t)
	model := need(t, "segmind_tiny-sd-q4_K.gguf")
	cycles(t, pr, "diffusion (tiny-sd)", func(t *testing.T) (func(), func()) {
		r, err := diffusion.NewTextToImagePipelineWithModel(model, gpuer.PLATFORM_AUTO)
		require.NoError(t, err)
		return func() {
			_, err := r.GenerateImageWithSeed(context.Background(), "a mountain", 64, 64, 2, 1.0, 7)
			require.NoError(t, err)
		}, func() { _ = r.Close() }
	})
}
