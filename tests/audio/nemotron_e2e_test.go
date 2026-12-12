package audio_test

// Real-checkpoint end-to-end checks of the Nemotron 3.5 ASR streaming path:
// one-shot versus cache-aware streaming transcripts on a real recording, and
// an opt-in LibriSpeech word-error-rate harness. These need the real GGUF
// checkpoint and a speech recording, so they are skipped unless CODER_E2E=1
// and both files exist. The LibriSpeech part skips when its references are missing.

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/core"
	mediaudio "github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/modalities/audio"
)

const (
	checkpointPath = "../../.cache/nemotron-3.5-asr-streaming-0.6b/model.q8_0.gguf"
	speechWAV      = "../../.cache/speech.wav"
	libriDir       = "../../.cache/librispeech"
)

func wordEditDistance(a, b string) int {
	aw, bw := strings.Fields(a), strings.Fields(b)
	prev := make([]int, len(bw)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(aw); i++ {
		cur := make([]int, len(bw)+1)
		cur[0] = i
		for j := 1; j <= len(bw); j++ {
			if aw[i-1] == bw[j-1] {
				cur[j] = prev[j-1]
			} else {
				cur[j] = 1 + min(prev[j-1], min(prev[j], cur[j-1]))
			}
		}
		prev = cur
	}
	return prev[len(bw)]
}

func assertTranscriptsMatchClosely(t *testing.T, want, got string, maxWordErrorRate float64) {
	t.Helper()
	dist := wordEditDistance(want, got)
	wantWords := len(strings.Fields(want))
	maxEdits := int(math.Ceil(maxWordErrorRate * float64(wantWords)))
	if maxEdits < 1 {
		maxEdits = 1
	}
	assert.LessOrEqualf(t, dist, maxEdits,
		"streamed transcript diverges from the one-shot ground truth by %d word-level edits out of %d words (allowed: %d, %.0f%% WER)\nwant: %q\ngot:  %q",
		dist, wantWords, maxEdits, maxWordErrorRate*100, want, got)
}

func e2ePipeline(t *testing.T) *audio.AudioPipeline {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("set CODER_E2E=1 to run real-checkpoint checks")
	}
	if _, err := os.Stat(checkpointPath); err != nil {
		t.Skipf("no real nemotron checkpoint at %s: %v", checkpointPath, err)
	}
	if _, err := os.Stat(speechWAV); err != nil {
		t.Skipf("no test recording at %s: %v", speechWAV, err)
	}
	ap := audio.NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_AUTO, checkpointPath)
	if ap.Runner == nil || ap.Runner.Driver == nil || ap.Runner.RNNT == nil {
		ap.Close()
		t.Skip("no real GPU platform available, or checkpoint did not load as RNNT")
	}
	return ap
}

func streamCacheAware(t *testing.T, ap *audio.AudioPipeline, pcm []float32, chunkSamples, margin int) string {
	t.Helper()
	ctx := context.Background()
	spec := ap.Runner.Spec.Audio

	gctx := core.GPUContext{Driver: ap.Runner.Driver}
	state, err := audio.NewNemotronCacheAwareStreamState(gctx, spec.BlankID, len(ap.Runner.RNNT.Layers), spec.EncoderDim, spec.ConvKernelSize)
	require.NoError(t, err)
	defer state.Close(gctx)

	mels, err := mediaudio.NewMelStream(ap.Processor)
	require.NoError(t, err)
	var got string
	for pos := 0; pos < len(pcm); pos += chunkSamples {
		end := pos + chunkSamples
		isFinal := false
		if end >= len(pcm) {
			end = len(pcm)
			isFinal = true
		}
		newMel, err := mels.Feed(ctx, pcm[pos:end], isFinal)
		require.NoError(t, err)
		newText, err := ap.Runner.StreamChunk(ctx, newMel, state, isFinal, "en", margin)
		require.NoError(t, err)
		got += newText
		if end >= len(pcm) {
			break
		}
	}
	return got
}

var libriNorm = regexp.MustCompile(`[^a-z' ]+`)

func libriClean(s string) string {
	return strings.Join(strings.Fields(libriNorm.ReplaceAllString(strings.ToLower(s), " ")), " ")
}

func TestNemotronE2E(t *testing.T) {
	t.Run("streamed transcript matches the one-shot transcript", func(t *testing.T) {
		ap := e2ePipeline(t)
		defer ap.Close()
		ctx := context.Background()

		pcm, sampleRate, err := mediaudio.ReadWAVFile(speechWAV)
		require.NoError(t, err)
		require.Equal(t, 16000, sampleRate, "test recording must already be 16kHz")

		ap.Processor.Compand = false
		ap.Processor.RMSNormalizeTarget = 0

		melRes, err := ap.Processor.Process(ctx, pcm)
		require.NoError(t, err)
		wantText, err := ap.Runner.Run(ctx, melRes.([][]float32), "en")
		require.NoError(t, err)
		require.NotEmpty(t, wantText, "sanity: the one-shot ground truth itself must not be empty")

		gotText := streamCacheAware(t, ap, pcm, sampleRate, audio.NEMOTRON_FINALIZATION_MARGIN_FRAMES)
		t.Logf("one-shot: %q", wantText)
		t.Logf("streamed: %q", gotText)
		assertTranscriptsMatchClosely(t, wantText, gotText, 0.25)
	})

	t.Run("a short recording streams to the same transcript", func(t *testing.T) {
		ap := e2ePipeline(t)
		defer ap.Close()
		ctx := context.Background()

		fullPCM, sampleRate, err := mediaudio.ReadWAVFile(speechWAV)
		require.NoError(t, err)
		require.Equal(t, 16000, sampleRate, "test recording must already be 16kHz")
		const shortSamples = 98304
		require.Greater(t, len(fullPCM), shortSamples)
		pcm := fullPCM[:shortSamples]

		ap.Processor.Compand = false
		ap.Processor.RMSNormalizeTarget = 0

		melRes, err := ap.Processor.Process(ctx, pcm)
		require.NoError(t, err)
		wantText, err := ap.Runner.Run(ctx, melRes.([][]float32), "en")
		require.NoError(t, err)

		gotText := streamCacheAware(t, ap, pcm, sampleRate, audio.NEMOTRON_FINALIZATION_MARGIN_FRAMES)
		assert.NotEmpty(t, gotText, "a real ~6s recording with real speech must not stream back an empty transcript")
		assertTranscriptsMatchClosely(t, wantText, gotText, 0.15)
	})

	t.Run("LibriSpeech word error rate", func(t *testing.T) {
		raw, err := os.ReadFile(filepath.Join(libriDir, "refs.json"))
		if err != nil {
			t.Skipf("no LibriSpeech references at %s: %v", libriDir, err)
		}
		refs := map[string]string{}
		require.NoError(t, json.Unmarshal(raw, &refs))
		ids := make([]string, 0, len(refs))
		for k := range refs {
			ids = append(ids, k)
		}
		sort.Strings(ids)

		ap := e2ePipeline(t)
		defer ap.Close()
		ctx := context.Background()

		var eOne, eStream, nWords int
		for _, id := range ids {
			pcm, sr, err := mediaudio.ReadWAVFile(filepath.Join(libriDir, "wav", id+".wav"))
			require.NoError(t, err)
			require.Equal(t, 16000, sr)
			ref := libriClean(refs[id])

			ap.Processor.Compand = false
			ap.Processor.RMSNormalizeTarget = 0
			mr, err := ap.Processor.Process(ctx, pcm)
			require.NoError(t, err)
			s, err := ap.Runner.Run(ctx, mr.([][]float32), "")
			require.NoError(t, err)
			one := libriClean(s)
			str := libriClean(streamCacheAware(t, ap, pcm, 16000, audio.NEMOTRON_FINALIZATION_MARGIN_FRAMES))

			eOne += wordEditDistance(ref, one)
			eStream += wordEditDistance(ref, str)
			nWords += len(strings.Fields(ref))
			t.Logf("%s\n  REF    %s\n  ONE    %s\n  STREAM %s", id, ref, one, str)
		}
		require.Positive(t, nWords)
		oneWER := float64(eOne) / float64(nWords)
		streamWER := float64(eStream) / float64(nWords)
		t.Logf("TOTAL words=%d  WER oneshot=%.1f%%  streaming=%.1f%%", nWords, 100*oneWER, 100*streamWER)
	})
}
