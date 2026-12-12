package tts

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend/mocks"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/audio"
)

type e2eRef struct {
	Text       string    `json:"text"`
	Chunks     []string  `json:"chunks"`
	SampleRate int       `json:"sample_rate"`
	Wav        []float32 `json:"wav"`
}

func loadSynth(t *testing.T) *Synthesizer {
	requireE2E(t)
	const testCheckpointDir = "../../../.cache/pocket-tts"
	t.Helper()
	if _, err := os.Stat(filepath.Join(testCheckpointDir, "model.safetensors")); err != nil {
		t.Skipf("skipping: no staged checkpoint at %s", testCheckpointDir)
	}
	s, err := NewSynthesizer(testCheckpointDir, gpuer.PLATFORM_AUTO)
	if err != nil {
		t.Skipf("skipping: %v", err)
	}
	return s
}

// --- helpers -------------------------------------------------------------

// collect drains a CreateSpeech channel and returns every chunk.
func collect(ch <-chan AudioChunk) []AudioChunk {
	var out []AudioChunk
	for c := range ch {
		out = append(out, c)
	}
	return out
}

func pcmOf(chunks []AudioChunk) []float32 {
	var out []float32
	for _, c := range chunks {
		out = append(out, c.PCM...)
	}
	return out
}

func speakAll(t *testing.T, s *Synthesizer, text string, opts Options) []AudioChunk {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	ch, res, err := s.CreateSpeech(ctx, text, opts)
	require.NoError(t, err)
	chunks := collect(ch)
	require.NoError(t, res.Err())
	return chunks
}

// --- tests ---------------------------------------------------------------

func TestOptions_withDefaults(t *testing.T) {
	cfg := tinyConfig()

	tests := []struct {
		name string
		in   Options
		want Options
	}{
		{"zero value", Options{}, Options{Voice: DEFAULT_VOICE, Temperature: 0, DecodeSteps: 1}},
		{"explicit values are kept", Options{Voice: "alba", Temperature: 0.8, Seed: 7, DecodeSteps: 4},
			Options{Voice: "alba", Temperature: 0.8, Seed: 7, DecodeSteps: 4}},
		{"negative temperature selects the checkpoint default", Options{Temperature: -1},
			Options{Voice: DEFAULT_VOICE, Temperature: cfg.DefaultTemperature, DecodeSteps: 1}},
		{"zero temperature stays deterministic", Options{Temperature: 0, DecodeSteps: 2},
			Options{Voice: DEFAULT_VOICE, Temperature: 0, DecodeSteps: 2}},
		{"non-positive decode steps become one", Options{DecodeSteps: -5},
			Options{Voice: DEFAULT_VOICE, DecodeSteps: 1}},
		{"seed is never touched", Options{Seed: -42}, Options{Voice: DEFAULT_VOICE, Seed: -42, DecodeSteps: 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.in.withDefaults(cfg))
		})
	}

	t.Run("does not mutate the receiver", func(t *testing.T) {
		in := Options{Temperature: -1}
		_ = in.withDefaults(cfg)
		assert.Equal(t, Options{Temperature: -1}, in)
	})
}

func TestResult_Err(t *testing.T) {
	t.Run("no error by default", func(t *testing.T) {
		assert.NoError(t, (&Result{}).Err())
	})
	t.Run("returns the stored error", func(t *testing.T) {
		boom := errors.New("boom")
		assert.ErrorIs(t, (&Result{err: boom}).Err(), boom)
	})
}

func TestSynthesizer_SampleRate(t *testing.T) {
	assert.Equal(t, 24000, (&Synthesizer{cfg: EnglishConfig()}).SampleRate())
	assert.Equal(t, 100, newTinySynthesizer(t).SampleRate())
}

func TestSynthesizer_ListVoice(t *testing.T) {
	s := newTinySynthesizer(t)

	t.Run("lists the voices directory", func(t *testing.T) {
		writeTinyVoice(t, filepath.Join(s.dir, "voices", "alba.safetensors"), s.cfg, 3)
		got, err := s.ListVoice()
		require.NoError(t, err)
		assert.Equal(t, []string{"alba", DEFAULT_VOICE}, got)
	})

	t.Run("no voices directory", func(t *testing.T) {
		empty := &Synthesizer{dir: t.TempDir()}
		got, err := empty.ListVoice()
		assert.ErrorIs(t, err, os.ErrNotExist)
		assert.Nil(t, got)
	})
}

func TestNewSynthesizer(t *testing.T) {
	t.Run("missing model file", func(t *testing.T) {
		s, err := NewSynthesizer(t.TempDir(), gpuer.PLATFORM_CPU)
		assert.ErrorIs(t, err, os.ErrNotExist)
		assert.Nil(t, s)
	})

	t.Run("missing tokenizer", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "model.safetensors"), []byte("x"), 0o644))
		s, err := NewSynthesizer(dir, gpuer.PLATFORM_CPU)
		assert.ErrorIs(t, err, os.ErrNotExist)
		assert.Nil(t, s)
	})

	t.Run("a model file that is not a checkpoint", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "model.safetensors"), []byte("not a checkpoint"), 0o644))
		require.NoError(t, os.WriteFile(filepath.Join(dir, "tokenizer.model"), tinySPMBytes(), 0o644))
		s, err := NewSynthesizer(dir, gpuer.PLATFORM_CPU)
		assert.ErrorContains(t, err, "parsing")
		assert.Nil(t, s)
	})

	t.Run("a checkpoint for another architecture", func(t *testing.T) {
		dir := t.TempDir()
		writeTinyCheckpoint(t, dir, tinyConfig())
		require.NoError(t, os.WriteFile(filepath.Join(dir, "tokenizer.model"), tinySPMBytes(), 0o644))
		s, err := NewSynthesizer(dir, gpuer.PLATFORM_CPU)
		assert.ErrorContains(t, err, "config implies", "the English config must reject a tiny checkpoint")
		assert.Nil(t, s)
	})

	t.Run("staged real checkpoint", func(t *testing.T) {
		s := loadSynth(t)
		defer s.Close()
		assert.Equal(t, 24000, s.SampleRate())
		voices, err := s.ListVoice()
		require.NoError(t, err)
		assert.Contains(t, voices, DEFAULT_VOICE)
	})
}

func TestSynthesizer_voice(t *testing.T) {
	s := newTinySynthesizer(t)

	t.Run("loads and caches", func(t *testing.T) {
		v, err := s.voice(DEFAULT_VOICE)
		require.NoError(t, err)
		assert.Equal(t, 3, v.PrefixLen)
		again, err := s.voice(DEFAULT_VOICE)
		require.NoError(t, err)
		assert.Same(t, v, again)
	})

	t.Run("the cache outlives the file", func(t *testing.T) {
		path := filepath.Join(s.dir, "voices", "temp.safetensors")
		writeTinyVoice(t, path, s.cfg, 2)
		v, err := s.voice("temp")
		require.NoError(t, err)
		require.NoError(t, os.Remove(path))
		again, err := s.voice("temp")
		require.NoError(t, err)
		assert.Same(t, v, again)
	})

	t.Run("unknown voice is an error and is not cached", func(t *testing.T) {
		v, err := s.voice("ghost")
		assert.ErrorIs(t, err, os.ErrNotExist)
		assert.Nil(t, v)
		assert.NotContains(t, s.voices, "ghost")
		writeTinyVoice(t, filepath.Join(s.dir, "voices", "ghost.safetensors"), s.cfg, 2)
		v, err = s.voice("ghost")
		require.NoError(t, err, "a voice added later becomes available")
		assert.Equal(t, 2, v.PrefixLen)
	})
}

func TestSynthesizer_CreateSpeech(t *testing.T) {
	t.Run("streams 80 ms style frames tagged with the sample rate", func(t *testing.T) {
		s := newTinySynthesizer(t)
		chunks := speakAll(t, s, "Hello world.", Options{})
		require.NotEmpty(t, chunks)
		for i, c := range chunks {
			assert.Len(t, c.PCM, s.cfg.SamplesPerFrame(), "chunk %d", i)
			assert.Equal(t, s.cfg.SampleRate, c.SampleRate)
			assert.Zero(t, c.ChunkIndex, "one sentence is one text chunk")
			assert.True(t, allFinite(c.PCM))
		}
		assert.Greater(t, absMax(pcmOf(chunks)), 0.0, "the output must not be silent")
	})

	t.Run("temperature zero is deterministic across utterances", func(t *testing.T) {
		s := newTinySynthesizer(t)
		first := pcmOf(speakAll(t, s, "Hello world.", Options{Temperature: 0}))
		second := pcmOf(speakAll(t, s, "Hello world.", Options{Temperature: 0}))
		require.NotEmpty(t, first)
		assert.Equal(t, first, second, "streaming state must not leak between utterances")
	})

	t.Run("a seed makes sampling reproducible, another seed changes it", func(t *testing.T) {
		s := newTinySynthesizer(t)
		a := pcmOf(speakAll(t, s, "Hello world.", Options{Temperature: 1, Seed: 3}))
		b := pcmOf(speakAll(t, newTinySynthesizer(t), "Hello world.", Options{Temperature: 1, Seed: 3}))
		c := pcmOf(speakAll(t, newTinySynthesizer(t), "Hello world.", Options{Temperature: 1, Seed: 4}))
		assert.Equal(t, a, b)
		assert.NotEqual(t, a, c)
	})

	t.Run("long text is split and tagged with the text chunk index", func(t *testing.T) {
		s := newTinySynthesizer(t)
		chunks := speakAll(t, s, "Hello world. This is a test.", Options{})
		seen := map[int]bool{}
		last := -1
		for _, c := range chunks {
			seen[c.ChunkIndex] = true
			assert.GreaterOrEqual(t, c.ChunkIndex, last, "chunk indices never go backwards")
			last = c.ChunkIndex
		}
		assert.Equal(t, map[int]bool{0: true, 1: true}, seen)
	})

	t.Run("matches the host pipeline end to end", func(t *testing.T) {
		s := newTinySynthesizer(t)
		s.cfg.EOSThreshold = -1e9
		pcm := pcmOf(speakAll(t, s, "Hello world.", Options{Temperature: 0}))

		v, err := s.voice(DEFAULT_VOICE)
		require.NoError(t, err)
		tokens, err := s.tok.Encode("Hello world.", false, false)
		require.NoError(t, err)
		ref := newHostFlowLM(t, s.weights, s.cfg, v, 1)
		ref.prompt(tokens)
		mean, std := ref.tensor("flow_lm.emb_mean"), ref.tensor("flow_lm.emb_std")
		const frames = 5 // end of speech at frame 0, plus 3 + 2 trailing frames
		var latents [][]float64
		for f := 0; f < frames; f++ {
			_, _, lat := ref.frame(true)
			den := make([]float64, len(lat))
			for i := range lat {
				den[i] = lat[i]*std[i] + mean[i]
			}
			latents = append(latents, den)
		}
		want := hostDecode(t, s.weights, s.cfg, latents)
		require.Len(t, pcm, frames*s.cfg.SamplesPerFrame())
		for i, g := range pcm {
			assert.InDelta(t, want[0][i], float64(g), 2e-3, "sample %d", i)
		}
	})

	t.Run("blank text is rejected before any work", func(t *testing.T) {
		s := newTinySynthesizer(t)
		ch, res, err := s.CreateSpeech(context.Background(), "  \n ", Options{})
		assert.ErrorContains(t, err, "nothing to speak")
		assert.Nil(t, ch)
		assert.Nil(t, res)
	})

	t.Run("unknown voice surfaces through the result", func(t *testing.T) {
		s := newTinySynthesizer(t)
		ch, res, err := s.CreateSpeech(context.Background(), "Hello world.", Options{Voice: "ghost"})
		require.NoError(t, err)
		assert.Empty(t, collect(ch))
		assert.ErrorIs(t, res.Err(), os.ErrNotExist)
	})

	t.Run("a broken checkpoint surfaces through the result", func(t *testing.T) {
		s := newTinySynthesizer(t)
		s.weights = weightsMinus(s.weights, "flow_lm.transformer.layers.0.self_attn.in_proj.weight")
		ch, res, err := s.CreateSpeech(context.Background(), "Hello world.", Options{})
		require.NoError(t, err)
		assert.Empty(t, collect(ch))
		assert.ErrorContains(t, res.Err(), "missing flow LM layer")
	})

	t.Run("a cancelled context stops the utterance", func(t *testing.T) {
		s := newTinySynthesizer(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		ch, res, err := s.CreateSpeech(ctx, "Hello world.", Options{})
		require.NoError(t, err)
		assert.Empty(t, collect(ch))
		assert.ErrorIs(t, res.Err(), context.Canceled)
	})

	t.Run("the synthesizer stays usable after a cancelled utterance", func(t *testing.T) {
		s := newTinySynthesizer(t)
		want := pcmOf(speakAll(t, s, "Hello world.", Options{}))
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		ch, _, err := s.CreateSpeech(ctx, "Hello world.", Options{})
		require.NoError(t, err)
		collect(ch)
		assert.Equal(t, want, pcmOf(speakAll(t, s, "Hello world.", Options{})))
	})

	t.Run("concurrent utterances are serialized and do not corrupt each other", func(t *testing.T) {
		s := newTinySynthesizer(t)
		want := pcmOf(speakAll(t, s, "Hello world.", Options{}))
		const n = 4
		results := make([][]float32, n)
		var wg sync.WaitGroup
		for i := 0; i < n; i++ {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
				defer cancel()
				ch, res, err := s.CreateSpeech(ctx, "Hello world.", Options{})
				if err != nil {
					return
				}
				results[i] = pcmOf(collect(ch))
				_ = res.Err()
			}(i)
		}
		wg.Wait()
		for i, got := range results {
			assert.Equal(t, want, got, "utterance %d", i)
		}
	})

	t.Run("python reference", refSynthMatchesPython)
	t.Run("staged checkpoint is deterministic", refSynthDeterministic)
	t.Run("staged checkpoint writes audible audio", refSynthWritesAudibleWav)
}

func TestSynthesizer_speakChunks(t *testing.T) {
	prepare := func(t *testing.T, eos ...float32) (*Synthesizer, *Voice) {
		s := newTinySynthesizer(t)
		if len(eos) > 0 {
			s.cfg.EOSThreshold = eos[0]
		}
		v, err := s.voice(DEFAULT_VOICE)
		require.NoError(t, err)
		opts := Options{}.withDefaults(s.cfg)
		require.NoError(t, s.ensureBuilt(opts, v))
		return s, v
	}
	opts := Options{DecodeSteps: 1}

	t.Run("without end of speech it runs to the frame budget", func(t *testing.T) {
		s, v := prepare(t, 1e9)
		out := make(chan AudioChunk, 256)
		require.NoError(t, s.speakChunks(context.Background(), []string{"Hello world."}, v, opts, out))
		close(out)
		tokens, err := s.tok.Encode("Hello world.", false, false)
		require.NoError(t, err)
		assert.Len(t, collect(out), maxGenFrames(s.cfg, len(tokens)))
	})

	t.Run("after end of speech a short utterance adds five trailing frames", func(t *testing.T) {
		s, v := prepare(t, -1e9)
		out := make(chan AudioChunk, 64)
		require.NoError(t, s.speakChunks(context.Background(), []string{"Hello world."}, v, opts, out))
		close(out)
		assert.Len(t, collect(out), 5, "3 frames for a four-word-or-less text, plus 2")
	})

	t.Run("a longer text adds fewer trailing frames", func(t *testing.T) {
		s, v := prepare(t, -1e9)
		out := make(chan AudioChunk, 64)
		require.NoError(t, s.speakChunks(context.Background(), []string{"This is a test hello world a test"}, v, opts, out))
		close(out)
		assert.Len(t, collect(out), 3, "1 frame for a long text, plus 2")
	})

	t.Run("every chunk is tagged and starts from a clean state", func(t *testing.T) {
		s, v := prepare(t, -1e9)
		out := make(chan AudioChunk, 64)
		require.NoError(t, s.speakChunks(context.Background(), []string{"Hello world.", "Hello world."}, v, opts, out))
		close(out)
		got := collect(out)
		require.Len(t, got, 10)
		for i, c := range got {
			assert.Equal(t, i/5, c.ChunkIndex)
		}
		assert.Equal(t, pcmOf(got[:5]), pcmOf(got[5:]), "the second chunk repeats the first: Reset ran between them")
	})

	t.Run("a blank chunk is an error", func(t *testing.T) {
		s, v := prepare(t)
		out := make(chan AudioChunk, 8)
		assert.ErrorContains(t, s.speakChunks(context.Background(), []string{" "}, v, opts, out), "nothing to speak")
	})

	t.Run("a cancelled context is returned", func(t *testing.T) {
		s, v := prepare(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		out := make(chan AudioChunk, 8)
		assert.ErrorIs(t, s.speakChunks(ctx, []string{"Hello world."}, v, opts, out), context.Canceled)
		assert.Empty(t, out)
	})

	t.Run("a consumer that stops reading can be abandoned by cancelling", func(t *testing.T) {
		s, v := prepare(t, 1e9)
		ctx, cancel := context.WithCancel(context.Background())
		out := make(chan AudioChunk) // nobody reads
		// Any cancel moment yields context.Canceled; the delay only makes it
		// likely the producer is already blocked on the unread channel.
		time.AfterFunc(100*time.Millisecond, cancel)
		done := make(chan error, 1)
		go func() { done <- s.speakChunks(ctx, []string{"Hello world."}, v, opts, out) }()
		select {
		case err := <-done:
			assert.ErrorIs(t, err, context.Canceled)
		case <-time.After(20 * time.Second):
			require.Fail(t, "speakChunks did not return after cancellation")
		}
	})

	t.Run("no math engine", func(t *testing.T) {
		s, v := prepare(t)
		s.ctx.Weights = nil
		out := make(chan AudioChunk, 8)
		assert.ErrorContains(t, s.speakChunks(context.Background(), []string{"Hello world."}, v, opts, out), "no MathEngine available")
	})

	t.Run("a prompt too long for the cache is an error", func(t *testing.T) {
		s, v := prepare(t)
		s.lm.Close()
		lm, err := newFlowLM(s.ctx, s.cfg, s.weights, 1, v.PrefixLen+1, 0)
		require.NoError(t, err)
		s.lm = lm
		out := make(chan AudioChunk, 8)
		assert.ErrorContains(t, s.speakChunks(context.Background(), []string{"Hello world."}, v, opts, out), "would overflow")
	})
}

func TestSynthesizer_download(t *testing.T) {
	s := newTinySynthesizer(t)

	t.Run("reads n floats", func(t *testing.T) {
		p := uploadFloats(t, s.ctx, []float32{1, -2, 3, 4})
		got, err := s.download(p, 3)
		require.NoError(t, err)
		assert.Equal(t, []float32{1, -2, 3}, got)
	})

	t.Run("zero samples", func(t *testing.T) {
		got, err := s.download(uploadFloats(t, s.ctx, []float32{1}), 0)
		require.NoError(t, err)
		assert.Empty(t, got)
	})

	t.Run("copy failure", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().MemcpyD2H(mock.Anything, mock.Anything).Return(errors.New("bus error")).Once()
		bad := &Synthesizer{ctx: core.GPUContext{Driver: drv}}
		got, err := bad.download(nil, 2)
		assert.ErrorContains(t, err, "reading audio")
		assert.ErrorContains(t, err, "bus error")
		assert.Nil(t, got)
	})
}

func TestSynthesizer_ensureBuilt(t *testing.T) {
	newBuilt := func(t *testing.T) (*Synthesizer, *Voice) {
		s := newTinySynthesizer(t)
		v, err := s.voice(DEFAULT_VOICE)
		require.NoError(t, err)
		return s, v
	}

	t.Run("builds the model and the denormalization buffers", func(t *testing.T) {
		s, v := newBuilt(t)
		opts := Options{DecodeSteps: 1}
		require.NoError(t, s.ensureBuilt(opts, v))
		require.NotNil(t, s.lm)
		require.NotNil(t, s.dec)
		assert.Equal(t, opts, s.builtAt)
		assert.Equal(t, s.weights.Get("flow_lm.emb_mean"), s.dec.dMean)
		assert.Equal(t, s.weights.Get("flow_lm.emb_std"), s.dec.dStd)
		wantCap := v.PrefixLen + s.cfg.MaxTokensPerChunk + maxGenFrames(s.cfg, s.cfg.MaxTokensPerChunk) + 8
		assert.Equal(t, wantCap, s.lm.tr.capacity, "room for the voice, a full text chunk and the longest utterance")
	})

	t.Run("the same options reuse the built model", func(t *testing.T) {
		s, v := newBuilt(t)
		opts := Options{DecodeSteps: 1}
		require.NoError(t, s.ensureBuilt(opts, v))
		lm, dec := s.lm, s.dec
		require.NoError(t, s.ensureBuilt(opts, v))
		assert.Same(t, lm, s.lm)
		assert.Same(t, dec, s.dec)
	})

	t.Run("options that do not shape the graph do not rebuild", func(t *testing.T) {
		s, v := newBuilt(t)
		require.NoError(t, s.ensureBuilt(Options{DecodeSteps: 1}, v))
		lm := s.lm
		require.NoError(t, s.ensureBuilt(Options{DecodeSteps: 1, Temperature: 0.9, Voice: "other"}, v))
		assert.Same(t, lm, s.lm)
	})

	t.Run("decode steps or seed change rebuild the model", func(t *testing.T) {
		s, v := newBuilt(t)
		require.NoError(t, s.ensureBuilt(Options{DecodeSteps: 1}, v))
		lm := s.lm
		require.NoError(t, s.ensureBuilt(Options{DecodeSteps: 2}, v))
		assert.NotSame(t, lm, s.lm)
		assert.Len(t, s.lm.head.timeSum, 2)
		lm = s.lm
		require.NoError(t, s.ensureBuilt(Options{DecodeSteps: 2, Seed: 9}, v))
		assert.NotSame(t, lm, s.lm)
		assert.Equal(t, int64(9), s.builtAt.Seed)
	})

	t.Run("a voice with a longer prefix after a shorter one gets a cache with room for it", func(t *testing.T) {
		s, short := newBuilt(t)
		s.cfg.EOSThreshold = 1e9
		writeTinyVoice(t, filepath.Join(s.dir, "voices", "long.safetensors"), s.cfg, short.PrefixLen+40)
		long, err := s.voice("long")
		require.NoError(t, err)
		opts := Options{DecodeSteps: 1}
		require.NoError(t, s.ensureBuilt(opts, short))
		require.NoError(t, s.ensureBuilt(opts, long))
		assert.Equal(t, flowLMCapacity(s.cfg, long.PrefixLen), s.lm.tr.capacity)
		out := make(chan AudioChunk, 256)
		require.NoError(t, s.speakChunks(context.Background(), []string{"Hello world."}, long, opts, out), "the full frame budget fits behind the longer prefix")
		close(out)
		lm := s.lm
		require.NoError(t, s.ensureBuilt(opts, short))
		assert.Same(t, lm, s.lm, "a shorter prefix fits the larger cache")
	})

	t.Run("flow LM weights missing", func(t *testing.T) {
		s, v := newBuilt(t)
		s.weights = weightsMinus(s.weights, "flow_lm.transformer.layers.0.linear1.weight")
		err := s.ensureBuilt(Options{DecodeSteps: 1}, v)
		assert.ErrorContains(t, err, "missing flow LM layer")
		assert.Nil(t, s.lm)
		assert.Nil(t, s.dec)
	})

	t.Run("codec weights missing releases the flow LM", func(t *testing.T) {
		s, v := newBuilt(t)
		s.weights = weightsMinus(s.weights, "mimi.quantizer.output_proj.weight")
		err := s.ensureBuilt(Options{DecodeSteps: 1}, v)
		assert.ErrorContains(t, err, "mimi quantizer projection")
		assert.Nil(t, s.lm, "a half-built model must not be cached")
		assert.Nil(t, s.dec)
	})

	t.Run("latent statistics missing", func(t *testing.T) {
		s, v := newBuilt(t)
		s.weights = weightsMinus(s.weights, "flow_lm.emb_std")
		err := s.ensureBuilt(Options{DecodeSteps: 1}, v)
		assert.ErrorContains(t, err, "latent normalization statistics")
	})

	t.Run("an error after a successful build is retried, not cached", func(t *testing.T) {
		s, v := newBuilt(t)
		s.weights = weightsMinus(s.weights, "flow_lm.emb_std")
		opts := Options{DecodeSteps: 1}
		require.Error(t, s.ensureBuilt(opts, v))
		err := s.ensureBuilt(opts, v)
		assert.ErrorContains(t, err, "latent normalization statistics")
	})
}

func Test_flowLMCapacity(t *testing.T) {
	cfg := tinyConfig()
	t.Run("the voice prefix, a full text chunk, the longest utterance and a margin", func(t *testing.T) {
		assert.Equal(t, 3+cfg.MaxTokensPerChunk+maxGenFrames(cfg, cfg.MaxTokensPerChunk)+8, flowLMCapacity(cfg, 3))
	})
	t.Run("a longer prefix needs as many more positions", func(t *testing.T) {
		assert.Equal(t, flowLMCapacity(cfg, 3)+40, flowLMCapacity(cfg, 43))
	})
}

func TestSynthesizer_teardownModel(t *testing.T) {
	s := newTinySynthesizer(t)
	v, err := s.voice(DEFAULT_VOICE)
	require.NoError(t, err)

	t.Run("closes and clears the model", func(t *testing.T) {
		require.NoError(t, s.ensureBuilt(Options{DecodeSteps: 1}, v))
		require.NotNil(t, s.lm)
		s.teardownModel()
		assert.Nil(t, s.lm)
		assert.Nil(t, s.dec)
	})

	t.Run("is safe when nothing was built", func(t *testing.T) {
		assert.NotPanics(t, s.teardownModel)
		assert.NotPanics(t, (&Synthesizer{}).teardownModel)
	})

	t.Run("the next utterance rebuilds", func(t *testing.T) {
		s.teardownModel()
		chunks := speakAll(t, s, "Hello world.", Options{})
		assert.NotEmpty(t, chunks)
	})
}

func TestSynthesizer_Close(t *testing.T) {
	t.Run("releases everything", func(t *testing.T) {
		s := newTinySynthesizer(t)
		speakAll(t, s, "Hello world.", Options{})
		require.NoError(t, s.Close())
		assert.Nil(t, s.lm)
		assert.Nil(t, s.dec)
		assert.Nil(t, s.weights)
		assert.Nil(t, s.gp)
	})

	t.Run("is idempotent", func(t *testing.T) {
		s := newTinySynthesizer(t)
		require.NoError(t, s.Close())
		assert.NoError(t, s.Close())
	})

	t.Run("a zero value closes cleanly", func(t *testing.T) {
		assert.NoError(t, (&Synthesizer{}).Close())
	})
}

// refSynthMatchesPython compares a full utterance against a Python dump.
func refSynthMatchesPython(t *testing.T) {
	requireE2E(t)
	const testE2ERefPath = "../../../.cache/pocket-tts/e2e_ref.json"
	raw, err := os.ReadFile(testE2ERefPath)
	if err != nil {
		t.Skipf("skipping: no reference dump at %s (%v)", testE2ERefPath, err)
	}
	var ref e2eRef
	require.NoError(t, json.Unmarshal(raw, &ref))
	require.NotEmpty(t, ref.Wav)

	s := loadSynth(t)
	defer s.Close()
	require.Equal(t, ref.SampleRate, s.SampleRate())

	chunks, err := splitIntoChunks(s.tok, ref.Text, s.cfg.MaxTokensPerChunk)
	require.NoError(t, err)
	assert.Equal(t, ref.Chunks, chunks, "text chunking must agree with the reference")

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	ch, res, err := s.CreateSpeech(ctx, ref.Text, Options{Voice: DEFAULT_VOICE, Temperature: 0})
	require.NoError(t, err)

	var got []float32
	for c := range ch {
		require.Equal(t, s.SampleRate(), c.SampleRate)
		got = append(got, c.PCM...)
	}
	require.NoError(t, res.Err())

	assert.Equal(t, len(ref.Wav), len(got),
		"utterance length: the end-of-speech decision or the post-EOS frame count disagrees")

	n := len(got)
	if len(ref.Wav) < n {
		n = len(ref.Wav)
	}
	require.Greater(t, n, 0)
	d, at := maxAbsDiff(got[:n], ref.Wav[:n])
	assert.LessOrEqualf(t, d, 3e-3, "audio: max|diff| %g at sample %d of %d (got %g want %g)",
		d, at, n, got[at], ref.Wav[at])
}

// refSynthDeterministic checks two identical utterances match on the staged checkpoint.
func refSynthDeterministic(t *testing.T) {
	requireE2E(t)
	s := loadSynth(t)
	defer s.Close()

	speak := func() []float32 {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		defer cancel()
		ch, res, err := s.CreateSpeech(ctx, "Yes, the tests all pass.", Options{Temperature: 0})
		require.NoError(t, err)
		var out []float32
		for c := range ch {
			out = append(out, c.PCM...)
		}
		require.NoError(t, res.Err())
		return out
	}

	first := speak()
	second := speak()
	require.Equal(t, len(first), len(second), "two identical utterances produced different lengths")
	d, at := maxAbsDiff(first, second)
	assert.Zerof(t, d, "two identical utterances differ at sample %d: state leaked between them", at)
}

// refSynthWritesAudibleWav speaks a sentence on the staged checkpoint and checks the audio.
func refSynthWritesAudibleWav(t *testing.T) {
	requireE2E(t)
	s := loadSynth(t)
	defer s.Close()

	const line = "Sure. The build finished about two minutes ago, and all of the tests are passing now."
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()

	start := time.Now()
	ch, res, err := s.CreateSpeech(ctx, line, Options{Temperature: -1, Seed: 7})
	require.NoError(t, err)

	var pcm []float32
	var firstChunkAt time.Duration
	for c := range ch {
		if pcm == nil {
			firstChunkAt = time.Since(start)
		}
		pcm = append(pcm, c.PCM...)
	}
	require.NoError(t, res.Err())
	require.NotEmpty(t, pcm)

	dur := float64(len(pcm)) / float64(s.SampleRate())
	var peak, energy float64
	for _, v := range pcm {
		f := float64(v)
		require.False(t, f != f, "NaN in synthesized audio")
		if f < 0 {
			f = -f
		}
		if f > peak {
			peak = f
		}
		energy += f * f
	}
	rms := energy / float64(len(pcm))

	t.Logf("%.2f s of audio in %.0f ms (%.1fx realtime), first chunk after %.0f ms, peak %.3f",
		dur, float64(time.Since(start).Milliseconds()), dur/time.Since(start).Seconds(),
		float64(firstChunkAt.Milliseconds()), peak)

	assert.Greater(t, dur, 2.0, "utterance is too short to be this sentence")
	assert.Less(t, dur, 12.0, "utterance ran far past the sentence -- did end-of-speech fire?")
	assert.Greater(t, peak, 0.02, "output is silent")
	assert.Less(t, peak, 1.0, "output is clipping")
	assert.Greater(t, rms, 1e-5, "output has no energy")

	out := filepath.Join(t.TempDir(), "gpuer_tts_sample.wav")
	require.NoError(t, writeWav(out, pcm, s.SampleRate()))
	t.Logf("wrote %s", out)
}

func writeWav(path string, pcm []float32, sampleRate int) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return audio.WriteWAV(f, pcm, sampleRate, 1)
}
