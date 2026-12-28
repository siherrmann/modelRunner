package tts

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/ops"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// AudioChunk is one unit of synthesized speech: 80 ms of mono PCM at the
// model's sample rate, or whatever remains at the end of an utterance.
type AudioChunk struct {
	PCM        []float32
	SampleRate int
	// ChunkIndex counts the TEXT chunks (roughly sentences) this
	// utterance was split into, so a consumer can tell a sentence
	// boundary from a frame boundary.
	ChunkIndex int
}

// Options tune one utterance.
type Options struct {
	// Voice names a file in the synthesizer's voice directory. Empty
	// means DefaultVoice.
	Voice string
	// Temperature scales the flow's starting noise. 0 makes synthesis
	// deterministic; the checkpoint's own recommendation (0.3 for
	// English) is used when this is negative.
	Temperature float32
	// Seed makes a given Temperature reproducible.
	Seed int64
	// DecodeSteps is the flow integration step count. Pocket TTS is
	// distilled for a ONE-step decode; more steps are not better, they
	// are a different (untrained) schedule.
	DecodeSteps int
}

func (o Options) withDefaults(cfg Config) Options {
	if o.Voice == "" {
		o.Voice = DEFAULT_VOICE
	}
	if o.Temperature < 0 {
		o.Temperature = cfg.DefaultTemperature
	}
	if o.DecodeSteps <= 0 {
		o.DecodeSteps = 1
	}
	return o
}

// Synthesizer holds one loaded Pocket TTS checkpoint and turns text into
// speech. It is safe to construct once and reuse; CreateSpeech serializes
// internally, because a single set of GPU scratch buffers and streaming
// state cannot serve two utterances at once.
type Synthesizer struct {
	cfg  Config
	dir  string
	ctx  core.GPUContext
	gp   *gpuer.Gpuer
	pool *gkvcache.BufferPool

	weights *Weights
	tok     *text.UnigramTokenizer

	mu     sync.Mutex
	voices map[string]*Voice

	// Built lazily on first use and then reused: constructing them
	// allocates every scratch buffer the model needs, which is not
	// something to pay per utterance.
	lm      *flowLM
	dec     *mimiDecoder
	builtAt Options
}

// TODO: add comment
func (s *Synthesizer) SampleRate() int { return s.cfg.SampleRate }

// ListVoice lists the names of the voices of the checkpoint (its voices/
// folder).
func (s *Synthesizer) ListVoice() ([]string, error) {
	return ListVoices(filepath.Join(s.dir, "voices"))
}

// TODO: add comment
func NewSynthesizer(dir string, platform gpuer.Platform) (*Synthesizer, error) {
	cfg := EnglishConfig()

	modelPath := filepath.Join(dir, "model.safetensors")
	tokPath := filepath.Join(dir, "tokenizer.model")
	for _, p := range []string{modelPath, tokPath} {
		if _, err := os.Stat(p); err != nil {
			return nil, fmt.Errorf("tts: %w", err)
		}
	}

	g, err := gpuer.New(platform)
	if err != nil {
		return nil, fmt.Errorf("tts: initializing GPU: %w", err)
	}
	stream, err := g.Driver.CreateStream()
	if err != nil {
		_ = g.Close()
		return nil, fmt.Errorf("tts: creating stream: %w", err)
	}
	pool := gkvcache.NewBufferPool(g.Driver)

	s := &Synthesizer{
		cfg:  cfg,
		dir:  dir,
		gp:   g,
		pool: pool,
		ctx: core.GPUContext{
			Driver:     g.Driver,
			Stream:     stream,
			BufferPool: pool,
			Weights:    &core.ModelLoader{Base: &core.BaseModelRunner{Gpuer: g}},
		},
		voices: make(map[string]*Voice),
	}

	if s.weights, err = LoadWeights(g.Driver, modelPath, cfg); err != nil {
		_ = s.Close()
		return nil, err
	}
	raw, err := os.ReadFile(tokPath) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		_ = s.Close()
		return nil, fmt.Errorf("tts: reading tokenizer: %w", err)
	}
	if s.tok, err = text.LoadUnigramTokenizerFromSPM(raw); err != nil {
		_ = s.Close()
		return nil, fmt.Errorf("tts: loading tokenizer: %w", err)
	}
	if s.tok.VocabSize() != cfg.VocabSize {
		_ = s.Close()
		return nil, fmt.Errorf("tts: tokenizer has %d pieces, model expects %d", s.tok.VocabSize(), cfg.VocabSize)
	}
	return s, nil
}

// TODO: add comment
func (s *Synthesizer) voice(name string) (*Voice, error) {
	if v, ok := s.voices[name]; ok {
		return v, nil
	}
	v, err := LoadVoice(filepath.Join(s.dir, "voices"), name, s.cfg)
	if err != nil {
		return nil, err
	}
	s.voices[name] = v
	return v, nil
}

// CreateSpeech synthesizes utterance, split into text chunks of about a
// sentence, and streams its audio on the returned channel, which closes when
// the utterance is done; the Result then holds its error. Only an utterance
// with nothing to speak fails before anything runs.
func (s *Synthesizer) CreateSpeech(ctx context.Context, utterance string, opts Options) (<-chan AudioChunk, *Result, error) {
	opts = opts.withDefaults(s.cfg)

	chunks, err := splitIntoChunks(s.tok, utterance, s.cfg.MaxTokensPerChunk)
	if err != nil {
		return nil, nil, err
	}
	if len(chunks) == 0 {
		return nil, nil, fmt.Errorf("tts: nothing to speak")
	}

	out := make(chan AudioChunk, 8)
	res := &Result{}
	go func() {
		defer close(out)
		s.mu.Lock()
		defer s.mu.Unlock()

		v, err := s.voice(opts.Voice)
		if err != nil {
			res.err = err
			return
		}
		if err := s.ensureBuilt(opts, v); err != nil {
			res.err = err
			return
		}
		res.err = s.speakChunks(ctx, chunks, v, opts, out)
	}()
	return out, res, nil
}

// Result carries an utterance's terminal error, readable once its
// channel has closed.
type Result struct{ err error }

func (r *Result) Err() error { return r.err }

func (s *Synthesizer) speakChunks(ctx context.Context, chunks []string, v *Voice, opts Options, out chan<- AudioChunk) error {
	if ops.MathEngine(s.ctx) == nil {
		return fmt.Errorf("tts: no MathEngine available")
	}
	for ci, chunk := range chunks {
		prepared, framesAfterEOSGuess, err := prepareText(chunk)
		if err != nil {
			return err
		}
		tokens, err := s.tok.Encode(prepared, false, false)
		if err != nil {
			return err
		}
		framesAfterEOS := framesAfterEOSGuess + 2
		maxFrames := maxGenFrames(s.cfg, len(tokens))

		if err := s.lm.Reset(v); err != nil {
			return err
		}
		if err := s.dec.Reset(); err != nil {
			return err
		}
		if err := s.lm.Prompt(tokens); err != nil {
			return err
		}

		eosAt := -1
		for f := 0; f < maxFrames; f++ {
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
			}

			// The frame, the decoder pass over its latent and both reads: the decoder is launched right behind the frame (before the
			// end-of-speech decision is known) so the GPU never waits for the host; a frame past the end is simply discarded.
			if err := s.lm.LaunchFrame(opts.Temperature); err != nil {
				return err
			}
			dAudio, n, err := s.dec.Decode(s.lm.Latent())
			if err != nil {
				return err
			}
			isEOS, err := s.lm.EOS()
			if err != nil {
				return err
			}
			if isEOS && eosAt < 0 {
				eosAt = f
			}
			if eosAt >= 0 && f >= eosAt+framesAfterEOS {
				break
			}

			pcm, err := s.download(dAudio, n)
			if err != nil {
				return err
			}
			select {
			case out <- AudioChunk{PCM: pcm, SampleRate: s.cfg.SampleRate, ChunkIndex: ci}:
			case <-ctx.Done():
				return ctx.Err()
			}
		}
	}
	return nil
}

func (s *Synthesizer) download(p backend.DevicePtr, n int) ([]float32, error) {
	buf := make([]byte, n*4)
	if err := s.ctx.Driver.MemcpyD2H(buf, p); err != nil {
		return nil, fmt.Errorf("tts: reading audio: %w", err)
	}
	return bytesToF32(buf), nil
}

// ensureBuilt builds the flow LM and the codec decoder for opts and the voice v, or keeps the built ones. They are rebuilt when
// the decode steps or the seed change, and when the flow LM's KV cache has no room for v: its capacity depends on the voice's
// prefix length, so a model built for a voice with a shorter prefix would overflow on a longer one.
func (s *Synthesizer) ensureBuilt(opts Options, v *Voice) error {
	capacity := flowLMCapacity(s.cfg, v.PrefixLen)
	if s.lm != nil && s.builtAt.DecodeSteps == opts.DecodeSteps && s.builtAt.Seed == opts.Seed && s.lm.tr.capacity >= capacity {
		return nil
	}
	s.teardownModel()

	// Validate and allocate the decode-side state before building the model, so a
	// failure here cannot leave a cached model behind.
	embMean := s.weights.Get("flow_lm.emb_mean")
	embStd := s.weights.Get("flow_lm.emb_std")
	if embMean == nil || embStd == nil {
		return fmt.Errorf("tts: checkpoint is missing latent normalization statistics")
	}
	maxFrames := maxGenFrames(s.cfg, s.cfg.MaxTokensPerChunk)

	lm, err := newFlowLM(s.ctx, s.cfg, s.weights, opts.DecodeSteps, capacity, opts.Seed)
	if err != nil {
		return err
	}
	dec, err := newMimiDecoder(s.ctx, s.cfg, s.weights, maxFrames)
	if err != nil {
		lm.Close()
		return err
	}
	dec.SetDenorm(embStd, embMean)
	s.lm, s.dec, s.builtAt = lm, dec, opts
	return nil
}

// flowLMCapacity is the number of KV cache positions one text chunk needs in a voice with prefixLen prefix positions: the
// voice's prefix, a full text chunk's prompt, the longest utterance the frame budget allows and a small margin.
func flowLMCapacity(cfg Config, prefixLen int) int {
	return prefixLen + cfg.MaxTokensPerChunk + maxGenFrames(cfg, cfg.MaxTokensPerChunk) + 8
}

func (s *Synthesizer) teardownModel() {
	if s.lm != nil {
		s.lm.Close()
		s.lm = nil
	}
	if s.dec != nil {
		s.dec.Close()
		s.dec = nil
	}
}

// TODO: add comment
func (s *Synthesizer) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.teardownModel()
	if s.weights != nil {
		s.weights.Close()
		s.weights = nil
	}
	if s.pool != nil {
		_ = s.pool.Clear()
	}
	if s.gp != nil {
		if s.ctx.Stream != nil {
			_ = s.gp.Driver.DestroyStream(s.ctx.Stream)
		}
		_ = s.gp.Close()
		s.gp = nil
	}
	return nil
}
