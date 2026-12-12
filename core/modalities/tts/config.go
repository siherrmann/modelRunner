// Package tts is text-to-speech: Kyutai Pocket TTS
// (github.com/kyutai-labs/pocket-tts), an autoregressive flow-matching
// speech model small enough to speak faster than real time on an M2 while
// an LLM is decoding on the same GPU.
//
// The model is three pieces that run in a loop, not one network:
//
//  1. A 6-layer, 1024-wide causal transformer (the "flow LM") which is
//     prompted with SentencePiece text tokens and then generates one
//     32-dimensional latent per step, plus an end-of-speech logit.
//  2. A small conditioned MLP (the "flow head", SimpleMLPAdaLN) which
//     turns the transformer's hidden state plus Gaussian noise into that
//     latent, by one step of Lagrangian Self-Distillation flow decoding.
//  3. Mimi, a neural audio codec whose decoder turns each latent into
//     1920 samples of 24 kHz audio -- so one LM step is exactly 80 ms of
//     speech, which is also the streaming granularity.
//
// A "voice" in this model is not an embedding vector: it is a prefilled
// KV cache for the flow LM's six attention layers (see voice.go). Speech
// is conditioned on it by starting generation with that cache already
// populated and the position offset already advanced past it.
//
// Porting notes, each of which is a place a reasonable reading of the
// reference produces plausible-but-wrong audio rather than an error:
//
//   - The flow head's "RMSNorm" is not RMSNorm; see backend.MathEngine's
//     VarianceNorm doc comment.
//   - RoPE here pairs ADJACENT dimensions (2i, 2i+1), the interleaved
//     convention, not the split-half NeoX one.
//   - The transformer's feed-forward GELU is the tanh approximation, not
//     the exact erf form.
//   - Mimi's convolutions are streaming: every layer carries the tail of
//     its previous input, so the codec is NOT a pure function of one
//     latent. Decoding frames one at a time and decoding them all at once
//     must produce the same samples, which is what mimiStreaming_test.go
//     pins.
package tts

// Config is one Pocket TTS checkpoint's architecture. The values are not
// read from a YAML file the way the reference implementation's are: a
// checkpoint whose dims differ from these would also need different code
// (a second flow type, a different codec ratio list), so the constants
// live here where the code that depends on them can be read next to them,
// and LoadConfigForCheckpoint validates the real tensor shapes against
// them at load time rather than trusting either.
type Config struct {
	// --- Flow LM -------------------------------------------------------
	DModel     int // transformer width
	NumHeads   int // attention heads; head dim is DModel/NumHeads
	NumLayers  int
	FFDim      int // feed-forward inner width
	MaxPeriod  float32
	VocabSize  int // SentencePiece pieces; the embedding table has one more row for padding
	LatentDim  int // the codec latent the LM predicts, per step
	FlowDim    int // flow head width
	FlowDepth  int // flow head residual blocks
	TimeConds  int // flow head timestep conditions: 2 for LSD, 1 for plain flow matching
	FreqEmbDim int // timestep embedder's Fourier feature width

	// --- Mimi ----------------------------------------------------------
	SampleRate int
	FrameRate  float64 // latent frames per second
	// UpsampleStride is the ratio between the codec's internal encoder
	// frame rate (200 Hz) and FrameRate (12.5 Hz): the depthwise
	// transposed convolution that bridges them.
	UpsampleStride int
	CodecDim       int   // SEANet width at the latent end
	CodecFilters   int   // SEANet width at the waveform end
	CodecRatios    []int // upsampling ratios, latent end first
	CodecKernel    int
	CodecLastKern  int
	CodecResKernel int
	CodecResLayers int
	CodecDilBase   int
	CodecCompress  int
	// CodecChannels is the waveform channel count the decoder emits. 1
	// (mono) for every Pocket TTS checkpoint; named rather than assumed
	// so the final convolution's output width is not a bare literal.
	CodecChannels int

	// --- Mimi's own transformer ----------------------------------------
	MimiDModel     int
	MimiHeads      int
	MimiLayers     int
	MimiFF         int
	MimiContext    int // sliding-window attention span, in latent frames
	MimiLayerScale float32

	// --- Sampling defaults ---------------------------------------------
	DefaultTemperature float32
	EOSThreshold       float32
	MaxTokensPerChunk  int
}

// TODO: add comment
func EnglishConfig() Config {
	return Config{
		DModel:     1024,
		NumHeads:   16,
		NumLayers:  6,
		FFDim:      4096,
		MaxPeriod:  10000,
		VocabSize:  4000,
		LatentDim:  32,
		FlowDim:    512,
		FlowDepth:  6,
		TimeConds:  2,
		FreqEmbDim: 256,

		SampleRate:     24000,
		FrameRate:      12.5,
		UpsampleStride: 16,
		CodecDim:       512,
		CodecFilters:   64,
		CodecRatios:    []int{6, 5, 4},
		CodecKernel:    7,
		CodecLastKern:  3,
		CodecResKernel: 3,
		CodecResLayers: 1,
		CodecDilBase:   2,
		CodecCompress:  2,
		CodecChannels:  1,

		MimiDModel:     512,
		MimiHeads:      8,
		MimiLayers:     2,
		MimiFF:         2048,
		MimiContext:    250,
		MimiLayerScale: 0.01,

		DefaultTemperature: 0.3,
		EOSThreshold:       -4.0,
		MaxTokensPerChunk:  50,
	}
}

// TODO: add comment
func (c Config) HeadDim() int { return c.DModel / c.NumHeads }

// TODO: add comment
func (c Config) MimiHeadDim() int { return c.MimiDModel / c.MimiHeads }

// TODO: add comment
func (c Config) SamplesPerFrame() int {
	return int(float64(c.SampleRate) / c.FrameRate)
}

// TODO: add comment
func (c Config) CodecHopLength() int {
	hop := 1
	for _, r := range c.CodecRatios {
		hop *= r
	}
	return hop
}
