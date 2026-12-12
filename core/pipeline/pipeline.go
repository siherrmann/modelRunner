package pipeline

import (
	"context"

	"github.com/siherrmann/modelrunner/core/media/image"
)

// Pipeline is the unified interface for all model modalities parameterized by its output stream type T.
//
// Examples of T for different modalities:
//   - Diffusion: ImageStep (intermediate step progress / final image tensor)
//   - Audio / TTS: AudioChunk (PCM audio buffer deltas)
//
// Text completion is not a Pipeline: it runs a batch of rows in one call
// (llm.ModelRunner.CreateCompletion).
type Pipeline[T any] interface {
	// NewSession creates a new inference session with its own state (KV cache, latents, etc.).
	// Options configure generation parameters (max tokens, temperature, steps, etc.).
	NewSession(ctx context.Context, opts ...Option) (Session[T], error)

	// Close releases all GPU resources held by this pipeline (weights, compiled graphs).
	Close() error
}

// Session represents a single inference run with its own isolated GPU state,
// producing a stream of output events of type T.
//
// The lifecycle is: NewSession → Prefill → Run → Close.
// Sessions are not safe for concurrent use.
type Session[T any] interface {
	// Prefill loads input data into the session's GPU state.
	// For LLMs: accepts string (prompt text) or []int32 (token IDs).
	// For diffusion: accepts string (text prompt) or GenerationOptions.
	// For VLM: accepts a struct with text + image data.
	Prefill(input any) error

	// Run starts autonomous generation and returns a read-only channel of T.
	// The channel is closed when generation completes, the context is cancelled,
	// or an error occurs.
	//
	// Run must only be called once per session, after Prefill.
	Run() <-chan T

	// Close releases session-specific GPU resources (KV cache, activation buffers).
	// It is safe to call Close while Run is still producing outputs (cancels generation).
	Close() error
}

// --- Modality Output Types ---

// ImageStep represents intermediate progress or final output from a diffusion pipeline.
type ImageStep struct {
	// Step is the current denoising step index (0-indexed).
	Step int

	// TotalSteps is the total number of scheduled denoising steps.
	TotalSteps int

	// Progress is the normalized completion fraction [0.0, 1.0].
	Progress float32

	// Image is non-nil on the final step (or intermediate preview if enabled).
	Image *image.ImageTensor

	// Done signals that denoising and VAE decoding are complete.
	Done bool

	// Err carries any error that occurred during diffusion.
	Err error
}

// AudioChunk represents a streaming audio buffer slice (TTS) or a
// transcription result (STT) — the two directions of the same modality, so
// they share one output type.
type AudioChunk struct {
	// Samples contains the raw PCM audio float32 samples. Set for TTS
	// output; unset for STT (Text is set instead).
	Samples []float32

	// SampleRate is the audio sample rate in Hz (e.g. 24000, 44100). Only
	// meaningful alongside Samples.
	SampleRate int

	// Text is the transcribed text for STT output. Unset for TTS (Samples
	// is set instead). The current CTC decoder produces a whole
	// transcription at once, not a token stream, so a real STT session
	// emits exactly one AudioChunk{Text: ..., Done: true} rather than
	// incremental text deltas.
	Text string

	// Done signals that audio generation or transcription is complete.
	Done bool

	// Err carries any error that occurred during audio processing.
	Err error
}

// --- Modality Type Aliases ---

// DiffusionPipeline is a generic pipeline yielding diffusion step progress and final images.
type DiffusionPipeline = Pipeline[ImageStep]

// DiffusionSession is a generic session yielding diffusion step progress and final images.
type DiffusionSession = Session[ImageStep]

// AudioPipeline is a generic pipeline yielding streaming audio chunks.
type AudioPipeline = Pipeline[AudioChunk]

// AudioSession is a generic session yielding streaming audio chunks.
type AudioSession = Session[AudioChunk]
