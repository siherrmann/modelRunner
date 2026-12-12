package pipeline

import (
	"github.com/siherrmann/gpuer"
)

// Options configures generation parameters for a Session.
type Options struct {
	// Platform selects the hardware acceleration backend.
	Platform gpuer.Platform

	// MaxTokens is the maximum number of tokens/steps to generate.
	MaxTokens int

	// Temperature controls sampling randomness (0.0 = greedy, 1.0 = creative).
	Temperature float32

	// TopP is the nucleus sampling threshold.
	TopP float32

	// RepetitionPenalty penalizes repeated tokens (1.0 = no penalty).
	RepetitionPenalty float32

	// Seed sets deterministic generation (0 = random). Used by diffusion and sampled LLM.
	Seed int64

	// --- Diffusion-specific ---

	// Steps is the number of denoising steps (diffusion only).
	Steps int

	// GuidanceScale is the classifier-free guidance strength (diffusion only).
	GuidanceScale float32

	// Width and Height set the output image dimensions (diffusion only).
	Width  int
	Height int
}

// TODO: add comment
func DefaultOptions() Options {
	return Options{
		Platform:          gpuer.PLATFORM_AUTO,
		MaxTokens:         128,
		Temperature:       0.0,
		TopP:              1.0,
		RepetitionPenalty: 1.0,
	}
}

// Option is a functional option for configuring a Session.
type Option func(*Options)

// TODO: add comment
func WithPlatform(p gpuer.Platform) Option {
	return func(o *Options) { o.Platform = p }
}

// TODO: add comment
func WithMaxTokens(n int) Option {
	return func(o *Options) { o.MaxTokens = n }
}

// TODO: add comment
func WithTemperature(t float32) Option {
	return func(o *Options) { o.Temperature = t }
}

// TODO: add comment
func WithTopP(p float32) Option {
	return func(o *Options) { o.TopP = p }
}

// TODO: add comment
func WithRepetitionPenalty(p float32) Option {
	return func(o *Options) { o.RepetitionPenalty = p }
}

// TODO: add comment
func WithSeed(s int64) Option {
	return func(o *Options) { o.Seed = s }
}

// TODO: add comment
func WithSteps(s int) Option {
	return func(o *Options) { o.Steps = s }
}

// TODO: add comment
func WithGuidanceScale(s float32) Option {
	return func(o *Options) { o.GuidanceScale = s }
}

// TODO: add comment
func WithDimensions(w, h int) Option {
	return func(o *Options) { o.Width = w; o.Height = h }
}

// TODO: add comment
func (o *Options) Apply(opts ...Option) {
	for _, opt := range opts {
		opt(o)
	}
}
