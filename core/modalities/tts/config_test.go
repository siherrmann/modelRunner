package tts

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestEnglishConfig(t *testing.T) {
	t.Run("architecture constants", func(t *testing.T) {
		cfg := EnglishConfig()
		assert.Equal(t, 1024, cfg.DModel)
		assert.Equal(t, 16, cfg.NumHeads)
		assert.Equal(t, 6, cfg.NumLayers)
		assert.Equal(t, 4000, cfg.VocabSize)
		assert.Equal(t, 32, cfg.LatentDim)
		assert.Equal(t, 24000, cfg.SampleRate)
		assert.Equal(t, 12.5, cfg.FrameRate)
		assert.Equal(t, []int{6, 5, 4}, cfg.CodecRatios)
		assert.Equal(t, 1, cfg.CodecChannels, "every Pocket TTS checkpoint is mono")
	})

	t.Run("derived dims divide evenly", func(t *testing.T) {
		cfg := EnglishConfig()
		assert.Zero(t, cfg.DModel%cfg.NumHeads)
		assert.Zero(t, cfg.MimiDModel%cfg.MimiHeads)
		assert.Equal(t, cfg.CodecDim, cfg.MimiDModel, "the codec transformer runs at the SEANet latent width")
	})

	t.Run("codec geometry is self-consistent", func(t *testing.T) {
		cfg := EnglishConfig()
		assert.Equal(t, cfg.SamplesPerFrame(), cfg.UpsampleStride*cfg.CodecHopLength(),
			"one latent frame must expand to exactly SamplesPerFrame samples")
	})

	t.Run("sampling defaults", func(t *testing.T) {
		cfg := EnglishConfig()
		assert.InDelta(t, 0.3, float64(cfg.DefaultTemperature), 1e-6)
		assert.InDelta(t, -4.0, float64(cfg.EOSThreshold), 1e-6)
		assert.Equal(t, 50, cfg.MaxTokensPerChunk)
	})

	t.Run("returns independent copies", func(t *testing.T) {
		a := EnglishConfig()
		a.CodecRatios[0] = 99
		b := EnglishConfig()
		assert.Equal(t, 6, b.CodecRatios[0], "mutating one config must not leak into the next")
	})
}

func TestConfig_HeadDim(t *testing.T) {
	tests := []struct {
		name string
		cfg  Config
		want int
	}{
		{"english", EnglishConfig(), 64},
		{"tiny", tinyConfig(), 4},
		{"single head", Config{DModel: 12, NumHeads: 1}, 12},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.cfg.HeadDim())
		})
	}
}

func TestConfig_MimiHeadDim(t *testing.T) {
	tests := []struct {
		name string
		cfg  Config
		want int
	}{
		{"english", EnglishConfig(), 64},
		{"tiny", tinyConfig(), 4},
		{"explicit", Config{MimiDModel: 30, MimiHeads: 5}, 6},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.cfg.MimiHeadDim())
		})
	}
}

func TestConfig_SamplesPerFrame(t *testing.T) {
	tests := []struct {
		name string
		cfg  Config
		want int
	}{
		{"english is 80 ms at 24 kHz", EnglishConfig(), 1920},
		{"tiny", tinyConfig(), 8},
		{"integer rate", Config{SampleRate: 16000, FrameRate: 10}, 1600},
		{"fractional result truncates", Config{SampleRate: 100, FrameRate: 12}, 8},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.cfg.SamplesPerFrame())
		})
	}
}

func TestConfig_CodecHopLength(t *testing.T) {
	tests := []struct {
		name   string
		ratios []int
		want   int
	}{
		{"english", []int{6, 5, 4}, 120},
		{"tiny", []int{2, 2}, 4},
		{"single", []int{7}, 7},
		{"empty is identity", nil, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, Config{CodecRatios: tt.ratios}.CodecHopLength())
		})
	}
}
