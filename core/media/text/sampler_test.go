package text

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewSampler(t *testing.T) {
	t.Run("seeded sampler has a random source", func(t *testing.T) {
		s := NewSampler(42)
		require.NotNil(t, s)
		assert.NotNil(t, s.rand)
	})
	t.Run("zero seed uses the clock", func(t *testing.T) {
		s := NewSampler(0)
		require.NotNil(t, s)
		assert.NotNil(t, s.rand)
	})
	t.Run("the same seed gives the same sequence", func(t *testing.T) {
		a, b := NewSampler(7), NewSampler(7)
		for i := 0; i < 20; i++ {
			assert.Equal(t, a.rand.Int63(), b.rand.Int63())
		}
	})
	t.Run("different seeds differ", func(t *testing.T) {
		a, b := NewSampler(1), NewSampler(2)
		assert.NotEqual(t, a.rand.Int63(), b.rand.Int63())
	})
}

func TestTokenSampler_Sample(t *testing.T) {
	t.Run("greedy picks the largest logit", func(t *testing.T) {
		s := NewSampler(42)
		got := s.Sample([]float32{1, 5, 3, 2}, nil, SamplingConfig{Temperature: 0})
		assert.Equal(t, int32(1), got)
	})
	t.Run("greedy ties pick the first index", func(t *testing.T) {
		s := NewSampler(42)
		assert.Equal(t, int32(0), s.Sample([]float32{2, 2, 2}, nil, SamplingConfig{}))
	})
	t.Run("negative temperature is greedy", func(t *testing.T) {
		s := NewSampler(42)
		assert.Equal(t, int32(2), s.Sample([]float32{0, 1, 9}, nil, SamplingConfig{Temperature: -1}))
	})
	t.Run("empty logits return zero", func(t *testing.T) {
		s := NewSampler(42)
		assert.Equal(t, int32(0), s.Sample(nil, nil, SamplingConfig{Temperature: 1}))
		assert.Equal(t, int32(0), s.Sample([]float32{}, []int32{1}, SamplingConfig{}))
	})
	t.Run("single logit", func(t *testing.T) {
		s := NewSampler(42)
		assert.Equal(t, int32(0), s.Sample([]float32{3}, nil, SamplingConfig{Temperature: 1}))
	})
	t.Run("the caller logits are not modified", func(t *testing.T) {
		s := NewSampler(42)
		logits := []float32{3, 5, 4}
		s.Sample(logits, []int32{1, 1}, SamplingConfig{Temperature: 0.5, RepetitionPenalty: 2, FrequencyPenalty: 1})
		assert.Equal(t, []float32{3, 5, 4}, logits)
	})

	t.Run("repetition frequency and presence penalties combine", func(t *testing.T) {
		s := NewSampler(42)
		cfg := SamplingConfig{Temperature: 0, RepetitionPenalty: 2, FrequencyPenalty: 1, PresencePenalty: 1}
		got := s.Sample([]float32{3, 5, 4, 2}, []int32{1, 1, 1}, cfg)
		assert.Equal(t, int32(2), got)
	})
	t.Run("repetition penalty divides positive logits", func(t *testing.T) {
		s := NewSampler(42)
		got := s.Sample([]float32{5, 4}, []int32{0}, SamplingConfig{RepetitionPenalty: 2})
		assert.Equal(t, int32(1), got)
	})
	t.Run("repetition penalty multiplies negative logits", func(t *testing.T) {
		s := NewSampler(42)
		got := s.Sample([]float32{-1, -1.1}, []int32{0}, SamplingConfig{RepetitionPenalty: 2})
		assert.Equal(t, int32(1), got)
	})
	t.Run("repetition penalty of one is disabled", func(t *testing.T) {
		s := NewSampler(42)
		got := s.Sample([]float32{5, 4}, []int32{0}, SamplingConfig{RepetitionPenalty: 1})
		assert.Equal(t, int32(0), got)
	})
	t.Run("presence penalty only", func(t *testing.T) {
		s := NewSampler(42)
		got := s.Sample([]float32{5, 4}, []int32{0}, SamplingConfig{PresencePenalty: 2})
		assert.Equal(t, int32(1), got)
	})
	t.Run("frequency penalty scales with the count", func(t *testing.T) {
		s := NewSampler(42)
		once := s.Sample([]float32{5, 4}, []int32{0}, SamplingConfig{FrequencyPenalty: 0.5})
		thrice := s.Sample([]float32{5, 4}, []int32{0, 0, 0}, SamplingConfig{FrequencyPenalty: 0.5})
		assert.Equal(t, int32(0), once)
		assert.Equal(t, int32(1), thrice)
	})
	t.Run("history ids outside the vocabulary are ignored", func(t *testing.T) {
		s := NewSampler(42)
		got := s.Sample([]float32{5, 4}, []int32{-1, 99}, SamplingConfig{RepetitionPenalty: 3, PresencePenalty: 10})
		assert.Equal(t, int32(0), got)
	})
	t.Run("history without penalties changes nothing", func(t *testing.T) {
		s := NewSampler(42)
		assert.Equal(t, int32(0), s.Sample([]float32{5, 4}, []int32{0, 0}, SamplingConfig{}))
	})

	t.Run("top k one is deterministic", func(t *testing.T) {
		for seed := int64(1); seed <= 20; seed++ {
			s := NewSampler(seed)
			got := s.Sample([]float32{1, 7, 3, 2}, nil, SamplingConfig{Temperature: 1.5, TopK: 1})
			assert.Equal(t, int32(1), got, "seed %d", seed)
		}
	})
	t.Run("top k restricts the candidates", func(t *testing.T) {
		s := NewSampler(3)
		seen := map[int32]bool{}
		for i := 0; i < 400; i++ {
			seen[s.Sample([]float32{10, 9.5, 1, 0}, nil, SamplingConfig{Temperature: 1, TopK: 2})] = true
		}
		assert.True(t, seen[0])
		assert.True(t, seen[1])
		assert.False(t, seen[2])
		assert.False(t, seen[3])
	})
	t.Run("top k larger than the vocabulary is harmless", func(t *testing.T) {
		s := NewSampler(3)
		got := s.Sample([]float32{1, 2, 3}, nil, SamplingConfig{Temperature: 1, TopK: 50})
		assert.GreaterOrEqual(t, got, int32(0))
		assert.Less(t, got, int32(3))
	})
	t.Run("top p keeps the smallest nucleus", func(t *testing.T) {
		s := NewSampler(5)
		for i := 0; i < 50; i++ {
			got := s.Sample([]float32{3, 2, 1, 0}, nil, SamplingConfig{Temperature: 1, TopP: 0.5})
			assert.Equal(t, int32(0), got)
		}
	})
	t.Run("top p of one disables the filter", func(t *testing.T) {
		s := NewSampler(5)
		seen := map[int32]bool{}
		for i := 0; i < 400; i++ {
			seen[s.Sample([]float32{0, 0, 0}, nil, SamplingConfig{Temperature: 1, TopP: 1})] = true
		}
		assert.Len(t, seen, 3)
	})
	t.Run("temperature scales the distribution", func(t *testing.T) {
		count := func(temp float32) int {
			s := NewSampler(11)
			n := 0
			for i := 0; i < 1000; i++ {
				if s.Sample([]float32{2, 1}, nil, SamplingConfig{Temperature: temp}) == 0 {
					n++
				}
			}
			return n
		}
		cold, hot := count(0.2), count(5)
		assert.Greater(t, cold, hot)
		assert.Greater(t, cold, 950)
		assert.InDelta(t, 550, hot, 60)
	})
	t.Run("uniform logits sample uniformly", func(t *testing.T) {
		s := NewSampler(7)
		counts := make([]int, 2)
		for i := 0; i < 2000; i++ {
			counts[s.Sample([]float32{0, 0}, nil, SamplingConfig{Temperature: 1})]++
		}
		assert.InDelta(t, 1000, counts[0], 120)
		assert.InDelta(t, 1000, counts[1], 120)
	})
	t.Run("the same seed reproduces the same samples", func(t *testing.T) {
		run := func() []int32 {
			s := NewSampler(99)
			out := make([]int32, 30)
			for i := range out {
				out[i] = s.Sample([]float32{1, 2, 3, 4, 5}, nil, SamplingConfig{Temperature: 1})
			}
			return out
		}
		assert.Equal(t, run(), run())
	})
	t.Run("results are always valid ids", func(t *testing.T) {
		s := NewSampler(13)
		logits := []float32{0.3, -2, 5, 1, 0}
		cfg := SamplingConfig{Temperature: 0.9, TopK: 4, TopP: 0.95, RepetitionPenalty: 1.2}
		for i := 0; i < 200; i++ {
			got := s.Sample(logits, []int32{2, 2, 1}, cfg)
			assert.GreaterOrEqual(t, got, int32(0))
			assert.Less(t, got, int32(len(logits)))
		}
	})
	t.Run("negative infinity logits fall back to uniform", func(t *testing.T) {
		s := NewSampler(13)
		ninf := float32(math.Inf(-1))
		got := s.Sample([]float32{ninf, ninf, ninf}, nil, SamplingConfig{Temperature: 1})
		assert.GreaterOrEqual(t, got, int32(0))
		assert.Less(t, got, int32(3))
	})
	t.Run("the buffer is reused across sizes", func(t *testing.T) {
		s := NewSampler(1)
		assert.Equal(t, int32(4), s.Sample([]float32{0, 0, 0, 0, 9}, nil, SamplingConfig{}))
		assert.Equal(t, int32(1), s.Sample([]float32{0, 9}, nil, SamplingConfig{}))
		assert.Equal(t, int32(5), s.Sample([]float32{0, 0, 0, 0, 0, 9}, nil, SamplingConfig{}))
	})
	t.Run("a zero value sampler uses the global source", func(t *testing.T) {
		s := &TokenSampler{}
		got := s.Sample([]float32{1, 2, 3}, nil, SamplingConfig{Temperature: 1})
		assert.GreaterOrEqual(t, got, int32(0))
		assert.Less(t, got, int32(3))
	})
}
