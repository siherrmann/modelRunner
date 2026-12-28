package text

import (
	"math"
	"math/rand"
	"slices"
	"time"
)

// SamplingConfig holds parameters for the text generation sampling pipeline.
type SamplingConfig struct {
	Temperature           float32 // Temperature for scaling logits (0.0 means greedy decoding)
	TopK                  int     // Restrict to top K tokens (0 or <= 0 disables Top-K)
	TopP                  float32 // Restrict to cumulative probability P (<= 0.0 or >= 1.0 disables Top-P)
	RepetitionPenalty     float32 // Penalize already generated tokens (1.0 or <= 1.0 disables)
	FrequencyPenalty      float32 // Penalize tokens based on their frequency (0.0 disables)
	PresencePenalty       float32 // Penalize tokens based on their presence (0.0 disables)
	MinP                  float32 // Drop tokens below MinP times the best token probability (<= 0.0 disables Min-P)
	Seed                  int64   // Seed of the random draws, so a sampled generation is reproducible (0: a fresh one per generation)
	GPUUtilizationPercent int     // 1 to 100 percentage of GPU compute units to utilize (default 100)
}

// tokenLogit is a utility struct used during sampling pipeline sorting and filtering.
type tokenLogit struct {
	id    int32
	logit float32
	prob  float32
}

// Sampler defines the interface for token selection.
type Sampler interface {
	Sample(logits []float32, generatedHistory []int32, config SamplingConfig) int32
}

// TokenSampler implements the Sampler interface with a reusable buffer to minimize allocations.
type TokenSampler struct {
	buf  []tokenLogit
	rand *rand.Rand
}

// TODO: add comment
func NewSampler(seed int64) *TokenSampler {
	var r *rand.Rand
	if seed != 0 {
		r = rand.New(rand.NewSource(seed)) // #nosec G404 -- token sampling, not security
	} else {
		r = rand.New(rand.NewSource(time.Now().UnixNano())) // #nosec G404 -- token sampling, not security
	}
	return &TokenSampler{
		rand: r,
	}
}

// TODO: add comment
func (s *TokenSampler) Sample(logits []float32, generatedHistory []int32, config SamplingConfig) int32 {
	n := len(logits)
	if n == 0 {
		return 0
	}

	if cap(s.buf) < n {
		s.buf = make([]tokenLogit, n)
	} else {
		s.buf = s.buf[:n]
	}

	for i := 0; i < n; i++ {
		s.buf[i] = tokenLogit{
			id:    int32(i),
			logit: logits[i],
			prob:  0.0,
		}
	}

	if len(generatedHistory) > 0 {
		counts := make(map[int32]int)
		for _, tokenID := range generatedHistory {
			counts[tokenID]++
		}

		for tokenID, count := range counts {
			if tokenID < 0 || int(tokenID) >= n {
				continue
			}

			if config.RepetitionPenalty > 1.0 {
				logit := s.buf[tokenID].logit
				if logit > 0 {
					s.buf[tokenID].logit = logit / config.RepetitionPenalty
				} else {
					s.buf[tokenID].logit = logit * config.RepetitionPenalty
				}
			}

			if config.FrequencyPenalty != 0.0 || config.PresencePenalty != 0.0 {
				s.buf[tokenID].logit -= float32(count)*config.FrequencyPenalty + config.PresencePenalty
			}
		}
	}

	if config.Temperature <= 0.0 {
		maxIdx := 0
		maxLogit := s.buf[0].logit
		for i := 1; i < n; i++ {
			if s.buf[i].logit > maxLogit {
				maxLogit = s.buf[i].logit
				maxIdx = i
			}
		}
		return s.buf[maxIdx].id
	}

	if config.Temperature != 1.0 {
		invTemp := 1.0 / config.Temperature
		for i := 0; i < n; i++ {
			s.buf[i].logit *= invTemp
		}
	}

	slices.SortFunc(s.buf, func(a, b tokenLogit) int {
		if a.logit > b.logit {
			return -1
		}
		if a.logit < b.logit {
			return 1
		}
		return 0
	})

	candidates := s.buf
	if config.TopK > 0 && config.TopK < len(candidates) {
		candidates = candidates[:config.TopK]
	}

	maxLogit := candidates[0].logit
	var sumExp float64
	for i := 0; i < len(candidates); i++ {
		expVal := math.Exp(float64(candidates[i].logit - maxLogit))
		candidates[i].prob = float32(expVal)
		sumExp += expVal
	}

	if sumExp > 0 {
		invSumExp := 1.0 / sumExp
		for i := 0; i < len(candidates); i++ {
			candidates[i].prob = float32(float64(candidates[i].prob) * invSumExp)
		}
	} else {
		invLen := 1.0 / float32(len(candidates))
		for i := 0; i < len(candidates); i++ {
			candidates[i].prob = invLen
		}
	}

	if config.TopP > 0.0 && config.TopP < 1.0 {
		var cumSum float32
		cutoff := len(candidates)
		for i := 0; i < len(candidates); i++ {
			cumSum += candidates[i].prob
			if cumSum >= config.TopP {
				cutoff = i + 1
				break
			}
		}
		candidates = candidates[:cutoff]

		var sumProb float32
		for i := 0; i < len(candidates); i++ {
			sumProb += candidates[i].prob
		}
		if sumProb > 0 {
			invSumProb := 1.0 / sumProb
			for i := 0; i < len(candidates); i++ {
				candidates[i].prob *= invSumProb
			}
		}
	}

	var r float32
	if s.rand != nil {
		r = s.rand.Float32()
	} else {
		r = rand.Float32() // #nosec G404 -- token sampling, not security
	}

	var cumSum float32
	for i := 0; i < len(candidates); i++ {
		cumSum += candidates[i].prob
		if r <= cumSum {
			return candidates[i].id
		}
	}

	return candidates[0].id
}
