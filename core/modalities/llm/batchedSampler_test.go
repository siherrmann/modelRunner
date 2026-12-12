package llm

import (
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TODO: add comment
func buildLogits(logits map[int32]float32) ([]float32, []int32) {
	type pair struct {
		id    int32
		logit float32
	}
	ps := make([]pair, 0, len(logits))
	for id, l := range logits {
		ps = append(ps, pair{id, l})
	}
	sort.Slice(ps, func(i, j int) bool { return ps[i].logit > ps[j].logit })
	vals := make([]float32, len(ps))
	idx := make([]int32, len(ps))
	for i, p := range ps {
		vals[i], idx[i] = p.logit, p.id
	}
	return vals, idx
}

func TestTopKCandidates(t *testing.T) {
	t.Run("probabilities sum to 1 over a plain softmax", func(t *testing.T) {
		vals, idx := buildLogits(map[int32]float32{0: 1.0, 1: 2.0, 2: 3.0, 3: 0.5})
		cs := topKCandidates(vals, idx, nil, text.SamplingConfig{Temperature: 1.0})
		require.Len(t, cs, 4)
		var sum float32
		for _, c := range cs {
			sum += c.prob
		}
		assert.InDelta(t, 1.0, sum, 1e-5)
	})

	t.Run("empty vals returns empty candidates", func(t *testing.T) {
		cs := topKCandidates(nil, nil, nil, text.SamplingConfig{Temperature: 1.0})
		assert.Empty(t, cs)
	})

	t.Run("unused slots (idx<0) are dropped", func(t *testing.T) {
		vals := []float32{2.0, float32(math.Inf(-1))}
		idx := []int32{5, -1}
		cs := topKCandidates(vals, idx, nil, text.SamplingConfig{Temperature: 1.0})
		require.Len(t, cs, 1)
		assert.Equal(t, int32(5), cs[0].id)
	})

	t.Run("topK truncates before softmax", func(t *testing.T) {
		vals, idx := buildLogits(map[int32]float32{0: 1.0, 1: 5.0, 2: 4.0, 3: 3.0})
		cs := topKCandidates(vals, idx, nil, text.SamplingConfig{Temperature: 1.0, TopK: 2})
		assert.Len(t, cs, 2)
		ids := []int32{cs[0].id, cs[1].id}
		assert.ElementsMatch(t, []int32{1, 2}, ids)
	})

	t.Run("topP truncates after softmax and renormalizes", func(t *testing.T) {
		vals, idx := buildLogits(map[int32]float32{0: 100.0, 1: 1.0, 2: 1.0})
		cs := topKCandidates(vals, idx, nil, text.SamplingConfig{Temperature: 1.0, TopP: 0.5})
		require.Len(t, cs, 1)
		assert.Equal(t, int32(0), cs[0].id)
		assert.InDelta(t, 1.0, cs[0].prob, 1e-5)
	})

	t.Run("repetition penalty demotes a repeated token", func(t *testing.T) {
		vals, idx := buildLogits(map[int32]float32{0: 5.0, 1: 4.0})
		cs := topKCandidates(vals, idx, []int32{0, 0, 0}, text.SamplingConfig{Temperature: 1.0, RepetitionPenalty: 3.0})
		p0, p1 := probOf(cs, 0), probOf(cs, 1)
		assert.Less(t, p0, p1, "heavily repeated token 0 should lose mass to token 1")
	})
}

func TestDrawExcluding(t *testing.T) {
	t.Run("renormalizes over the remaining candidates", func(t *testing.T) {
		cs := []candidate{{id: 0, prob: 0.5}, {id: 1, prob: 0.3}, {id: 2, prob: 0.2}}
		got := drawExcluding(cs, 0, 0.5)
		assert.Equal(t, int32(1), got)
		got = drawExcluding(cs, 0, 0.9)
		assert.Equal(t, int32(2), got)
	})

	t.Run("excluded token holding all mass falls back to the next candidate", func(t *testing.T) {
		cs := []candidate{{id: 0, prob: 1.0}, {id: 1, prob: 0.0}}
		got := drawExcluding(cs, 0, 0.5)
		assert.Equal(t, int32(1), got)
	})

	t.Run("single candidate that is itself excluded returns it back", func(t *testing.T) {
		cs := []candidate{{id: 0, prob: 1.0}}
		got := drawExcluding(cs, 0, 0.5)
		assert.Equal(t, int32(0), got)
	})
}

func TestSampleFromTopK(t *testing.T) {
	t.Run("greedy", func(t *testing.T) {
		t.Run("temperature<=0 returns the highest-logit id", func(t *testing.T) {
			vals, idx := buildLogits(map[int32]float32{0: 1.0, 1: 5.0, 2: 3.0})
			got := sampleFromTopK(vals, idx, nil, text.SamplingConfig{Temperature: 0}, rand.New(rand.NewSource(1)))
			assert.Equal(t, int32(1), got)
		})

		t.Run("repetition penalty changes the greedy pick", func(t *testing.T) {
			vals, idx := buildLogits(map[int32]float32{0: 5.0, 1: 4.0})
			got := sampleFromTopK(vals, idx, []int32{0, 0, 0}, text.SamplingConfig{Temperature: 0, RepetitionPenalty: 2.0}, rand.New(rand.NewSource(1)))
			assert.Equal(t, int32(1), got, "penalized token 0 (5.0/2=2.5) should lose to token 1 (4.0)")
		})

		t.Run("empty candidate set returns 0", func(t *testing.T) {
			got := sampleFromTopK(nil, nil, nil, text.SamplingConfig{Temperature: 1.0}, rand.New(rand.NewSource(1)))
			assert.Equal(t, int32(0), got)
		})
	})

	t.Run("temperature above zero draws from the distribution", func(t *testing.T) {
		t.Run("temperature above zero draws from the distribution", func(t *testing.T) {
			vals, idx := buildLogits(map[int32]float32{0: 0.0, 1: 0.0})
			counts := map[int32]int{}
			rng := rand.New(rand.NewSource(7))
			for i := 0; i < 2000; i++ {
				counts[sampleFromTopK(vals, idx, nil, text.SamplingConfig{Temperature: 1.0}, rng)]++
			}
			assert.Greater(t, counts[0], 800)
			assert.Greater(t, counts[1], 800)
		})
	})
}

func TestAcceptDraftFromTopK(t *testing.T) {
	// TODO: add comment
	t.Run("distribution matches sampleFromTopK", func(t *testing.T) {
		const trials = 200000

		cases := []struct {
			name        string
			logits      map[int32]float32
			temperature float32
			draftID     int32
		}{
			{"peaked distribution, draft is the mode", map[int32]float32{0: 5.0, 1: 1.0, 2: 0.5, 3: -1.0}, 1.0, 0},
			{"peaked distribution, draft is a tail token", map[int32]float32{0: 5.0, 1: 1.0, 2: 0.5, 3: -1.0}, 1.0, 3},
			{"flat distribution", map[int32]float32{0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}, 1.0, 2},
			{"high temperature flattens further", map[int32]float32{0: 5.0, 1: 1.0, 2: 0.5, 3: -1.0}, 3.0, 1},
			{"low temperature sharpens toward greedy", map[int32]float32{0: 5.0, 1: 1.0, 2: 0.5, 3: -1.0}, 0.3, 2},
			{"draft token has ~zero mass", map[int32]float32{0: 20.0, 1: -20.0, 2: -20.0}, 1.0, 1},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				vals, idx := buildLogits(tc.logits)
				config := text.SamplingConfig{Temperature: tc.temperature}

				refCounts := make(map[int32]int)
				refRng := rand.New(rand.NewSource(1))
				for i := 0; i < trials; i++ {
					refCounts[sampleFromTopK(vals, idx, nil, config, refRng)]++
				}

				specCounts := make(map[int32]int)
				specRng := rand.New(rand.NewSource(2))
				for i := 0; i < trials; i++ {
					if accepted, correction := acceptDraftFromTopK(vals, idx, nil, config, tc.draftID, specRng); accepted {
						specCounts[tc.draftID]++
					} else {
						specCounts[correction]++
					}
				}

				chiSquared := 0.0
				for id := range tc.logits {
					expected := float64(refCounts[id])
					observed := float64(specCounts[id])
					if expected < 50 {
						assert.InDelta(t, expected, observed, 400, "id=%d: speculative count should track the reference count even when rare", id)
						continue
					}
					diff := observed - expected
					chiSquared += diff * diff / expected
				}
				assert.Less(t, chiSquared, 40.0, "speculative accept/resample distribution diverged from sampleFromTopK's own distribution")
			})
		}
	})

	t.Run("greedy", func(t *testing.T) {
		t.Run("accepts exactly when draft is the argmax", func(t *testing.T) {
			vals, idx := buildLogits(map[int32]float32{0: 1.0, 1: 5.0, 2: 3.0})
			rng := rand.New(rand.NewSource(1))
			accepted, _ := acceptDraftFromTopK(vals, idx, nil, text.SamplingConfig{Temperature: 0}, 1, rng)
			assert.True(t, accepted)
		})

		t.Run("rejects a non-argmax draft and corrects to the argmax", func(t *testing.T) {
			vals, idx := buildLogits(map[int32]float32{0: 1.0, 1: 5.0, 2: 3.0})
			rng := rand.New(rand.NewSource(1))
			accepted, correction := acceptDraftFromTopK(vals, idx, nil, text.SamplingConfig{Temperature: 0}, 2, rng)
			assert.False(t, accepted)
			assert.Equal(t, int32(1), correction)
		})

		t.Run("agrees with sampleFromTopK about which id is the argmax under a repetition penalty", func(t *testing.T) {
			vals, idx := buildLogits(map[int32]float32{0: 5.0, 1: 4.0})
			history := []int32{0, 0, 0}
			config := text.SamplingConfig{Temperature: 0, RepetitionPenalty: 2.0}
			rng := rand.New(rand.NewSource(1))
			want := sampleFromTopK(vals, idx, history, config, rng)
			accepted, correction := acceptDraftFromTopK(vals, idx, history, config, 0, rng)
			assert.False(t, accepted, "token 0 is penalized below token 1, should not be accepted as the greedy draft")
			assert.Equal(t, want, correction)
		})
	})
}

func TestArgmaxFromTopK(t *testing.T) {
	t.Run("picks the highest logit", func(t *testing.T) {
		vals, idx := buildLogits(map[int32]float32{3: 1, 7: 9, 4: 2})
		assert.Equal(t, int32(7), argmaxFromTopK(vals, idx, nil, text.SamplingConfig{}))
	})
	t.Run("skips unused slots and negative infinity", func(t *testing.T) {
		vals := []float32{float32(math.Inf(-1)), 100, 2}
		idx := []int32{1, -1, 5}
		assert.Equal(t, int32(5), argmaxFromTopK(vals, idx, nil, text.SamplingConfig{}))
	})
	t.Run("nothing usable returns zero", func(t *testing.T) {
		assert.Equal(t, int32(0), argmaxFromTopK(nil, nil, nil, text.SamplingConfig{}))
		assert.Equal(t, int32(0), argmaxFromTopK([]float32{1}, []int32{-1}, nil, text.SamplingConfig{}))
	})
	t.Run("repetition penalty divides a positive logit and multiplies a negative one", func(t *testing.T) {
		vals, idx := buildLogits(map[int32]float32{0: 4, 1: 3})
		got := argmaxFromTopK(vals, idx, []int32{0}, text.SamplingConfig{RepetitionPenalty: 2})
		assert.Equal(t, int32(1), got)
		vals, idx = buildLogits(map[int32]float32{0: -1, 1: -3})
		got = argmaxFromTopK(vals, idx, []int32{0}, text.SamplingConfig{RepetitionPenalty: 4})
		assert.Equal(t, int32(1), got, "-1 * 4 = -4 loses to -3")
	})
	t.Run("frequency and presence penalties scale with the count", func(t *testing.T) {
		vals, idx := buildLogits(map[int32]float32{0: 5, 1: 4})
		got := argmaxFromTopK(vals, idx, []int32{0, 0}, text.SamplingConfig{FrequencyPenalty: 1})
		assert.Equal(t, int32(1), got, "5 - 2*1 = 3 loses to 4")
		got = argmaxFromTopK(vals, idx, []int32{0}, text.SamplingConfig{PresencePenalty: 0.5})
		assert.Equal(t, int32(0), got, "5 - 0.5 still beats 4")
	})
	t.Run("penalties without history change nothing", func(t *testing.T) {
		vals, idx := buildLogits(map[int32]float32{0: 5, 1: 4})
		assert.Equal(t, int32(0), argmaxFromTopK(vals, idx, nil, text.SamplingConfig{RepetitionPenalty: 9}))
	})
}

func TestDrawCandidate(t *testing.T) {
	cs := []candidate{{id: 10, prob: 0.5}, {id: 11, prob: 0.3}, {id: 12, prob: 0.2}}
	for _, tc := range []struct {
		name string
		r    float32
		want int32
	}{
		{"zero picks the first", 0, 10},
		{"inside the first bucket", 0.4, 10},
		{"boundary belongs to the earlier bucket", 0.5, 10},
		{"second bucket", 0.6, 11},
		{"last bucket", 0.95, 12},
		{"rounding overshoot falls back to the first", 1.5, 10},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, drawCandidate(cs, tc.r))
		})
	}
}

func TestProbOf(t *testing.T) {
	cs := []candidate{{id: 1, prob: 0.25}, {id: 2, prob: 0.75}}
	t.Run("present token", func(t *testing.T) {
		assert.InDelta(t, 0.75, probOf(cs, 2), 1e-6)
	})
	t.Run("absent token has no mass", func(t *testing.T) {
		assert.Equal(t, float32(0), probOf(cs, 9))
	})
	t.Run("empty set", func(t *testing.T) {
		assert.Equal(t, float32(0), probOf(nil, 1))
	})
}
