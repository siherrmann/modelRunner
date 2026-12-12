package llm

import (
	"math"
	"math/rand"
	"sort"

	"github.com/siherrmann/gpuer/core/spec/tree"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// HOST REFERENCE SAMPLER (test oracle only). The production sampler runs on the device (gpuer sampler_round_kernel, see
// deviceSampler.go); this is the float64-free host implementation it replaced, kept so the llm tests keep a semantic reference.
// The host-side sampler. The GPU does the expensive part -- the full-vocabulary
// argmax or top-K reduction -- and hands back at most a few hundred candidates;
// only the final choice among those runs here, where the RNG and the sampling
// config live. Split out of batched.go in round 3.

// candidate is one GPU-topk-filtered token carrying its final (post-penalty/
// temperature/top-k/top-p, renormalized) probability. Shared between
// sampleFromTopK (draws once) and the speculative-decoding verification
// primitives below (acceptDraftFromTopK), which additionally need the
// probability of one SPECIFIC token and a way to resample with one token's
// mass removed -- splitting the distribution-building step out from the
// final draw means both call sites read "the target distribution at this
// position" off the exact same code, and can never silently diverge.
type candidate struct {
	id    int32
	logit float32
	prob  float32
}

// TODO: add comment
func topKCandidates(vals []float32, idx []int32, history []int32, config text.SamplingConfig) []candidate {
	cs := make([]candidate, 0, len(vals))
	for i := range vals {
		if idx[i] < 0 || math.IsInf(float64(vals[i]), -1) {
			continue
		}
		cs = append(cs, candidate{id: idx[i], logit: vals[i]})
	}
	if len(cs) == 0 {
		return cs
	}

	if len(history) > 0 && (config.RepetitionPenalty > 1.0 || config.FrequencyPenalty != 0.0 || config.PresencePenalty != 0.0) {
		counts := make(map[int32]int, len(history))
		for _, t := range history {
			counts[t]++
		}
		for i := range cs {
			c, ok := counts[cs[i].id]
			if !ok {
				continue
			}
			if config.RepetitionPenalty > 1.0 {
				if cs[i].logit > 0 {
					cs[i].logit /= config.RepetitionPenalty
				} else {
					cs[i].logit *= config.RepetitionPenalty
				}
			}
			if config.FrequencyPenalty != 0.0 || config.PresencePenalty != 0.0 {
				cs[i].logit -= float32(c)*config.FrequencyPenalty + config.PresencePenalty
			}
		}
	}

	if config.Temperature != 1.0 {
		inv := 1.0 / config.Temperature
		for i := range cs {
			cs[i].logit *= inv
		}
	}

	sort.Slice(cs, func(a, b int) bool { return cs[a].logit > cs[b].logit })

	if config.TopK > 0 && config.TopK < len(cs) {
		cs = cs[:config.TopK]
	}

	maxLogit := cs[0].logit
	var sumExp float64
	for i := range cs {
		e := math.Exp(float64(cs[i].logit - maxLogit))
		cs[i].prob = float32(e)
		sumExp += e
	}
	if sumExp > 0 {
		inv := 1.0 / sumExp
		for i := range cs {
			cs[i].prob = float32(float64(cs[i].prob) * inv)
		}
	} else {
		inv := 1.0 / float32(len(cs))
		for i := range cs {
			cs[i].prob = inv
		}
	}

	if config.TopP > 0.0 && config.TopP < 1.0 {
		var cum float32
		cut := len(cs)
		for i := range cs {
			cum += cs[i].prob
			if cum >= config.TopP {
				cut = i + 1
				break
			}
		}
		cs = cs[:cut]
		var sp float32
		for i := range cs {
			sp += cs[i].prob
		}
		if sp > 0 {
			inv := 1.0 / sp
			for i := range cs {
				cs[i].prob *= inv
			}
		}
	}

	return cs
}

// TODO: add comment
func drawCandidate(cs []candidate, r float32) int32 {
	var cum float32
	for i := range cs {
		cum += cs[i].prob
		if r <= cum {
			return cs[i].id
		}
	}
	return cs[0].id
}

// TODO: add comment
func argmaxFromTopK(vals []float32, idx []int32, history []int32, config text.SamplingConfig) int32 {
	type penalized struct {
		id    int32
		logit float32
	}
	var best penalized
	have := false
	var counts map[int32]int
	if len(history) > 0 && (config.RepetitionPenalty > 1.0 || config.FrequencyPenalty != 0.0 || config.PresencePenalty != 0.0) {
		counts = make(map[int32]int, len(history))
		for _, t := range history {
			counts[t]++
		}
	}
	for i := range vals {
		if idx[i] < 0 || math.IsInf(float64(vals[i]), -1) {
			continue
		}
		logit := vals[i]
		if c, ok := counts[idx[i]]; ok {
			if config.RepetitionPenalty > 1.0 {
				if logit > 0 {
					logit /= config.RepetitionPenalty
				} else {
					logit *= config.RepetitionPenalty
				}
			}
			if config.FrequencyPenalty != 0.0 || config.PresencePenalty != 0.0 {
				logit -= float32(c)*config.FrequencyPenalty + config.PresencePenalty
			}
		}
		if !have || logit > best.logit {
			best = penalized{id: idx[i], logit: logit}
			have = true
		}
	}
	if !have {
		return 0
	}
	return best.id
}

// TODO: add comment
func sampleFromTopK(vals []float32, idx []int32, history []int32, config text.SamplingConfig, rng *rand.Rand) int32 {
	if config.Temperature <= 0.0 {
		return argmaxFromTopK(vals, idx, history, config)
	}
	cs := topKCandidates(vals, idx, history, config)
	if len(cs) == 0 {
		return 0
	}
	return drawCandidate(cs, rng.Float32())
}

// TODO: add comment
func acceptDraftFromTopK(vals []float32, idx []int32, history []int32, config text.SamplingConfig, draftID int32, rng *rand.Rand) (accepted bool, correction int32) {
	if config.Temperature <= 0.0 {
		argmax := argmaxFromTopK(vals, idx, history, config)
		return draftID == argmax, argmax
	}
	cs := topKCandidates(vals, idx, history, config)
	if len(cs) == 0 {
		return false, 0
	}
	p := probOf(cs, draftID)
	if rng.Float32() < p {
		return true, 0
	}
	return false, drawExcluding(cs, draftID, rng.Float32())
}

// TODO: add comment
func probOf(cs []candidate, tokenID int32) float32 {
	for _, c := range cs {
		if c.id == tokenID {
			return c.prob
		}
	}
	return 0
}

// TODO: add comment
func drawExcluding(cs []candidate, tokenID int32, r float32) int32 {
	var total float32
	for _, c := range cs {
		if c.id != tokenID {
			total += c.prob
		}
	}
	if total <= 0 {
		for _, c := range cs {
			if c.id != tokenID {
				return c.id
			}
		}
		return tokenID
	}
	target := r * total
	var cum float32
	for _, c := range cs {
		if c.id == tokenID {
			continue
		}
		cum += c.prob
		if target <= cum {
			return c.id
		}
	}
	for i := len(cs) - 1; i >= 0; i-- {
		if cs[i].id != tokenID {
			return cs[i].id
		}
	}
	return tokenID
}

// treeAcceptSampling verifies t under sampling: at each slot the children are tried
// in turn (a child is accepted with the probability the residual distribution gives
// its token, and on rejection its mass is removed and the rest renormalised); if all
// are rejected the bonus token is drawn from the residual. dist(slot, path) gives the
// model's candidates at slot after the accepted path (node indices) so far. The
// emitted token sequence is distributed exactly as sampling from the model.
func treeAcceptSampling(t *tree.Tree, dist func(slot int, path []int) []candidate, rng *rand.Rand) (accepted []int, bonus int32) {
	ch := t.Children()
	slot := 0
	for {
		cs := dist(slot, accepted)
		res := append([]candidate(nil), cs...)
		var tot float32
		for _, c := range res {
			tot += c.prob
		}
		picked := int32(-1)
		for _, c := range ch[slot] {
			x := t.Nodes[c].Token
			if tot > 0 && rng.Float32() < probOf(res, x)/tot {
				picked = c
				break
			}
			for i := range res {
				if res[i].id == x {
					tot -= res[i].prob
					res[i].prob = 0
				}
			}
		}
		if picked < 0 {
			if tot <= 0 || len(res) == 0 {
				if len(cs) == 0 {
					return accepted, 0
				}
				return accepted, cs[0].id
			}
			target := rng.Float32() * tot
			var cum float32
			last := res[0].id
			for _, c := range res {
				if c.prob <= 0 {
					continue
				}
				last = c.id
				cum += c.prob
				if target <= cum {
					return accepted, c.id
				}
			}
			return accepted, last
		}
		accepted = append(accepted, int(picked))
		slot = int(picked) + 1
	}
}

// treeRowDist returns the candidates of a tile slot given the row's history and the
// tokens accepted so far along the tree, for the sampler's penalties.
func treeRowDist(vals []float32, idx []int32, history []int32, pathToks []int32, rc text.SamplingConfig) []candidate {
	h := history
	if len(pathToks) > 0 {
		h = append(append([]int32(nil), history...), pathToks...)
	}
	return topKCandidates(vals, idx, h, rc)
}
