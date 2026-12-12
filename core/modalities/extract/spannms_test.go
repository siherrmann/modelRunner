package extract

// SpanNMS / ThresholdCompact (backend.MathEngine) against the sequential reference procedure: candidates (span, label) above the
// threshold sorted by score descending (ties in generation order), keep what overlaps no kept candidate. The reference below is the
// host decode that SpanNMS replaced (decodeProbs, T3b), kept as the oracle. Runs on the CPU platform and on ROCm when present.

import (
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func wantSigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

// refDecode is the former host decode (threshold + greedy NMS), the oracle of the op tests.
func refDecode(probs []float32, numWords, maxWidth int, labels []string, threshold float32) []EntitySpan {
	type candidate struct {
		start, end int
		label      string
		score      float32
	}
	var candidates []candidate
	numLabels := len(labels)
	for start := 0; start < numWords; start++ {
		for width := 0; width < maxWidth; width++ {
			end := start + width
			if end >= numWords {
				continue
			}
			base := (start*maxWidth + width) * numLabels
			for c := 0; c < numLabels; c++ {
				if p := probs[base+c]; p > threshold {
					candidates = append(candidates, candidate{start, end, labels[c], p})
				}
			}
		}
	}
	sort.SliceStable(candidates, func(i, j int) bool { return candidates[i].score > candidates[j].score })
	var selected []candidate
	for _, cand := range candidates {
		overlaps := false
		for _, s := range selected {
			if !(cand.start > s.end || s.start > cand.end) {
				overlaps = true
				break
			}
		}
		if !overlaps {
			selected = append(selected, cand)
		}
	}
	sort.Slice(selected, func(i, j int) bool { return selected[i].start < selected[j].start })
	out := make([]EntitySpan, len(selected))
	for i, s := range selected {
		out[i] = EntitySpan{Start: s.start, End: s.end, Label: s.label, Score: s.score}
	}
	return out
}

func testLabels(L int) []string {
	labels := make([]string, L)
	for c := range labels {
		labels[c] = string(rune('A' + c))
	}
	return labels
}

// runSpanNMS packs the sequences (probs[k] is [words_k, MW, L]) and decodes them with the engine's SpanNMS.
func runSpanNMS(t *testing.T, p testPlatform, probs [][]float32, words []int, MW, L int, thr float32) [][]EntitySpan {
	t.Helper()
	var all []float32
	wordOff := []int{0}
	var ws, wl []int32
	for k, pr := range probs {
		all = append(all, pr...)
		ws = append(ws, int32(wordOff[k]))
		wl = append(wl, int32(words[k]))
		wordOff = append(wordOff, wordOff[k]+words[k])
	}
	dP, err := backend.AllocSlice(p.drv, all)
	require.NoError(t, err)
	defer p.drv.Free(dP)
	dWS, err := backend.AllocSlice(p.drv, ws)
	require.NoError(t, err)
	defer p.drv.Free(dWS)
	dWL, err := backend.AllocSlice(p.drv, wl)
	require.NoError(t, err)
	defer p.drv.Free(dWL)
	out, err := p.rt.spanNMS(dP, dWS, dWL, wordOff, MW, L, testLabels(L), thr)
	require.NoError(t, err)
	p.rt.release()
	return out
}

func sameSpans(t *testing.T, want, got []EntitySpan, msg string) {
	t.Helper()
	require.Equal(t, len(want), len(got), msg)
	for i := range want {
		require.Equal(t, want[i], got[i], "%s span %d", msg, i)
	}
}

func TestSpanNMS_Cases(t *testing.T) {
	forEachPlatform(t, func(t *testing.T, p testPlatform) {
		labels := []string{"A", "B"}
		t.Run("threshold+greedy NMS resolves overlaps and sorts by start", func(t *testing.T) {
			numWords, maxWidth, L := 3, 2, 2
			probs := make([]float32, numWords*maxWidth*L)
			set := func(start, width, label int, val float32) { probs[(start*maxWidth+width)*L+label] = wantSigmoid(val) }
			set(0, 0, 0, 2.0)
			set(0, 0, 1, -2.0)
			set(0, 1, 0, 1.0)
			set(0, 1, 1, -1.0)
			set(1, 0, 0, -1.0)
			set(1, 0, 1, 3.0)
			set(1, 1, 0, -1.0)
			set(1, 1, 1, -1.0)
			set(2, 0, 0, 0.5)
			set(2, 0, 1, -1.0)
			got := runSpanNMS(t, p, [][]float32{probs}, []int{numWords}, maxWidth, L, 0.5)[0]
			sameSpans(t, refDecode(probs, numWords, maxWidth, labels, 0.5), got, "case")
			require.Len(t, got, 3)
			require.Equal(t, "A", got[0].Label)
			require.Equal(t, "B", got[1].Label)
			require.Equal(t, 2, got[2].Start)
		})
		t.Run("identical span with two labels keeps the highest score", func(t *testing.T) {
			got := runSpanNMS(t, p, [][]float32{{wantSigmoid(2), wantSigmoid(3)}}, []int{1}, 1, 2, 0.5)[0]
			require.Len(t, got, 1)
			require.Equal(t, "B", got[0].Label)
		})
		t.Run("below threshold, and the boundary is exclusive", func(t *testing.T) {
			require.Empty(t, runSpanNMS(t, p, [][]float32{{wantSigmoid(-5), wantSigmoid(-5)}}, []int{1}, 1, 2, 0.5)[0])
			require.Empty(t, runSpanNMS(t, p, [][]float32{{wantSigmoid(0), wantSigmoid(-5)}}, []int{1}, 1, 2, wantSigmoid(0))[0])
		})
		t.Run("non-overlapping spans are all kept, start-sorted", func(t *testing.T) {
			pr := make([]float32, 2*1*2)
			pr[1*2+1] = wantSigmoid(5)
			pr[0*2+0] = wantSigmoid(1)
			got := runSpanNMS(t, p, [][]float32{pr}, []int{2}, 1, 2, 0.5)[0]
			require.Len(t, got, 2)
			require.Equal(t, 0, got[0].Start)
			require.Equal(t, 1, got[1].Start)
		})
	})
}

// Random batches (several sequences of different length, ties from quantised scores, widths up to MW = 12, up to 9 labels, a long
// 300-word sequence) must decode exactly like the sequential reference, for several thresholds.
func TestSpanNMS_RandomVsSequential(t *testing.T) {
	forEachPlatform(t, func(t *testing.T, p testPlatform) {
		rng := rand.New(rand.NewSource(7))
		for trial := 0; trial < 40; trial++ {
			MW := []int{1, 3, 12}[trial%3]
			L := 1 + rng.Intn(9)
			nseq := 1 + rng.Intn(5)
			words := make([]int, nseq)
			for k := range words {
				words[k] = 1 + rng.Intn(40)
			}
			if trial == 0 {
				words[0] = 300
			}
			quant := trial%2 == 0 // quantised scores force many exact ties
			var probs [][]float32
			for k := range words {
				pr := make([]float32, words[k]*MW*L)
				for i := range pr {
					v := rng.Float32()
					if rng.Float32() < 0.8 {
						v *= 0.4 // mostly below the thresholds
					}
					if quant {
						v = float32(math.Round(float64(v)*8)) / 8
					}
					pr[i] = v
				}
				probs = append(probs, pr)
			}
			labels := testLabels(L)
			for _, thr := range []float32{0.1, 0.25, 0.45, 0.5, 0.8} {
				got := runSpanNMS(t, p, probs, words, MW, L, thr)
				for k := range words {
					sameSpans(t, refDecode(probs[k], words[k], MW, labels, thr), got[k], "trial/seq/thr")
				}
			}
		}
	})
}

func TestThresholdCompact(t *testing.T) {
	forEachPlatform(t, func(t *testing.T, p testPlatform) {
		rng := rand.New(rand.NewSource(11))
		for _, n := range []int{1, 7, 1023, 1024, 1025, 5000, 70001} {
			vals := make([]float32, n)
			var wantIdx []int32
			for i := range vals {
				vals[i] = rng.Float32()
				if vals[i] > 0.7 {
					wantIdx = append(wantIdx, int32(i))
				}
			}
			dV, err := backend.AllocSlice(p.drv, vals)
			require.NoError(t, err)
			dI, err := p.drv.Alloc(int64(n) * 4)
			require.NoError(t, err)
			dO, err := p.drv.Alloc(int64(n) * 4)
			require.NoError(t, err)
			dC, err := p.drv.Alloc(4)
			require.NoError(t, err)
			require.NoError(t, p.eng.ThresholdCompact(p.ctx, dV, dI, dO, dC, n, 0.7))
			cnt := make([]int32, 1)
			require.NoError(t, backend.ReadSlice(p.drv, dC, cnt))
			require.Equal(t, len(wantIdx), int(cnt[0]), "n=%d", n)
			if len(wantIdx) > 0 {
				idx := make([]int32, len(wantIdx))
				val := make([]float32, len(wantIdx))
				require.NoError(t, backend.ReadSlice(p.drv, dI, idx))
				require.NoError(t, backend.ReadSlice(p.drv, dO, val))
				require.Equal(t, wantIdx, idx, "n=%d", n)
				for k, i := range idx {
					require.Equal(t, vals[i], val[k])
				}
			}
			for _, d := range []backend.DevicePtr{dV, dI, dO, dC} {
				p.drv.Free(d)
			}
		}
	})
}
