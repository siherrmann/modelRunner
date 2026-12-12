package llm

import (
	"math/rand"
	"sort"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestSelectTopK(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	for _, n := range []int{1, 2, 5, 100, 1000, 12032} {
		for _, k := range []int{1, n / 3, n / 2, n - 1, n} {
			if k < 1 || k > n {
				continue
			}
			score := make([]float32, n)
			idx := make([]int32, n)
			for i := range score {
				score[i] = float32(rng.Intn(max(n/4, 2))) // plenty of ties
				idx[i] = int32(i)
			}
			selectTopK(idx, score, k)
			sorted := append([]float32(nil), score...)
			sort.Slice(sorted, func(a, b int) bool { return sorted[a] > sorted[b] })
			kth := sorted[k-1]
			seen := map[int32]bool{}
			for p, i := range idx {
				require.False(t, seen[i], "index repeated")
				seen[i] = true
				if p < k {
					require.GreaterOrEqual(t, score[i], kth, "n=%d k=%d position %d", n, k, p)
				} else {
					require.LessOrEqual(t, score[i], kth, "n=%d k=%d position %d", n, k, p)
				}
			}
		}
	}
}
