package llm

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/core/spec/tree"
	"github.com/stretchr/testify/require"
)

func TestTreeTileLayoutMatchesMask(t *testing.T) {
	tr := &tree.Tree{Nodes: []tree.Node{
		{Token: 10, Parent: -1}, {Token: 11, Parent: -1}, {Token: 12, Parent: 0}, {Token: 13, Parent: 0},
		{Token: 14, Parent: 1}, {Token: 15, Parent: 2}, {Token: 16, Parent: 4},
	}}
	const T, cnt, row, base = 12, 24, 1, 100
	mask := tr.Mask()
	n := tr.Len() + 1
	depth := append([]int{0}, tr.Depths()...)
	l := make(treeTileLayout, 5*cnt)
	tok := make([]int32, cnt)
	l.fillRow(cnt, row, T, base, 7, tr, tok)
	for k := 0; k < T; k++ {
		i := row*T + k
		if k < n {
			wantTok := int32(7)
			if k > 0 {
				wantTok = tr.Nodes[k-1].Token
			}
			require.Equal(t, wantTok, tok[i])
			require.Equal(t, int32(base+depth[k]), l[i], "position of slot %d", k)
			require.Equal(t, int32(base+k), l[cnt+i], "KV slot of %d", k)
			for c := 0; c < n; c++ {
				got := uint32(l[2*cnt+i])>>uint(c)&1 == 1
				require.Equal(t, mask[k*n+c], got, "mask %d,%d", k, c)
			}
			require.Zero(t, uint32(l[2*cnt+i])>>uint(n), "no bits beyond the tree")
		} else { // padding repeats the root
			require.Equal(t, int32(7), tok[i])
			require.Equal(t, int32(base), l[i])
			require.Equal(t, int32(base), l[cnt+i])
			require.Equal(t, int32(1), l[2*cnt+i])
		}
		require.Equal(t, int32(base), l[4*cnt+i])
	}
}

func TestTreePathMoves(t *testing.T) {
	m := treePathMoves(make([]int32, 0, 9), 50, []int{1, 3, 4})
	require.Equal(t, []int32{3, 52, 51, 54, 52, 55, 53}, m) // 3 moves: node1->slot1, node3->slot2, node4->slot3
	m = treePathMoves(m[:0], 50, []int{0, 1})
	require.Equal(t, []int32{0}, m) // a path that already sits in place needs no moves
	// no move reads a slot an earlier move wrote
	for _, path := range [][]int{{2, 3, 5}, {1, 2}, {4}, {0, 2, 6, 9}} {
		m := treePathMoves(nil, 0, path)
		written := map[int32]bool{}
		for i := 0; i < int(m[0]); i++ {
			src, dst := m[1+2*i], m[2+2*i]
			require.False(t, written[src], "path %v reads written slot %d", path, src)
			written[dst] = true
		}
	}
}

func TestPathProbTreeKeepsClosureAndBudget(t *testing.T) {
	b := tree.NewBuilder()
	b.Add([]int32{1, 2, 3, 4, 5, 6, 7, 8}, 10)
	b.Add([]int32{1, 2, 9, 9}, 3)
	b.Add([]int32{5, 5, 5}, 1)
	got := pathProbTree(b.Build(100), 0.9, 0.9, 0.05, 6)
	require.LessOrEqual(t, got.Len(), 6)
	for i, nd := range got.Nodes {
		require.Less(t, nd.Parent, int32(i), "parents precede children")
		if i > 0 && nd.Parent >= 0 {
			require.GreaterOrEqual(t, got.Nodes[nd.Parent].Weight, nd.Weight, "scores fall along a path")
		}
	}
	require.Equal(t, int32(1), got.Nodes[0].Token)
}

// markov is a first-order token model over 4 tokens; the tree verifier must emit exactly its
// distribution however the tree is shaped.
var markov = [4][4]float32{{0.1, 0.5, 0.3, 0.1}, {0.4, 0.1, 0.1, 0.4}, {0.25, 0.25, 0.25, 0.25}, {0.7, 0.1, 0.1, 0.1}}

func markovCands(prev int32) []candidate {
	cs := make([]candidate, 4)
	for i := range cs {
		cs[i] = candidate{id: int32(i), prob: markov[prev][i]}
	}
	return cs
}

func TestTreeAcceptSamplingExactDistribution(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	// A tree for every last token: two branches, one of them deeper.
	treeFor := func(last int32) *tree.Tree {
		a, b, c := (last+1)%4, (last+2)%4, (last+3)%4
		return &tree.Tree{Nodes: []tree.Node{
			{Token: a, Parent: -1}, {Token: b, Parent: -1}, {Token: c, Parent: 0}, {Token: a, Parent: 0}, {Token: b, Parent: 2},
		}}
	}
	round := func(last int32) []int32 {
		tr := treeFor(last)
		acc, bonus := treeAcceptSampling(tr, func(slot int, path []int) []candidate {
			prev := last
			if slot > 0 {
				prev = tr.Nodes[slot-1].Token
			}
			return markovCands(prev)
		}, rng)
		var out []int32
		for _, nd := range acc {
			out = append(out, tr.Nodes[nd].Token)
		}
		return append(out, bonus)
	}
	const N = 200000
	var joint [4][4]float64
	for i := 0; i < N; i++ {
		var seq []int32
		last := int32(0)
		for len(seq) < 2 {
			e := round(last)
			seq = append(seq, e...)
			last = e[len(e)-1]
		}
		joint[seq[0]][seq[1]]++
	}
	for a := 0; a < 4; a++ {
		for b := 0; b < 4; b++ {
			want := float64(markov[0][a]) * float64(markov[a][b])
			got := joint[a][b] / N
			sd := math.Sqrt(want * (1 - want) / N)
			require.InDeltaf(t, want, got, 5*sd+1e-4, "P(%d,%d)", a, b)
		}
	}
}

func TestTreeAcceptGreedyEqualsSequential(t *testing.T) {
	tr := &tree.Tree{Nodes: []tree.Node{{Token: 5, Parent: -1}, {Token: 6, Parent: -1}, {Token: 7, Parent: 1}, {Token: 8, Parent: 2}}}
	// the model follows 6 -> 7 -> 9 (not 8): accepted nodes 1, 2 then bonus 9
	choice := []int32{6, 0, 7, 9, 0}
	acc, bonus := treeAcceptGreedy(tr, choice)
	require.Equal(t, []int{1, 2}, acc)
	require.Equal(t, int32(9), bonus)
}
