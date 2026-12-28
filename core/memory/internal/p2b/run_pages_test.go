package p2b

import (
	"bytes"
	"fmt"
	"strconv"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewContext(t *testing.T) {
	t.Run("the hand graph has the recorded channels but no use", func(t *testing.T) {
		x := topicContext(t)
		assert.Equal(t, x.C.N(), x.HandCSR.N())
		v := x.Hand.Snapshot()
		for u := int32(1); u < int32(x.C.N()); u++ {
			for _, e := range v.Neighbors(u) {
				assert.Zero(t, v.Channels(u, e.To)[3])
			}
		}
	})
}

func TestContext_Scenario(t *testing.T) {
	x := topicContext(t)
	t.Run("the same parameters give the cached scenario", func(t *testing.T) {
		assert.Same(t, x.Scenario(0, 20, 1), x.Scenario(0, 20, 1))
	})
	t.Run("other parameters give another scenario", func(t *testing.T) {
		assert.NotSame(t, x.Scenario(0, 20, 1), x.Scenario(0, 20, 2))
		assert.Equal(t, "interleaved-3", x.Scenario(3, 20, 1).Name)
	})
}

func TestContext_Variant(t *testing.T) {
	t.Run("the community layout of the relabelled graph", func(t *testing.T) {
		x := topicContext(t)
		sc := x.Scenario(3, 40, 1)
		assert.Equal(t, sc.Pack("v", sc.Louvain(sc.WG)), x.Variant(sc, "v", x.HandCSR))
	})
}

func TestRunPages(t *testing.T) {
	x := topicContext(t)
	var b bytes.Buffer
	RunPages(&b, x, 60, 4, 1)
	out := b.String()
	t.Run("both arrivals with all six layouts", func(t *testing.T) {
		assert.Contains(t, out, fmt.Sprintf("### sequential arrival (%d nodes, 60 queries)", x.C.N()))
		assert.Contains(t, out, fmt.Sprintf("### interleaved-4 arrival (%d nodes, 60 queries)", x.C.N()))
		for _, l := range []string{"arrival", "random", "provenance (source, position)", "communities (Louvain dendrogram), 4-channel hand", "provenance(dir) + communities", "provenance(2 segments) + communities"} {
			assert.Len(t, tableRows(out, l), 2, l)
		}
	})
	t.Run("provenance is the sequential arrival, not the interleaved one", func(t *testing.T) {
		arr, prov := tableRows(out, "arrival"), tableRows(out, "provenance (source, position)")
		require.Len(t, arr, 2)
		require.Len(t, prov, 2)
		assert.Equal(t, arr[0][1:], prov[0][1:])
		assert.NotEqual(t, arr[1][1:], prov[1][1:])
	})
	t.Run("the acceptance line judges the measured means", func(t *testing.T) {
		com := tableRows(out, "communities (Louvain dendrogram), 4-channel hand")
		require.Len(t, com, 2)
		seq, err := strconv.ParseFloat(com[0][2], 64)
		require.NoError(t, err)
		assert.Contains(t, out, fmt.Sprintf("communities sequential %.2f pages/q (mean) vs 13.6 -> %s; interleaved %s vs", seq, passFail(seq <= 13.6), com[1][2]))
	})
}

func Test_passFail(t *testing.T) {
	t.Run("PASS when the condition holds", func(t *testing.T) { assert.Equal(t, "PASS", passFail(true)) })
	t.Run("FAIL when it does not", func(t *testing.T) { assert.Equal(t, "FAIL", passFail(false)) })
}
