package autograd_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/internal/torchtest"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// counted counts how often a node's forward ran.
type counted struct {
	ops.Op
	n *int
}

func (c counted) Forward(in []*tensor.T) (*tensor.T, any) {
	*c.n++
	return c.Op.Forward(in)
}

type net struct {
	g          *autograd.Graph
	frozenRuns *int
	upperRuns  *int
	trainable  *ops.Param
}

// build: x -> a (frozen) -> b (frozen) -> c (trainable) -> d (frozen head); a, b in one block with c.
func build(rng *rand.Rand) net {
	lin := func(name string, out, in int, train bool) (*ops.Linear, *ops.Param) {
		p := &ops.Param{Name: name, W: gradcheck.Randn(rng, 0.3, out, in), Trainable: train}
		return &ops.Linear{Name: name, W: ops.NewDense(p)}, p
	}
	a, _ := lin("a", 6, 5, false)
	b, _ := lin("b", 6, 6, false)
	c, pc := lin("c", 6, 6, true)
	d, _ := lin("d", 4, 6, false)
	var fr, up int
	bld := autograd.NewBuilder("x")
	bld.BeginBlock()
	h := bld.Add(counted{a, &fr}, "a", "x")
	h = bld.Add(counted{b, &fr}, "b", h)
	h = bld.Add(counted{c, &up}, "c", h)
	bld.EndBlock()
	bld.Add(counted{d, &up}, "d", h)
	return net{g: bld.Build(), frozenRuns: &fr, upperRuns: &up, trainable: pc}
}

func forwardBackward(t *testing.T, n net, x *tensor.T, opt autograd.Options, seed *tensor.T) []float32 {
	t.Helper()
	run, err := n.g.Forward(map[string]*tensor.T{"x": x}, []string{"d"}, opt)
	if err != nil {
		t.Fatal(err)
	}
	defer run.Close()
	out := append([]float32(nil), run.Value("d").Data...)
	n.trainable.ZeroGrad()
	if err := run.Backward(map[string]*tensor.T{"d": seed}); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestFrozenCacheSkipsTheFrozenPartAndKeepsGradients(t *testing.T) {
	for _, checkpoint := range []bool{false, true} {
		rng := rand.New(rand.NewSource(1))
		n := build(rng)
		x := gradcheck.Randn(rng, 1, 7, 5)
		seed := gradcheck.Randn(rng, 1, 7, 4)
		cache := autograd.NewFrozenCache(1 << 20)
		opt := autograd.Options{Checkpoint: checkpoint, Frozen: cache}

		want := forwardBackward(t, n, x, autograd.Options{Checkpoint: checkpoint}, seed)
		wantGrad := append([]float32(nil), n.trainable.G.Data...)
		*n.frozenRuns = 0

		for pass := 0; pass < 3; pass++ {
			got := forwardBackward(t, n, x, opt, seed)
			if e := torchtest.RelRMS(got, want); e > 1e-6 {
				t.Errorf("checkpoint=%v pass %d: output differs (%.2e)", checkpoint, pass, e)
			}
			if e := torchtest.RelRMS(n.trainable.G.Data, wantGrad); e > 1e-6 {
				t.Errorf("checkpoint=%v pass %d: gradient differs (%.2e)", checkpoint, pass, e)
			}
		}
		if *n.frozenRuns != 2 {
			t.Errorf("checkpoint=%v: the frozen nodes ran %d times in 3 passes, want 2 (once)", checkpoint, *n.frozenRuns)
		}
		if h, m := cache.Stats(); h != 2 || m != 1 {
			t.Errorf("checkpoint=%v: %d hits %d misses, want 2 and 1", checkpoint, h, m)
		}
	}
}

func TestFrozenCacheFollowsTheParameters(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	n := build(rng)
	x := gradcheck.Randn(rng, 1, 7, 5)
	seed := gradcheck.Randn(rng, 1, 7, 4)
	cache := autograd.NewFrozenCache(1 << 20)
	opt := autograd.Options{Frozen: cache}

	before := forwardBackward(t, n, x, opt, seed)
	for i := range n.trainable.W.Data {
		n.trainable.W.Data[i] += 0.1 // a training step
	}
	after := forwardBackward(t, n, x, opt, seed)
	exact := forwardBackward(t, n, x, autograd.Options{}, seed)
	if torchtest.RelRMS(after, before) < 1e-3 {
		t.Fatal("the update changed nothing; the test is vacuous")
	}
	if e := torchtest.RelRMS(after, exact); e > 1e-6 {
		t.Errorf("after a parameter update the cached run differs from an uncached one (%.2e)", e)
	}

	// freezing the parameter changes which nodes are frozen: the old entry must not be served
	n.trainable.Trainable = false
	frozenOut := forwardBackward(t, n, x, opt, nil)
	if e := torchtest.RelRMS(frozenOut, exact); e > 1e-6 {
		t.Errorf("frozen graph differs (%.2e)", e)
	}

	// another input is another entry
	x2 := gradcheck.Randn(rng, 1, 7, 5)
	n.trainable.Trainable = true
	if e := torchtest.RelRMS(forwardBackward(t, n, x2, opt, seed), forwardBackward(t, n, x2, autograd.Options{}, seed)); e > 1e-6 {
		t.Errorf("a second input is served wrongly (%.2e)", e)
	}
}

func TestFrozenCacheEvictsLeastRecentlyUsedWithinItsBudget(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	n := build(rng)
	seed := gradcheck.Randn(rng, 1, 7, 4)
	// the boundary is one [7,6] tensor = 168 bytes: room for exactly two entries
	cache := autograd.NewFrozenCache(400)
	opt := autograd.Options{Frozen: cache}
	xs := []*tensor.T{gradcheck.Randn(rng, 1, 7, 5), gradcheck.Randn(rng, 1, 7, 5), gradcheck.Randn(rng, 1, 7, 5)}
	for _, x := range xs {
		forwardBackward(t, n, x, opt, seed)
	}
	if cache.Bytes() > 400 {
		t.Errorf("cache holds %d bytes over its budget", cache.Bytes())
	}
	h0, _ := cache.Stats()
	forwardBackward(t, n, xs[2], opt, seed) // the newest is still there
	forwardBackward(t, n, xs[0], opt, seed) // the oldest was evicted
	if h, _ := cache.Stats(); h != h0+1 {
		t.Errorf("want exactly one more hit, got %d", h-h0)
	}
	cache.Clear()
	if cache.Bytes() != 0 {
		t.Errorf("Clear left %d bytes", cache.Bytes())
	}
}

// The host tier alone (no device budget): later passes skip the frozen nodes, outputs and gradients are those of an uncached run, entries
// evict least recently used within their own budget.
func TestFrozenCacheHostTier(t *testing.T) {
	for _, checkpoint := range []bool{false, true} {
		rng := rand.New(rand.NewSource(4))
		n := build(rng)
		x := gradcheck.Randn(rng, 1, 7, 5)
		seed := gradcheck.Randn(rng, 1, 7, 4)
		cache := autograd.NewFrozenCache(0)
		cache.SetHostBudget(1 << 20)
		want := forwardBackward(t, n, x, autograd.Options{Checkpoint: checkpoint}, seed)
		wantGrad := append([]float32(nil), n.trainable.G.Data...)
		*n.frozenRuns = 0
		for pass := 0; pass < 3; pass++ {
			got := forwardBackward(t, n, x, autograd.Options{Checkpoint: checkpoint, Frozen: cache}, seed)
			if e := torchtest.RelRMS(got, want); e > 1e-6 {
				t.Errorf("checkpoint=%v pass %d: output differs (%.2e)", checkpoint, pass, e)
			}
			if e := torchtest.RelRMS(n.trainable.G.Data, wantGrad); e > 1e-6 {
				t.Errorf("checkpoint=%v pass %d: gradient differs (%.2e)", checkpoint, pass, e)
			}
		}
		if *n.frozenRuns != 2 {
			t.Errorf("checkpoint=%v: the frozen nodes ran %d times in 3 passes, want 2 (once)", checkpoint, *n.frozenRuns)
		}
		if h, m := cache.Stats(); h != 2 || m != 1 {
			t.Errorf("checkpoint=%v: %d hits %d misses, want 2 and 1", checkpoint, h, m)
		}
		if cache.HostBytes() != 7*6*4 {
			t.Errorf("host tier holds %d bytes, want %d", cache.HostBytes(), 7*6*4)
		}
	}
	// budget: room for two entries of 168 bytes
	rng := rand.New(rand.NewSource(5))
	n := build(rng)
	seed := gradcheck.Randn(rng, 1, 7, 4)
	cache := autograd.NewFrozenCache(0)
	cache.SetHostBudget(400)
	for i := 0; i < 3; i++ {
		forwardBackward(t, n, gradcheck.Randn(rng, 1, 7, 5), autograd.Options{Frozen: cache}, seed)
	}
	if cache.HostBytes() > 400 {
		t.Errorf("host tier holds %d bytes over its budget", cache.HostBytes())
	}
}

func TestFrozenCache_SetHostBudget(t *testing.T) {
	rng := rand.New(rand.NewSource(6))
	n := build(rng)
	seed := gradcheck.Randn(rng, 1, 7, 4)
	cache := autograd.NewFrozenCache(0)
	cache.SetHostBudget(1 << 20)
	xs := []*tensor.T{gradcheck.Randn(rng, 1, 7, 5), gradcheck.Randn(rng, 1, 7, 5)}
	for _, x := range xs {
		forwardBackward(t, n, x, autograd.Options{Frozen: cache}, seed)
	}
	const entry = 7 * 6 * 4
	require.Equal(t, int64(2*entry), cache.HostBytes())
	t.Run("a smaller budget evicts the oldest entry at once", func(t *testing.T) {
		cache.SetHostBudget(entry)
		assert.Equal(t, int64(entry), cache.HostBytes())
		before, _ := cache.Stats()
		forwardBackward(t, n, xs[1], autograd.Options{Frozen: cache}, seed)
		after, _ := cache.Stats()
		assert.Equal(t, before+1, after, "the newer entry is still served")
	})
	t.Run("an entry over the whole budget is not stored", func(t *testing.T) {
		cache.SetHostBudget(entry - 1)
		require.Zero(t, cache.HostBytes())
		forwardBackward(t, n, xs[0], autograd.Options{Frozen: cache}, seed)
		assert.Zero(t, cache.HostBytes())
	})
}

func TestFrozenCache_getHost(t *testing.T) {
	t.Run("an entry of another frozen set is dropped, not served", func(t *testing.T) {
		rng := rand.New(rand.NewSource(7))
		n := build(rng)
		x, seed := gradcheck.Randn(rng, 1, 7, 5), gradcheck.Randn(rng, 1, 7, 4)
		cache := autograd.NewFrozenCache(0)
		cache.SetHostBudget(1 << 20)
		opt := autograd.Options{Frozen: cache}
		want := forwardBackward(t, n, x, opt, seed)
		n.trainable.Trainable = false // now every node is frozen and the boundary is the output
		assert.Equal(t, want, forwardBackward(t, n, x, opt, seed))
		hits, misses := cache.Stats()
		assert.Equal(t, []int{0, 2}, []int{hits, misses})
		assert.Equal(t, int64(7*4*4), cache.HostBytes(), "only the output [7,4] is held")
	})
}

func TestGraph_inputKey(t *testing.T) {
	t.Run("token ids tell two inputs apart", func(t *testing.T) {
		emb := param("emb", false, []float32{1, 2, 3}, 3, 1)
		b := autograd.NewBuilder("ids")
		b.Add(&ops.Embedding{Table: ops.NewDense(emb)}, "y", "ids")
		g := b.Build()
		cache := autograd.NewFrozenCache(1 << 20)
		for _, id := range []int32{0, 2, 0} {
			r, err := g.Forward(map[string]*tensor.T{"ids": tensor.Ids([]int32{id})}, []string{"y"}, autograd.Options{Frozen: cache})
			require.NoError(t, err)
			assert.Equal(t, []float32{float32(id) + 1}, r.Value("y").Data)
		}
		hits, misses := cache.Stats()
		assert.Equal(t, []int{1, 2}, []int{hits, misses})
	})
}
