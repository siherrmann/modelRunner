package autograd_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestBuilder_Add(t *testing.T) {
	t.Run("returns the output name so that calls chain", func(t *testing.T) {
		b := autograd.NewBuilder("x")
		assert.Equal(t, "y", b.Add(&ops.Scale{Factor: 1}, "y", "x"))
	})
	t.Run("refuses an input nobody defined", func(t *testing.T) {
		requirePanic(t, `node "y" reads undefined value "z"`, func() { autograd.NewBuilder("x").Add(&ops.Scale{}, "y", "z") })
	})
	t.Run("refuses a second definition", func(t *testing.T) {
		requirePanic(t, `value "x" defined twice`, func() { autograd.NewBuilder("x").Add(&ops.Scale{}, "x", "x") })
	})
}

// paramGraph has two layers that share matrix w, the second one with a bias.
func paramGraph() (g *autograd.Graph, w, bias *ops.Param) {
	w, bias = param("w", false, []float32{1, 2, 3, 4}, 2, 2), param("b", true, []float32{5, 6}, 2)
	b := autograd.NewBuilder("x")
	h := b.Add(&ops.Linear{Name: "l1", W: ops.NewDense(w)}, "h", "x")
	b.Add(&ops.Linear{Name: "l2", W: ops.NewDense(w), Bias: bias}, "y", h)
	return b.Build(), w, bias
}

func TestGraph_Params(t *testing.T) {
	t.Run("lists a shared parameter once, in node order", func(t *testing.T) {
		g, w, bias := paramGraph()
		assert.Equal(t, []*ops.Param{w, bias}, g.Params())
	})
}

func TestGraph_Trainable(t *testing.T) {
	t.Run("follows the current marks", func(t *testing.T) {
		g, w, bias := paramGraph()
		assert.Equal(t, []*ops.Param{bias}, g.Trainable())
		w.Trainable, bias.Trainable = true, false
		assert.Equal(t, []*ops.Param{w}, g.Trainable())
	})
}

func TestGraph_ZeroGrad(t *testing.T) {
	t.Run("clears what backward accumulated", func(t *testing.T) {
		g, _, bias := paramGraph()
		r, err := g.Forward(map[string]*tensor.T{"x": tensor.FromData([]float32{1, 1}, 1, 2)}, []string{"y"}, autograd.Options{})
		require.NoError(t, err)
		seed := map[string]*tensor.T{"y": tensor.FromData([]float32{2, 3}, 1, 2)}
		require.NoError(t, r.Backward(seed))
		require.Equal(t, []float32{2, 3}, bias.G.Data)
		g.ZeroGrad()
		assert.Equal(t, []float32{0, 0}, bias.G.Data)
	})
}

func TestGraph_Forward(t *testing.T) {
	x := tensor.FromData([]float32{1, -2}, 1, 2)
	ran := 0
	b := autograd.NewBuilder("x")
	b.Add(&ops.Scale{Factor: 3}, "a", "x")
	b.Add(counted{&ops.Scale{Factor: 5}, &ran}, "unused", "a")
	b.Add(&ops.Add{}, "sum", "a", "x")
	g := b.Build()
	t.Run("computes the target and skips what it does not depend on", func(t *testing.T) {
		r, err := g.Forward(map[string]*tensor.T{"x": x}, []string{"sum"}, autograd.Options{})
		require.NoError(t, err)
		assert.Equal(t, []float32{4, -8}, r.Value("sum").Data)
		assert.Zero(t, ran)
		assert.Nil(t, r.Value("unused"))
	})
	t.Run("names a missing input", func(t *testing.T) {
		_, err := g.Forward(nil, []string{"sum"}, autograd.Options{})
		assert.ErrorContains(t, err, `missing input "x"`)
	})
	t.Run("names an unknown target", func(t *testing.T) {
		_, err := g.Forward(map[string]*tensor.T{"x": x}, []string{"nope"}, autograd.Options{})
		assert.ErrorContains(t, err, `unknown target "nope"`)
	})
}

func TestRun_Value(t *testing.T) {
	b := autograd.NewBuilder("x")
	b.BeginBlock()
	b.Add(&ops.Scale{Factor: 2}, "inner", "x")
	b.Add(&ops.Scale{Factor: 2}, "outer", "inner")
	b.EndBlock()
	r, err := b.Build().Forward(map[string]*tensor.T{"x": tensor.FromData([]float32{1}, 1, 1)}, []string{"outer"}, autograd.Options{Checkpoint: true})
	require.NoError(t, err)
	t.Run("keeps a target and drops the inside of a checkpointed block", func(t *testing.T) {
		assert.Equal(t, []float32{4}, r.Value("outer").Data)
		assert.Nil(t, r.Value("inner"))
	})
	t.Run("knows no value of another name", func(t *testing.T) {
		assert.Nil(t, r.Value("nope"))
	})
}

// diamond is a graph with everything the reference counting of a device run has to get right: a frozen prefix, a value with several readers,
// a product whose frozen side needs no gradient, checkpoint blocks, and a value of one block read by a later one.
//
//	x -> a (frozen) -> b (trainable) -> c = gelu(b) -> d = b + c -> e = d * a -> f (trainable) -> y = f + b
func diamond(rng *rand.Rand, wrap func(name string, op ops.Op) ops.Op) *autograd.Graph {
	lin := func(name string, train bool) ops.Op {
		p := &ops.Param{Name: name, W: gradcheck.Randn(rng, 0.4, 5, 5), Trainable: train}
		return wrap(name, &ops.Linear{Name: name, W: ops.NewDense(p)})
	}
	b := autograd.NewBuilder("x")
	b.Add(lin("a", false), "a", "x")
	b.BeginBlock()
	b.Add(lin("b", true), "b", "a")
	b.Add(wrap("c", &ops.Act{Fn: ops.ActGELU}), "c", "b")
	b.Add(wrap("d", &ops.Add{}), "d", "b", "c")
	b.EndBlock()
	b.BeginBlock()
	b.Add(wrap("e", &ops.Mul{}), "e", "d", "a")
	b.Add(lin("f", true), "f", "e")
	b.EndBlock()
	b.Add(wrap("y", &ops.Add{}), "y", "f", "b")
	return b.Build()
}

// pass runs forward and backward and returns the output and the parameter gradients.
func pass(t *testing.T, g *autograd.Graph, x, seed *tensor.T, opt autograd.Options) (out []float32, grads [][]float32) {
	t.Helper()
	g.ZeroGrad()
	r, err := g.Forward(map[string]*tensor.T{"x": x}, []string{"y"}, opt)
	require.NoError(t, err)
	out = append(out, r.Value("y").Host()...)
	require.NoError(t, r.Backward(map[string]*tensor.T{"y": seed}))
	r.Close()
	r.Close() // a second time is allowed
	for _, p := range g.Trainable() {
		grads = append(grads, append([]float32(nil), p.G.Host()...))
	}
	return out, grads
}

func TestRun_Backward(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	x, seed := gradcheck.Randn(rng, 1, 4, 5), gradcheck.Randn(rng, 1, 4, 5)
	host := func(_ string, op ops.Op) ops.Op { return onHost{op} }

	for _, ckpt := range []bool{false, true} {
		t.Run(map[bool]string{false: "stored", true: "checkpointed"}[ckpt]+" activations give the gradient of finite differences", func(t *testing.T) {
			g := diamond(rand.New(rand.NewSource(2)), host)
			opt := autograd.Options{Checkpoint: ckpt}
			var xs []*tensor.T
			for _, p := range g.Trainable() {
				xs = append(xs, p.W)
			}
			require.Len(t, xs, 2)
			loss := func() float64 {
				r, err := g.Forward(map[string]*tensor.T{"x": x}, []string{"y"}, opt)
				require.NoError(t, err)
				var s float64
				for i, v := range r.Value("y").Data {
					s += float64(v) * float64(seed.Data[i])
				}
				return s
			}
			gradcheck.Func(t, "diamond", xs, loss, func() []*tensor.T {
				pass(t, g, x, seed, opt)
				var gs []*tensor.T
				for _, p := range g.Trainable() {
					gs = append(gs, p.G)
				}
				return gs
			}, gradcheck.Options{MaxElems: -1})
		})
	}

	wantOut, wantGrads := pass(t, diamond(rand.New(rand.NewSource(2)), host), x, seed, autograd.Options{})
	for name, wrap := range map[string]func(string, ops.Op) ops.Op{
		"all ops on the device": func(_ string, op ops.Op) ops.Op { return onDevice{op} },
		"no op on the device":   host,
		"host and device ops mixed": func(n string, op ops.Op) ops.Op {
			if n == "a" || n == "c" || n == "f" {
				return onHost{op}
			}
			return onDevice{op}
		},
		"device and host ops mixed": func(n string, op ops.Op) ops.Op {
			if n == "a" || n == "c" || n == "f" {
				return onDevice{op}
			}
			return onHost{op}
		},
	} {
		for _, ckpt := range []bool{false, true} {
			t.Run(name+map[bool]string{false: "", true: " with checkpoints"}[ckpt]+" equals the host run and leaks nothing", func(t *testing.T) {
				dev := newFakeDev()
				out, grads := pass(t, diamond(rand.New(rand.NewSource(2)), wrap), x.Clone(), seed.Clone(), autograd.Options{Checkpoint: ckpt, Device: dev})
				assert.Equal(t, wantOut, out)
				assert.Equal(t, wantGrads, grads)
				assert.Equal(t, 0, dev.transient(), "device buffers left after Close")
				assert.Positive(t, dev.adds, "the readers of b sum their gradients on the device")
			})
		}
	}

	t.Run("names an unknown seed", func(t *testing.T) {
		r, err := diamond(rng, host).Forward(map[string]*tensor.T{"x": x}, []string{"y"}, autograd.Options{})
		require.NoError(t, err)
		assert.ErrorContains(t, r.Backward(map[string]*tensor.T{"nope": seed}), `unknown seed "nope"`)
	})
}

func TestRun_Close(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	x, seed := gradcheck.Randn(rng, 1, 4, 5), gradcheck.Randn(rng, 1, 4, 5)
	device := func(_ string, op ops.Op) ops.Op { return onDevice{op} }
	t.Run("a forward pass without backward returns every buffer", func(t *testing.T) {
		dev := newFakeDev()
		r, err := diamond(rng, device).Forward(map[string]*tensor.T{"x": x.Clone()}, []string{"y"}, autograd.Options{Device: dev})
		require.NoError(t, err)
		require.Positive(t, dev.transient())
		r.Close()
		assert.Equal(t, 0, dev.transient())
		assert.Nil(t, r.Value("y"))
	})
	t.Run("a host run keeps its values", func(t *testing.T) {
		r, err := diamond(rng, func(_ string, op ops.Op) ops.Op { return onHost{op} }).Forward(map[string]*tensor.T{"x": x}, []string{"y"}, autograd.Options{})
		require.NoError(t, err)
		r.Close()
		assert.NotNil(t, r.Value("y"))
	})
	for _, ckpt := range []bool{false, true} {
		t.Run("buffers of the frozen cache survive the run until the cache is cleared"+map[bool]string{false: "", true: " with checkpoints"}[ckpt], func(t *testing.T) {
			dev := newFakeDev()
			g := diamond(rand.New(rand.NewSource(2)), device)
			cache := autograd.NewFrozenCache(1 << 20)
			opt := autograd.Options{Device: dev, Frozen: cache, Checkpoint: ckpt}
			first, firstGrads := pass(t, g, x.Clone(), seed.Clone(), opt)
			assert.Equal(t, 1, dev.transient(), "the output of the frozen layer")
			second, secondGrads := pass(t, g, x.Clone(), seed.Clone(), opt)
			assert.Equal(t, first, second)
			assert.Equal(t, firstGrads, secondGrads)
			hits, misses := cache.Stats()
			assert.Equal(t, []int{1, 1}, []int{hits, misses})
			cache.Clear()
			assert.Equal(t, 0, dev.transient())
		})
	}
	t.Run("a hit of the host tier uploads buffers that belong to the run", func(t *testing.T) {
		dev := newFakeDev()
		g := diamond(rand.New(rand.NewSource(2)), device)
		cache := autograd.NewFrozenCache(0)
		cache.SetHostBudget(1 << 20)
		opt := autograd.Options{Device: dev, Frozen: cache}
		first, _ := pass(t, g, x.Clone(), seed.Clone(), opt)
		second, _ := pass(t, g, x.Clone(), seed.Clone(), opt)
		assert.Equal(t, first, second)
		hits, _ := cache.Stats()
		assert.Equal(t, 1, hits)
		assert.Equal(t, 0, dev.transient())
	})
}
