package optim

import (
	"math"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewAdamW(t *testing.T) {
	t.Run("usual defaults", func(t *testing.T) {
		o := NewAdamW(0.01)
		assert.Equal(t, 0.9, o.Beta1)
		assert.Equal(t, 0.999, o.Beta2)
		assert.Equal(t, 1e-8, o.Eps)
		assert.Equal(t, 0.01, o.WeightDecay)
		assert.Equal(t, 0, o.Steps())
	})
}

func TestAdamW_Steps(t *testing.T) {
	t.Run("counts every step", func(t *testing.T) {
		o := NewAdamW(0)
		o.Step(nil, 0.1)
		o.Step(nil, 0.1)
		assert.Equal(t, 2, o.Steps())
	})
}

func TestAdamW_Step(t *testing.T) {
	t.Run("first step moves by lr against the gradient sign", func(t *testing.T) {
		o := NewAdamW(0)
		p := param([]float32{1, 1}, []float32{0.5, -2})
		o.Step([]*ops.Param{p}, 0.1)
		assert.InDeltaSlice(t, []float32{0.9, 1.1}, p.W.Data, 1e-6)
	})
	t.Run("weight decay is decoupled", func(t *testing.T) {
		o := NewAdamW(0.5)
		p := param([]float32{2}, []float32{1})
		o.Step([]*ops.Param{p}, 0.1)
		assert.InDelta(t, 2-0.1*(1+0.5*2), float64(p.W.Data[0]), 1e-6)
	})
	t.Run("matches the reference over two steps", func(t *testing.T) {
		o := NewAdamW(0)
		p := param([]float32{0}, []float32{1})
		o.Step([]*ops.Param{p}, 0.1)
		p.G.Data[0] = 3
		o.Step([]*ops.Param{p}, 0.1)
		m := 0.9*0.1 + 0.1*3
		v := 0.999*0.001 + 0.001*9
		upd := (m / (1 - 0.81)) / (math.Sqrt(v/(1-0.999*0.999)) + 1e-8)
		assert.InDelta(t, -0.1-0.1*upd, float64(p.W.Data[0]), 1e-5)
	})
	t.Run("frozen and gradient-less params are skipped", func(t *testing.T) {
		o := NewAdamW(0.1)
		frozen := param([]float32{1}, []float32{1})
		frozen.Trainable = false
		noGrad := param([]float32{1}, nil)
		o.Step([]*ops.Param{frozen, noGrad}, 0.1)
		assert.Equal(t, float32(1), frozen.W.Data[0])
		assert.Equal(t, float32(1), noGrad.W.Data[0])
		assert.Empty(t, o.m)
	})
	t.Run("touches the weight of a device-resident param", func(t *testing.T) {
		p := param([]float32{1}, []float32{1})
		p.W.Dev = struct{}{}
		NewAdamW(0).Step([]*ops.Param{p}, 0.1)
		assert.True(t, p.W.DevStale)
	})
}

func TestAdamW_Snapshot(t *testing.T) {
	t.Run("deep copy of the moments", func(t *testing.T) {
		o := NewAdamW(0)
		p := param([]float32{1}, []float32{1})
		o.Step([]*ops.Param{p}, 0.1)
		s := o.Snapshot().(State)
		assert.Equal(t, 1, s.t)
		require.Contains(t, s.m, p)
		o.m[p][0], o.v[p][0] = 42, 42
		assert.NotEqual(t, float32(42), s.m[p][0])
		assert.NotEqual(t, float32(42), s.v[p][0])
	})
}

func TestAdamW_Restore(t *testing.T) {
	t.Run("replays the same update after a rollback", func(t *testing.T) {
		o := NewAdamW(0)
		p := param([]float32{1}, []float32{1})
		o.Step([]*ops.Param{p}, 0.1)
		snap := o.Snapshot()
		w := p.W.Data[0]
		o.Step([]*ops.Param{p}, 0.1)
		after := p.W.Data[0]

		o.Restore(snap)
		assert.Equal(t, 1, o.Steps())
		p.W.Data[0] = w
		o.Step([]*ops.Param{p}, 0.1)
		assert.Equal(t, after, p.W.Data[0])
	})
	t.Run("the restored state is a copy of the snapshot", func(t *testing.T) {
		o := NewAdamW(0)
		p := param([]float32{1}, []float32{1})
		o.Step([]*ops.Param{p}, 0.1)
		snap := o.Snapshot()
		o.Restore(snap)
		o.m[p][0] = 42
		assert.NotEqual(t, float32(42), snap.(State).m[p][0])
	})
	t.Run("panics on a foreign state", func(t *testing.T) {
		assert.Panics(t, func() { NewAdamW(0).Restore(1) })
	})
}

func TestGlobalNorm(t *testing.T) {
	t.Run("L2 norm over every gradient", func(t *testing.T) {
		ps := []*ops.Param{param([]float32{0}, []float32{3}), param([]float32{0, 0}, []float32{0, 4}), param([]float32{0}, nil)}
		assert.InDelta(t, 5.0, GlobalNorm(ps), 1e-12)
	})
	t.Run("no gradients is zero", func(t *testing.T) {
		assert.Equal(t, 0.0, GlobalNorm(nil))
	})
}

func TestScaleGrads(t *testing.T) {
	t.Run("multiplies every gradient", func(t *testing.T) {
		a, b := param([]float32{0, 0}, []float32{1, -2}), param([]float32{0}, nil)
		a.G.Dev = struct{}{}
		ScaleGrads([]*ops.Param{a, b}, 0.5)
		assert.Equal(t, []float32{0.5, -1}, a.G.Data)
		assert.True(t, a.G.DevStale)
		assert.Nil(t, b.G)
	})
}

func TestClipGlobalNorm(t *testing.T) {
	cases := []struct {
		name string
		max  float64
		want []float32
	}{
		{"clips above max", 1, []float32{0.6, 0.8}},
		{"keeps below max", 10, []float32{3, 4}},
		{"max zero disables", 0, []float32{3, 4}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			p := param([]float32{0, 0}, []float32{3, 4})
			n := ClipGlobalNorm([]*ops.Param{p}, c.max)
			assert.InDelta(t, 5.0, n, 1e-12, "the norm before clipping")
			assert.InDeltaSlice(t, c.want, p.G.Data, 1e-6)
		})
	}
}

func TestConstant(t *testing.T) {
	t.Run("flat rate", func(t *testing.T) {
		s := Constant(0.3)
		assert.Equal(t, 0.3, s(0))
		assert.Equal(t, 0.3, s(1000))
	})
}

func TestWarmupConstant(t *testing.T) {
	t.Run("ramps then stays at peak", func(t *testing.T) {
		s := WarmupConstant(1, 4)
		require.Equal(t, []float64{0.25, 0.5, 0.75, 1, 1, 1}, []float64{s(0), s(1), s(2), s(3), s(4), s(100)})
	})
	t.Run("no warmup", func(t *testing.T) {
		require.Equal(t, 2.0, WarmupConstant(2, 0)(0), "no warmup")
	})
}

func TestWarmupCosine(t *testing.T) {
	t.Run("warmup then half cosine to the floor", func(t *testing.T) {
		s := WarmupCosine(1, 2, 12, 0.1)
		require.Equal(t, 0.5, s(0))
		require.Equal(t, 1.0, s(2), "the peak right after the warmup")
		require.InDelta(t, 0.55, s(7), 1e-12, "halfway between peak and floor")
		require.InDelta(t, 0.1, s(12), 1e-12, "the floor at the last step")
		require.InDelta(t, 0.1, s(50), 1e-12, "and after it")
	})
	t.Run("total within the warmup stays at peak", func(t *testing.T) {
		s := WarmupCosine(2, 4, 4, 0.1)
		assert.Equal(t, 2.0, s(4))
		assert.Equal(t, 2.0, s(100))
	})
}

func TestAdamW_ScaleClip(t *testing.T) {
	t.Run("scales then clips and returns the scaled norm", func(t *testing.T) {
		p := param([]float32{0, 0}, []float32{6, 8})
		n := NewAdamW(0).ScaleClip([]*ops.Param{p}, 0.5, 1)
		assert.InDelta(t, 5.0, n, 1e-6)
		assert.InDeltaSlice(t, []float32{0.6, 0.8}, p.G.Data, 1e-6)
	})
}
