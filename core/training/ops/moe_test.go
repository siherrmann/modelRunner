package ops_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func denseW(rng *rand.Rand, std float64, out, in int) ops.Weight {
	return ops.NewDense(&ops.Param{Name: "w", W: gradcheck.Randn(rng, std, out, in)})
}

func tinyMoE(rng *rand.Rand, sigmoid, renorm bool, scale float32, shared bool, stopGrad bool) *ops.MoE {
	const h, ne, k, it = 6, 5, 2, 4
	m := &ops.MoE{Name: "moe", Hidden: h, NExperts: ne, TopK: k, Inter: it, Sigmoid: sigmoid, Renorm: renorm, Scale: scale, RouterStopGrad: stopGrad,
		Router: denseW(rng, 1.5, ne, h)}
	for e := 0; e < ne; e++ {
		m.Gate = append(m.Gate, denseW(rng, 0.6, it, h))
		m.Up = append(m.Up, denseW(rng, 0.6, it, h))
		m.Down = append(m.Down, denseW(rng, 0.6, h, it))
	}
	if shared {
		m.SharedGate, m.SharedUp, m.SharedDown = denseW(rng, 0.6, 3, h), denseW(rng, 0.6, 3, h), denseW(rng, 0.6, h, 3)
	}
	return m
}

func TestMoEGradients(t *testing.T) {
	rng := rand.New(rand.NewSource(21))
	for _, tc := range []struct {
		name            string
		sigmoid, renorm bool
		scale           float32
		shared          bool
	}{
		{"sigmoid renorm shared", true, true, 1, true},
		{"sigmoid no-renorm scaled", true, false, 0.5, false},
		{"softmax no-renorm", false, false, 1, true},
		{"softmax renorm", false, true, 2, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := tinyMoE(rng, tc.sigmoid, tc.renorm, tc.scale, tc.shared, false)
			x := gradcheck.Randn(rng, 1, 7, 6)
			gradcheck.Op(t, tc.name, m, []*tensor.T{x}, gradcheck.Options{Eps: 1e-3, ATol: 2e-3, RTol: 3e-2, MaxElems: -1})
		})
	}
}

// A token only depends on itself (no mixing across the batch).
func TestMoETokenIndependence(t *testing.T) {
	rng := rand.New(rand.NewSource(23))
	m := tinyMoE(rng, true, true, 1, true, false)
	x := gradcheck.Randn(rng, 1, 4, 6)
	full, _ := m.Forward([]*tensor.T{x})
	one := tensor.FromData(append([]float32(nil), x.Data[2*6:3*6]...), 1, 6)
	solo, _ := m.Forward([]*tensor.T{one})
	for j := 0; j < 6; j++ {
		if d := full.Data[2*6+j] - solo.Data[j]; d > 1e-5 || d < -1e-5 {
			t.Fatalf("token 2 differs when processed alone: %v vs %v", full.Data[2*6+j], solo.Data[j])
		}
	}
}

func TestMoE_Kind(t *testing.T) {
	t.Run("is moe", func(t *testing.T) {
		assert.Equal(t, "moe", (&ops.MoE{}).Kind())
	})
}

func TestMoE_Forward(t *testing.T) {
	rng := rand.New(rand.NewSource(24))
	x := gradcheck.Randn(rng, 1, 3, 6)
	t.Run("no stated scale means 1", func(t *testing.T) {
		m := tinyMoE(rng, true, true, 1, true, false)
		want, _ := m.Forward([]*tensor.T{x})
		m.Scale = 0
		got, _ := m.Forward([]*tensor.T{x})
		assert.Equal(t, want.Data, got.Data)
	})
	t.Run("refuses another input width", func(t *testing.T) {
		requirePanic(t, `moe "moe": input width 5, want 6`, func() { tinyMoE(rng, true, true, 1, false, false).Forward([]*tensor.T{tensor.New(1, 5)}) })
	})
	t.Run("refuses missing expert weights", func(t *testing.T) {
		m := tinyMoE(rng, true, true, 1, false, false)
		m.Up = m.Up[:3]
		requirePanic(t, "5/3/5 expert weights for 5 experts", func() { m.Forward([]*tensor.T{x}) })
	})
}

func TestMoE_Backward(t *testing.T) {
	rng := rand.New(rand.NewSource(25))
	x := gradcheck.Randn(rng, 1, 5, 6)
	back := func(m *ops.MoE, saved any) []float32 {
		y, sv := m.Forward([]*tensor.T{x})
		if saved != nil {
			sv = nil
		}
		return m.Backward(&ops.BackCtx{In: []*tensor.T{x}, Out: y, Saved: sv, NeedIn: []bool{true}}, y)[0].Data
	}
	t.Run("skips a gradient nobody needs", func(t *testing.T) {
		assertNoInputGrad(t, tinyMoE(rng, true, true, 1, false, false), x)
	})
	t.Run("routes again when the routing was not kept", func(t *testing.T) {
		m := tinyMoE(rng, false, true, 1, true, false)
		assert.Equal(t, back(m, nil), back(m, "drop"))
	})
	t.Run("a stopped router gradient is exact where the routing weights are constant", func(t *testing.T) {
		m := tinyMoE(rng, true, true, 1, true, true)
		m.TopK = 1 // one renormalised score is always 1
		gradcheck.Op(t, "stopgrad", m, []*tensor.T{x}, gradcheck.Options{Eps: 1e-3, ATol: 2e-3, RTol: 3e-2, MaxElems: -1})
	})
	t.Run("a stopped router gradient misses the routing weights elsewhere", func(t *testing.T) {
		m := tinyMoE(rng, true, false, 1, false, false)
		full := back(m, nil)
		m.RouterStopGrad = true
		stopped := back(m, nil)
		require.Len(t, stopped, len(full))
		assert.NotEqual(t, full, stopped)
	})
}
