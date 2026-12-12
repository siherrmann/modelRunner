package ops_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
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
