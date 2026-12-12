package device_test

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// TestDeltaWide128: the two-threads-per-column D = 128 delta-rule kernels (where the device has them) and the one-thread-per-column ones against the host op, over several
// checkpoint spacings, value/key head ratios and sequence lengths that are not a multiple of the spacing.
func TestDeltaWide128(t *testing.T) {
	s := session(t)
	// The wide kernels are a matrix-unit (WMMA) variant; a device without them runs the one-thread-per-column kernels alone.
	wides := []bool{false}
	if s.DeltaWide128() {
		wides = []bool{true, false}
	}
	defer s.SetDeltaWide(true)
	delta := func(nv, nk, d, every int) func() ops.Op {
		return func() ops.Op {
			rng := rand.New(rand.NewSource(8))
			a, dt := tensor.New(nv), tensor.New(nv)
			for i := range a.Data {
				a.Data[i] = float32(-2 + 1.9*rng.Float64())
				dt.Data[i] = float32(-1 + 2*rng.Float64())
			}
			return &ops.GatedDeltaRule{NV: nv, NK: nk, D: d, CheckpointEvery: every,
				A: &ops.Param{Name: "A", W: a, Trainable: true}, DtBias: &ops.Param{Name: "dt", W: dt, Trainable: true}}
		}
	}
	gen := func(T, nv, nk, d int) func(*rand.Rand) []*tensor.T {
		return func(rng *rand.Rand) []*tensor.T {
			return []*tensor.T{gradcheck.Randn(rng, 0.5, T, nk*d), gradcheck.Randn(rng, 0.5, T, nk*d), gradcheck.Randn(rng, 1, T, nv*d),
				gradcheck.Randn(rng, 1, T, nv), gradcheck.Randn(rng, 1, T, nv)}
		}
	}
	type dc struct{ nv, nk, T, every int }
	for _, wide := range wides {
		for _, c := range []dc{{2, 1, 1, 16}, {6, 2, 37, 8}, {6, 2, 65, 16}, {48, 16, 130, 32}, {8, 8, 200, 7}} {
			name := fmt.Sprintf("wide=%v/nv%d_nk%d_T%d_every%d", wide, c.nv, c.nk, c.T, c.every)
			t.Run(name, func(t *testing.T) {
				s.SetDeltaWide(wide)
				runBoth(t, s, opCase{name: name, mk: delta(c.nv, c.nk, 128, c.every), in: gen(c.T, c.nv, c.nk, 128), tol: 5e-4})
			})
		}
	}
}
