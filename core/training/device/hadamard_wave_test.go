package device_test

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
)

// TestHadamardWave: the wave-per-segment Walsh-Hadamard kernel where the device has it (every block size 32..1024, all sign modes, a grouped-value-head permutation) and the
// shared-memory kernel it replaces, against the host op.
func TestHadamardWave(t *testing.T) {
	s := session(t)
	// The wave kernel is a matrix-unit (WMMA) device's variant; a device without it runs the shared-memory kernel alone.
	waves := []bool{false}
	if s.HadamardWave() {
		waves = []bool{true, false}
	}
	defer s.SetHadamardWave(true)
	signs := func(n int) []float32 {
		rng := rand.New(rand.NewSource(3))
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(1 - 2*rng.Intn(2))
		}
		return v
	}
	for _, wave := range waves {
		for _, block := range []int{32, 64, 128, 256, 512, 1024} {
			for _, mode := range []uint32{1, 2, 3} {
				width := 3 * block
				name := fmt.Sprintf("wave=%v/block%d_mode%d", wave, block, mode)
				t.Run(name, func(t *testing.T) {
					s.SetHadamardWave(wave)
					runBoth(t, s, opCase{name: name, mk: func() ops.Op { return &ops.Hadamard{Block: block, Mode: mode, Signs: signs(width)} },
						in: ins(rnd(1, 7, width)), tol: 1e-4})
				})
			}
		}
	}
}
