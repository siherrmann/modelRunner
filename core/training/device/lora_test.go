package device_test

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// TestDevLoRAFolded: the projection with an adapter, forward and backward, on the folded bf16 path (one multiply over K = in + r / out + r) against
// the host op, for ranks 8..64, with and without bias, and again with the fold disabled (the unfused device ops).
func TestDevLoRAFolded(t *testing.T) {
	s := session(t)
	for _, r := range []int{8, 16, 32, 64} {
		for _, bias := range []bool{false, true} {
			for _, dims := range [][2]int{{256, 192}, {512, 144}} {
				in, out := dims[0], dims[1]
				name := fmt.Sprintf("r%d_bias%v_%dx%d", r, bias, in, out)
				t.Run(name, func(t *testing.T) {
					calls := 0
					mk := func() ops.Op {
						rng := rand.New(rand.NewSource(31))
						dense := ops.NewDense(&ops.Param{Name: "w", W: gradcheck.Randn(rng, 0.05, out, in)})
						var w ops.Weight = frozenW{dense} // hides the GradWeight side (the device weight has none)
						calls++
						if calls%2 == 0 { // runBoth builds the host op first, then the device op
							dw, err := s.UploadDense(dense)
							if err != nil {
								t.Fatal(err)
							}
							w = dw
						}
						l := &ops.Linear{Name: "lin", W: w, LoRA: &ops.LoRA{
							A:       param(rng, "A", 0.05, r, in),
							B:       param(rng, "B", 0.05, out, r),
							Scale:   2,
							Enabled: true,
						}}
						if bias {
							l.Bias = param(rng, "bias", 0.1, out)
						}
						return l
					}
					before := s.LoRACalls()
					runBoth(t, s, opCase{name: name, mk: mk, in: ins(rnd(1, 70, in)), tol: 6e-3})
					if s.LoRACalls() < before+2 {
						t.Errorf("the folded LoRA path did not run (%d calls)", s.LoRACalls()-before)
					}
				})
			}
		}
	}
}

var _ = tensor.New

// frozenW exposes only the Weight methods of the wrapped weight.
type frozenW struct{ ops.Weight }
