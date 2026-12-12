package gradcheck_test

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// recorder is a TB that counts failures instead of failing the real test.
type recorder struct{ errs []string }

func (r *recorder) Helper()                   {}
func (r *recorder) Logf(string, ...any)       {}
func (r *recorder) Errorf(f string, a ...any) { r.errs = append(r.errs, fmt.Sprintf(f, a...)) }

// wrongBackward wraps an op and corrupts one element's gradient.
type wrongBackward struct {
	ops.Op
	mode string
}

func (w wrongBackward) Backward(bc *ops.BackCtx, d *tensor.T) []*tensor.T {
	g := w.Op.Backward(bc, d)
	switch w.mode {
	case "scaled":
		for i := range g[0].Data {
			g[0].Data[i] *= 1.15
		}
	case "one-element":
		g[0].Data[0] += 0.5
	}
	return g
}

// TestCatchesWrongBackward is the negative control: a checker that cannot fail
// proves nothing about the ops it passed.
func TestCatchesWrongBackward(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	x := gradcheck.Randn(rng, 1, 4, 6)
	good := &ops.Act{Fn: ops.ActGELUTanh}

	r := &recorder{}
	gradcheck.Op(r, "good", good, []*tensor.T{x}, gradcheck.Options{MaxElems: -1})
	if len(r.errs) != 0 {
		t.Fatalf("correct op flagged: %v", r.errs)
	}
	for _, mode := range []string{"scaled", "one-element"} {
		r := &recorder{}
		gradcheck.Op(r, mode, wrongBackward{good, mode}, []*tensor.T{x}, gradcheck.Options{MaxElems: -1})
		if len(r.errs) == 0 {
			t.Fatalf("a %s backward error went undetected", mode)
		}
	}
}
