// Package gradcheck verifies hand-written backward passes against central
// finite differences.
//
// A wrong backward does not crash: the loss still goes down and the adapter is
// quietly worthless. This is the only thing that reliably catches one, so every
// op and every assembled architecture is run through it in tests.
package gradcheck

import (
	"math"
	"math/rand"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// TB is the subset of testing.TB the checker needs.
type TB interface {
	Helper()
	Errorf(format string, args ...any)
	Logf(format string, args ...any)
}

// Options tunes a check. Zero values pick defaults suited to float32 ops with
// O(1) inputs.
type Options struct {
	Eps      float64 // finite-difference step (default 1e-2)
	RTol     float64 // relative tolerance (default 2e-2)
	ATol     float64 // absolute tolerance (default 2e-3)
	MaxElems int     // elements sampled per tensor (default 24; 0 = default, <0 = all)
	Seed     int64
}

func (o Options) withDefaults() Options {
	if o.Eps == 0 {
		o.Eps = 1e-2
	}
	if o.RTol == 0 {
		o.RTol = 2e-2
	}
	if o.ATol == 0 {
		o.ATol = 2e-3
	}
	if o.MaxElems == 0 {
		o.MaxElems = 24
	}
	return o
}

// Randn fills a tensor with N(0, std^2).
func Randn(rng *rand.Rand, std float64, shape ...int) *tensor.T {
	t := tensor.New(shape...)
	for i := range t.Data {
		t.Data[i] = float32(rng.NormFloat64() * std)
	}
	return t
}

// sample picks the element indices to perturb.
func sample(rng *rand.Rand, n, max int) []int {
	if max < 0 || n <= max {
		idx := make([]int, n)
		for i := range idx {
			idx[i] = i
		}
		return idx
	}
	return rng.Perm(n)[:max]
}

func close(a, n float64, o Options) bool {
	d := math.Abs(a - n)
	return d <= o.ATol+o.RTol*math.Max(math.Abs(a), math.Abs(n))
}

// Op checks one op. inputs may contain integer-id tensors (no Data); those are
// passed through untouched and get no gradient check. Every Param the op
// reports as trainable is checked too.
func Op(tb TB, name string, op ops.Op, inputs []*tensor.T, opt Options) {
	tb.Helper()
	opt = opt.withDefaults()
	rng := rand.New(rand.NewSource(opt.Seed + 1)) // #nosec G404 -- seeded so that a run can be repeated, not security

	out, saved := op.Forward(inputs)
	r := Randn(rng, 1, out.Shape...) // loss = sum(out * r), so dOut = r
	loss := func() float64 {
		o, _ := op.Forward(inputs)
		var s float64
		for i, v := range o.Data {
			s += float64(v) * float64(r.Data[i])
		}
		return s
	}

	for _, p := range op.Params() {
		if p.Trainable {
			p.ZeroGrad()
		}
	}
	need := make([]bool, len(inputs))
	for i, in := range inputs {
		need[i] = len(in.Data) > 0 && in.IDs == nil
	}
	grads := op.Backward(&ops.BackCtx{In: inputs, Out: out, Saved: saved, NeedIn: need}, r)

	for i, in := range inputs {
		if !need[i] || i >= len(grads) || grads[i] == nil {
			if need[i] && (i >= len(grads) || grads[i] == nil) {
				tb.Errorf("%s: input %d: backward returned no gradient", name, i)
			}
			continue
		}
		checkTensor(tb, name, "input", i, in, grads[i], loss, rng, opt)
	}
	for _, p := range op.Params() {
		if !p.Trainable || p.G == nil {
			continue
		}
		checkTensor(tb, name, "param "+p.Name, -1, p.W, p.G, loss, rng, opt)
	}
}

func checkTensor(tb TB, op, what string, idx int, x, g *tensor.T, loss func() float64, rng *rand.Rand, opt Options) {
	tb.Helper()
	bad := 0
	for _, k := range sample(rng, len(x.Data), opt.MaxElems) {
		orig := x.Data[k]
		x.Data[k] = orig + float32(opt.Eps)
		lp := loss()
		x.Data[k] = orig - float32(opt.Eps)
		lm := loss()
		x.Data[k] = orig
		num := (lp - lm) / (2 * opt.Eps)
		an := float64(g.Data[k])
		if !close(an, num, opt) {
			bad++
			if bad <= 3 {
				tb.Errorf("%s: %s %d elem %d: analytic %.6g vs numeric %.6g", op, what, idx, k, an, num)
			}
		}
	}
}

// Func checks an arbitrary scalar function of tensors: f must return the loss,
// and grads are read via analytic() which must return one gradient per tensor
// (same order) after f has run. This is what graph-level checks use.
func Func(tb TB, name string, xs []*tensor.T, f func() float64, analytic func() []*tensor.T, opt Options) {
	tb.Helper()
	opt = opt.withDefaults()
	rng := rand.New(rand.NewSource(opt.Seed + 7)) // #nosec G404 -- seeded so that a run can be repeated, not security
	f()
	gs := analytic()
	for i, x := range xs {
		if gs[i] == nil {
			tb.Errorf("%s: tensor %d: no analytic gradient", name, i)
			continue
		}
		checkTensor(tb, name, "tensor", i, x, gs[i], f, rng, opt)
	}
}
