// Package optim holds the optimizer, gradient clipping and learning-rate
// schedules.
package optim

import (
	"math"

	"github.com/siherrmann/modelrunner/core/training/ops"
)

// AdamW is decoupled-weight-decay Adam. State is kept per Param pointer, so
// parameters can come and go (a new adapter, a swapped target set) without
// resetting the rest.
type AdamW struct {
	Beta1, Beta2 float64
	Eps          float64
	WeightDecay  float64

	t int
	m map[*ops.Param][]float32
	v map[*ops.Param][]float32
}

// NewAdamW returns an optimizer with the usual defaults (0.9, 0.999, 1e-8).
func NewAdamW(weightDecay float64) *AdamW {
	return &AdamW{Beta1: 0.9, Beta2: 0.999, Eps: 1e-8, WeightDecay: weightDecay,
		m: map[*ops.Param][]float32{}, v: map[*ops.Param][]float32{}}
}

// Steps is the number of updates taken.
func (o *AdamW) Steps() int { return o.t }

// Step applies one update at learning rate lr to every param that has a
// gradient. It does not clear gradients.
func (o *AdamW) Step(params []*ops.Param, lr float64) {
	o.t++
	bc1 := 1 - math.Pow(o.Beta1, float64(o.t))
	bc2 := 1 - math.Pow(o.Beta2, float64(o.t))
	for _, p := range params {
		if !p.Trainable || p.G == nil {
			continue
		}
		m, ok := o.m[p]
		if !ok {
			m = make([]float32, p.W.Size())
			o.m[p] = m
			o.v[p] = make([]float32, p.W.Size())
		}
		v := o.v[p]
		gd, wd := p.G.Host(), p.W.Host()
		for i, g := range gd {
			gf := float64(g)
			mi := o.Beta1*float64(m[i]) + (1-o.Beta1)*gf
			vi := o.Beta2*float64(v[i]) + (1-o.Beta2)*gf*gf
			m[i], v[i] = float32(mi), float32(vi)
			upd := (mi / bc1) / (math.Sqrt(vi/bc2) + o.Eps)
			w := float64(wd[i])
			wd[i] = float32(w - lr*(upd+o.WeightDecay*w))
		}
		p.W.Touch()
	}
}

// State is a deep copy of the optimizer's moments, for rollback.
type State struct {
	t    int
	m, v map[*ops.Param][]float32
}

// Snapshot copies the optimizer state.
func (o *AdamW) Snapshot() any {
	s := State{t: o.t, m: map[*ops.Param][]float32{}, v: map[*ops.Param][]float32{}}
	for p, x := range o.m {
		s.m[p] = append([]float32(nil), x...)
		s.v[p] = append([]float32(nil), o.v[p]...)
	}
	return s
}

// Restore returns the optimizer to a snapshot.
func (o *AdamW) Restore(state any) {
	s := state.(State)
	o.t = s.t
	o.m, o.v = map[*ops.Param][]float32{}, map[*ops.Param][]float32{}
	for p, x := range s.m {
		o.m[p] = append([]float32(nil), x...)
		o.v[p] = append([]float32(nil), s.v[p]...)
	}
}

// GlobalNorm is the L2 norm over every gradient.
func GlobalNorm(params []*ops.Param) float64 {
	var s float64
	for _, p := range params {
		if p.G == nil {
			continue
		}
		for _, g := range p.G.Host() {
			s += float64(g) * float64(g)
		}
	}
	return math.Sqrt(s)
}

// ScaleGrads multiplies every gradient by f.
func ScaleGrads(params []*ops.Param, f float32) {
	for _, p := range params {
		if p.G == nil {
			continue
		}
		gd := p.G.Host()
		p.G.Touch()
		for i := range gd {
			gd[i] *= f
		}
	}
}

// ClipGlobalNorm rescales gradients so their global norm is at most max and
// returns the norm before clipping. max <= 0 disables clipping.
func ClipGlobalNorm(params []*ops.Param, max float64) float64 {
	n := GlobalNorm(params)
	if max > 0 && n > max {
		ScaleGrads(params, float32(max/n))
	}
	return n
}

// Schedule maps a step number (from 0) to a learning rate.
type Schedule func(step int) float64

// Constant is a flat rate.
func Constant(lr float64) Schedule { return func(int) float64 { return lr } }

// WarmupConstant ramps linearly to peak over warmup steps, then stays at peak.
func WarmupConstant(peak float64, warmup int) Schedule {
	return func(step int) float64 {
		if warmup > 0 && step < warmup {
			return peak * float64(step+1) / float64(warmup)
		}
		return peak
	}
}

// WarmupCosine ramps linearly to peak over warmup steps, then follows a half
// cosine down to peak*minFrac at total steps.
func WarmupCosine(peak float64, warmup, total int, minFrac float64) Schedule {
	return func(step int) float64 {
		if warmup > 0 && step < warmup {
			return peak * float64(step+1) / float64(warmup)
		}
		if total <= warmup {
			return peak
		}
		p := float64(step-warmup) / float64(total-warmup)
		if p > 1 {
			p = 1
		}
		cos := 0.5 * (1 + math.Cos(math.Pi*p))
		return peak * (minFrac + (1-minFrac)*cos)
	}
}

// ScaleClip implements ops.Optimizer.
func (o *AdamW) ScaleClip(params []*ops.Param, scale float32, max float64) float64 {
	ScaleGrads(params, scale)
	return ClipGlobalNorm(params, max)
}

var _ ops.Optimizer = (*AdamW)(nil)
