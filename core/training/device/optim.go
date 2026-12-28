package device

import (
	"math"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

var _ ops.OptimizerFactory = (*Session)(nil)

// NewOptimizer returns an AdamW whose moments live on the device. Parameters and
// their gradients stay resident between steps; only the scalar gradient-norm partials
// are read back (one float per 1024 gradient elements).
func (s *Session) NewOptimizer(weightDecay float64) ops.Optimizer {
	return &devAdamW{s: s, beta1: 0.9, beta2: 0.999, eps: 1e-8, wd: weightDecay,
		m: map[*ops.Param]*tensor.T{}, v: map[*ops.Param]*tensor.T{}}
}

type devAdamW struct {
	s                 *Session
	beta1, beta2, eps float64
	wd                float64
	t                 int
	m, v              map[*ops.Param]*tensor.T
}

func (o *devAdamW) moments(p *ops.Param) (m, v *tensor.T) {
	if m, ok := o.m[p]; ok {
		return m, o.v[p]
	}
	zero := func() *tensor.T {
		t := o.s.Zeros(p.W.Shape...)
		t.Transient = false // owned by the optimizer, not by a run
		return t
	}
	o.m[p], o.v[p] = zero(), zero()
	return o.m[p], o.v[p]
}

func (o *devAdamW) ScaleClip(params []*ops.Param, scale float32, max float64) float64 {
	s := o.s
	var sum float64
	var partials []*tensor.T
	for _, p := range params {
		if p.G == nil {
			continue
		}
		n := p.G.Size()
		if scale != 1 {
			must(s.Launch("scale_kernel", [3]int{grid1D(n), 1, 1}, [3]int{256, 1, 1}, p.G, p.G, intconv.To[int32](n), scale))
			s.MarkWritten(p.G)
		}
		nb := (n + 1023) / 1024
		part := s.Alloc(nb)
		must(s.Launch("sumsq_partial_kernel", [3]int{nb, 1, 1}, [3]int{256, 1, 1}, p.G, part, intconv.To[int32](n)))
		partials = append(partials, part)
	}
	for _, part := range partials {
		for _, v := range part.Host() {
			sum += float64(v)
		}
		part.Free()
	}
	norm := math.Sqrt(sum)
	if max > 0 && norm > max && !math.IsNaN(norm) {
		f := float32(max / norm)
		for _, p := range params {
			if p.G == nil {
				continue
			}
			n := p.G.Size()
			must(s.Launch("scale_kernel", [3]int{grid1D(n), 1, 1}, [3]int{256, 1, 1}, p.G, p.G, intconv.To[int32](n), f))
			s.MarkWritten(p.G)
		}
	}
	return norm
}

func (o *devAdamW) Step(params []*ops.Param, lr float64) {
	o.t++
	bc1 := float32(1 - math.Pow(o.beta1, float64(o.t)))
	bc2 := float32(1 - math.Pow(o.beta2, float64(o.t)))
	for _, p := range params {
		if !p.Trainable || p.G == nil {
			continue
		}
		m, v := o.moments(p)
		n := p.W.Size()
		must(o.s.Launch("adamw_step_kernel", [3]int{grid1D(n), 1, 1}, [3]int{256, 1, 1}, p.W, p.G, m, v, intconv.To[int32](n),
			float32(lr), float32(o.beta1), float32(o.beta2), float32(o.eps), float32(o.wd), bc1, bc2))
		o.s.MarkWritten(p.W)
	}
}

type devAdamWState struct {
	t    int
	m, v map[*ops.Param][]float32
}

func (o *devAdamW) Snapshot() any {
	st := devAdamWState{t: o.t, m: map[*ops.Param][]float32{}, v: map[*ops.Param][]float32{}}
	for p, m := range o.m {
		st.m[p] = append([]float32(nil), m.Host()...)
		st.v[p] = append([]float32(nil), o.v[p].Host()...)
	}
	return st
}

func (o *devAdamW) Restore(state any) {
	st := state.(devAdamWState)
	o.t = st.t
	for _, t := range o.m {
		t.Transient = true
		t.Free()
	}
	for _, t := range o.v {
		t.Transient = true
		t.Free()
	}
	o.m, o.v = map[*ops.Param]*tensor.T{}, map[*ops.Param]*tensor.T{}
	for p, m := range st.m {
		o.m[p] = tensor.FromData(append([]float32(nil), m...), p.W.Shape...)
		o.v[p] = tensor.FromData(append([]float32(nil), st.v[p]...), p.W.Shape...)
	}
}

func must(err error) {
	if err != nil {
		panic(err)
	}
}
