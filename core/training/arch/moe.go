package arch

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/training/ops"
)

// ExpertWeights is implemented by weight providers that can hand out the per-expert matrices of a stacked expert tensor
// ("blk.3.ffn_gate_exps.weight" = n matrices of [out,in]). It is optional: only MoE architectures need it.
type ExpertWeights interface {
	Experts(name string, n, out, in int) ([]ops.Weight, error)
}

// Experts returns the n expert matrices of a stacked tensor from w.
func (c *Ctx) experts(name string, n, out, in int) []ops.Weight {
	ew, ok := c.W.(ExpertWeights)
	if !ok {
		c.fail(fmt.Errorf("arch: weights %T cannot provide stacked expert tensors (%s)", c.W, name))
		return nil
	}
	ws, err := ew.Experts(name, n, out, in)
	if err != nil {
		c.fail(err)
		return nil
	}
	return ws
}

// moeMLP is the routed-expert feed-forward half of a layer, including its residual add:
//
//	x + MoE(ffn_norm(x))      MoE = shared expert + sum of the top-k routed experts (ops.MoE)
func (c *Ctx) moeMLP(i int, x, preNorm string) string {
	s := c.Spec
	m := s.MoE
	if m == nil {
		c.fail(fmt.Errorf("arch %q layer %d: LayerSpec.MoE set but Spec.MoE is nil", s.Name, i))
		return x
	}
	f := c.Norm(lname(i, preNorm), s.Hidden, x)
	router, err := c.W.Matrix(lname(i, "ffn_gate_inp.weight"), m.NExperts, s.Hidden)
	if err != nil {
		c.fail(err)
		return x
	}
	op := &ops.MoE{Name: lname(i, "moe"), Hidden: s.Hidden, NExperts: m.NExperts, TopK: m.TopK, Inter: m.Inter, Sigmoid: m.Sigmoid, Renorm: m.Renorm,
		Scale: m.Scale, RouterStopGrad: m.RouterStopGrad, Router: router}
	op.Gate = c.experts(lname(i, "ffn_gate_exps.weight"), m.NExperts, m.Inter, s.Hidden)
	op.Up = c.experts(lname(i, "ffn_up_exps.weight"), m.NExperts, m.Inter, s.Hidden)
	op.Down = c.experts(lname(i, "ffn_down_exps.weight"), m.NExperts, s.Hidden, m.Inter)
	if m.SharedInter > 0 {
		if op.SharedGate, err = c.W.Matrix(lname(i, "ffn_gate_shexp.weight"), m.SharedInter, s.Hidden); err == nil {
			if op.SharedUp, err = c.W.Matrix(lname(i, "ffn_up_shexp.weight"), m.SharedInter, s.Hidden); err == nil {
				op.SharedDown, err = c.W.Matrix(lname(i, "ffn_down_shexp.weight"), s.Hidden, m.SharedInter)
			}
		}
		if err != nil {
			c.fail(err)
			return x
		}
	}
	if c.Err != nil {
		return x
	}
	d := c.B.Add(op, lname(i, "moe"), f)
	return c.B.Add(&ops.Add{Name: lname(i, "ffn_res")}, lname(i, "ffn_res"), x, d)
}

// Experts makes Random an ExpertWeights provider (toy MoE models, gradient checks).
func (r *Random) Experts(name string, n, out, in int) ([]ops.Weight, error) {
	ws := make([]ops.Weight, n)
	for e := range ws {
		w, err := r.Matrix(fmt.Sprintf("%s#%d", name, e), out, in)
		if err != nil {
			return nil, err
		}
		ws[e] = w
	}
	return ws, nil
}
