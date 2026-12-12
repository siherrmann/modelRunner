package optim

import (
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// param builds a trainable host Param with weights w and, when g is not nil,
// the gradient g.
func param(w, g []float32) *ops.Param {
	p := &ops.Param{Name: "p", W: tensor.FromData(append([]float32(nil), w...), len(w)), Trainable: true}
	if g != nil {
		p.G = tensor.FromData(append([]float32(nil), g...), len(g))
	}
	return p
}
