package ops_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
)

func TestParam_ZeroGrad(t *testing.T) {
	p := &ops.Param{W: tensor.New(2)}
	t.Run("without a gradient nothing is allocated", func(t *testing.T) {
		p.ZeroGrad()
		assert.Nil(t, p.G)
	})
	t.Run("clears the gradient in place", func(t *testing.T) {
		g := p.EnsureGrad()
		g.Data[1] = 3
		p.ZeroGrad()
		assert.Same(t, g, p.G)
		assert.Equal(t, []float32{0, 0}, g.Data)
	})
}

func TestBackCtx_Need(t *testing.T) {
	bc := &ops.BackCtx{NeedIn: []bool{false, true}}
	t.Run("an input past the list is not wanted", func(t *testing.T) {
		assert.Equal(t, []bool{false, true, false}, []bool{bc.Need(0), bc.Need(1), bc.Need(2)})
	})
}
