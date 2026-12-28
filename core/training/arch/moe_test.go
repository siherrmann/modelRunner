package arch_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// denseOnly hides the stacked expert tensors of a weight provider.
type denseOnly struct{ arch.Weights }

func TestCtx_experts(t *testing.T) {
	spec := tiny("moe")
	spec.PerLayer = []arch.LayerSpec{{}, {MoE: true}, {}}
	t.Run("a provider without stacked tensors cannot build a routed layer", func(t *testing.T) {
		s := spec
		s.MoE = &arch.MoESpec{NExperts: 2, TopK: 1, Inter: 3}
		_, err := arch.Build(s, denseOnly{&arch.Random{Seed: 1}})
		assert.ErrorContains(t, err, "cannot provide stacked expert tensors (blk.1.ffn_gate_exps.weight)")
	})
}

func TestCtx_moeMLP(t *testing.T) {
	spec := tiny("moe")
	spec.PerLayer = []arch.LayerSpec{{}, {MoE: true}, {}}
	t.Run("needs the expert geometry", func(t *testing.T) {
		_, err := arch.Build(spec, &arch.Random{Seed: 1})
		assert.ErrorContains(t, err, "layer 1: LayerSpec.MoE set but Spec.MoE is nil")
	})
	t.Run("only the marked layer routes, with the stated geometry", func(t *testing.T) {
		s := spec
		s.MoE = &arch.MoESpec{NExperts: 4, TopK: 2, Inter: 3, SharedInter: 5, Renorm: true, Scale: 0.5}
		m, err := arch.Build(s, &arch.Random{Seed: 1})
		require.NoError(t, err)
		var moes []*ops.MoE
		for _, n := range m.Graph.Nodes {
			if op, ok := n.Op.(*ops.MoE); ok {
				moes = append(moes, op)
			}
		}
		require.Len(t, moes, 1)
		op := moes[0]
		assert.Equal(t, "blk.1.moe", op.Name)
		assert.Equal(t, []int{4, 2, 3}, []int{op.NExperts, op.TopK, op.Inter})
		assert.True(t, op.Renorm)
		assert.False(t, op.Sigmoid)
		assert.Equal(t, float32(0.5), op.Scale)
		require.Len(t, op.Down, 4)
		assert.Equal(t, []int{8, 3}, []int{op.Down[3].Out(), op.Down[3].In()})
		assert.Equal(t, []int{8, 5}, []int{op.SharedDown.Out(), op.SharedDown.In()})
	})
	t.Run("reports every damaged tensor", func(t *testing.T) {
		s := spec
		s.MoE = &arch.MoESpec{NExperts: 2, TopK: 1, Inter: 3, SharedInter: 5}
		requireEveryTensor(t, s)
	})
}

func TestRandom_Experts(t *testing.T) {
	t.Run("gives every expert its own matrix", func(t *testing.T) {
		ws, err := (&arch.Random{Seed: 1}).Experts("e", 3, 2, 4)
		require.NoError(t, err)
		require.Len(t, ws, 3)
		assert.NotEqual(t, ws[0].(*ops.Dense).P.W.Data, ws[1].(*ops.Dense).P.W.Data)
		assert.Equal(t, []int{2, 4}, []int{ws[2].Out(), ws[2].In()})
	})
	t.Run("rejects a second shape for the same stack", func(t *testing.T) {
		r := &arch.Random{Seed: 1}
		_, err := r.Experts("e", 2, 2, 4)
		require.NoError(t, err)
		_, err = r.Experts("e", 2, 4, 2)
		assert.ErrorContains(t, err, "requested as 4x2 but created as 2x4")
	})
}
