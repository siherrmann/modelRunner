package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"

	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

func TestFlintStack(t *testing.T) {
	mem := gengine.CreateActivationMemoryPlan(llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim, 0, 1)
	layouts := llamaTestLayouts(2, llamaHeadDim)
	layouts[1].IsMoE = true
	cfg := FlintConfig{
		HiddenDim: llamaHidden, NHeads: llamaHeads, NKVHeads: llamaKVHeads, HeadDim: llamaHeadDim, BatchSize: 1, KVSlots: DEFAULT_KV_SLOTS,
		FallbackQuant: gprogram.QUANT_FP_32, NumExperts: 8, TopK: 2, ExpertInter: 32, Experts: make([]blocks.ExpertFormat, 2),
	}
	stack := FlintStack(mem, 2, cfg, layouts, nil, nil)
	routes := func(l int) (n int) {
		for _, op := range emittedOps(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder { return stack.Layer(b, l) }) {
			if op.OpCode == uint32(gprogram.OP_MOE_ROUTE) {
				n++
			}
		}
		return n
	}

	t.Run("one entry per layer", func(t *testing.T) { assert.Equal(t, 2, stack.NumLayers) })
	t.Run("only the routed layer has a router", func(t *testing.T) { assert.Equal(t, [2]int{0, 1}, [2]int{routes(0), routes(1)}) })
	t.Run("the caller's layouts are not changed", func(t *testing.T) { assert.Zero(t, layouts[0].PostNormOffset) })
}
