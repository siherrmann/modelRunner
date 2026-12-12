package lora

import (
	"strconv"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/require"
)

// TOY_OUT and TOY_IN are the output and input width of every toy projection.
const (
	TOY_OUT = 3
	TOY_IN  = 4
)

// toyModel is a model with only adaptable projections: per layer an attn_q and
// an attn_v of [TOY_OUT, TOY_IN], plus an output projection outside any layer.
// No graph is built; lora only looks at Linears.
func toyModel(layers int) *arch.Model {
	m := &arch.Model{}
	dense := func(name string) *ops.Linear {
		return &ops.Linear{Name: name, W: ops.NewDense(&ops.Param{Name: name, W: tensor.New(TOY_OUT, TOY_IN)})}
	}
	for i := range layers {
		p := "blk." + strconv.Itoa(i) + "."
		m.Linears = append(m.Linears, dense(p+"attn_q.weight"), dense(p+"attn_v.weight"))
	}
	m.Linears = append(m.Linears, dense("output.weight"))
	return m
}

// trained applies a rank-2 adapter on attn_q of a two-layer toy model and
// fills every adapter weight with a distinct value, so a round trip that drops
// or mixes up tensors shows.
func trained(t *testing.T) (*arch.Model, *Adapter) {
	t.Helper()
	m := toyModel(2)
	ad, err := Apply(m, Config{Rank: 2, Alpha: 4, Targets: []string{"attn_q"}, Seed: 1})
	require.NoError(t, err)
	v := float32(1)
	for _, p := range ad.Params() {
		for i := range p.W.Data {
			p.W.Data[i] = v
			v++
		}
	}
	return m, ad
}
