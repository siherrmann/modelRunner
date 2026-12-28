package autograd_test

import (
	"strings"
	"testing"
	"time"

	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestProf_end(t *testing.T) {
	t.Run("counts every node of the forward, recompute and backward pass and synchronises after it", func(t *testing.T) {
		b := autograd.NewBuilder("x")
		b.BeginBlock()
		w := param("w", true, []float32{2}, 1, 1)
		b.Add(&ops.Linear{Name: "l", W: ops.NewDense(w)}, "h", "x")
		b.Add(&ops.Scale{Factor: 3}, "s1", "h")
		b.Add(&ops.Scale{Factor: 3}, "s2", "s1")
		b.EndBlock()
		syncs := 0
		prof := &autograd.Prof{Sync: func() { syncs++ }}
		r, err := b.Build().Forward(map[string]*tensor.T{"x": tensor.FromData([]float32{1}, 1, 1)}, []string{"s2"}, autograd.Options{Checkpoint: true, Prof: prof})
		require.NoError(t, err)
		require.NoError(t, r.Backward(map[string]*tensor.T{"s2": tensor.FromData([]float32{1}, 1, 1)}))
		require.Equal(t, []float32{9}, w.G.Data)

		kinds, nodes := map[string]int{}, map[string]int{}
		for k, s := range prof.Kind {
			kinds[k] = s.N
		}
		for k, s := range prof.Node {
			nodes[k] = s.N
		}
		assert.Equal(t, map[string]int{"fwd|linear": 1, "fwd|scale": 2, "restore|linear": 1, "restore|scale": 2, "bwd|linear": 1, "bwd|scale": 2}, kinds)
		assert.Equal(t, map[string]int{
			"fwd|h": 1, "fwd|s1": 1, "fwd|s2": 1, "restore|h": 1, "restore|s1": 1, "restore|s2": 1, "bwd|h": 1, "bwd|s1": 1, "bwd|s2": 1,
		}, nodes)
		assert.Equal(t, 9, syncs)
	})
}

func TestProf_Report(t *testing.T) {
	t.Run("lists the largest share first and the total last", func(t *testing.T) {
		p := &autograd.Prof{Kind: map[string]*autograd.ProfStat{
			"fwd|moe":    {N: 2, D: 10 * time.Millisecond},
			"bwd|linear": {N: 4, D: 30 * time.Millisecond},
		}}
		lines := strings.Split(strings.TrimSpace(p.Report()), "\n")
		require.Len(t, lines, 4)
		assert.Equal(t, []string{"bwd|linear", "4", "30.0", "75.0%"}, strings.Fields(lines[1]))
		assert.Equal(t, []string{"fwd|moe", "2", "10.0", "25.0%"}, strings.Fields(lines[2]))
		assert.Equal(t, []string{"TOTAL", "40.0"}, strings.Fields(lines[3]))
	})
}

func TestProf_Reset(t *testing.T) {
	t.Run("forgets every counter", func(t *testing.T) {
		p := &autograd.Prof{Kind: map[string]*autograd.ProfStat{"a": {}}, Node: map[string]*autograd.ProfStat{"b": {}}}
		p.Reset()
		assert.Empty(t, p.Kind)
		assert.Empty(t, p.Node)
	})
}
