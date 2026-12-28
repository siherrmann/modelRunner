package graphs

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

// scaleStack is a stack of the given number of one-op layers with a one-op prologue and tail.
func scaleStack(layers int) Stack {
	one := func(s float32) func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
		return func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder { return b.Scale(0, 0, 4, s) }
	}
	return Stack{NumLayers: layers, Pre: one(9), Tail: one(8), Layer: func(b *gprogram.ProgramBuilder, l int) *gprogram.ProgramBuilder {
		return b.Scale(0, 0, 4, float32(l+1))
	}}
}

// limitLayers sets LayerLimit for one test.
func limitLayers(t *testing.T, limit int) {
	t.Helper()
	LayerLimit = limit
	t.Cleanup(func() { LayerLimit = 0 })
}

func TestStack_failed(t *testing.T) {
	t.Run("a stack that cannot fail", func(t *testing.T) { assert.NoError(t, Stack{}.failed()) })
	t.Run("the error of the pieces", func(t *testing.T) {
		missing := errors.New("no weight")
		assert.ErrorIs(t, Stack{Err: func() error { return missing }}.failed(), missing)
	})
}

func TestStack_Emit(t *testing.T) {
	t.Run("the prologue once, every layer, the tail once", func(t *testing.T) {
		assert.Equal(t, 5, emitStack(t, scaleStack(3)).Len())
	})
	t.Run("no layers, nothing at all", func(t *testing.T) {
		assert.Zero(t, emitStack(t, scaleStack(0)).Len())
	})
	t.Run("LayerLimit cuts the layers", func(t *testing.T) {
		limitLayers(t, 1)
		assert.Equal(t, 3, emitStack(t, scaleStack(3)).Len())
	})
	t.Run("the measurement tap knows the layer", func(t *testing.T) {
		var seen []int
		s := scaleStack(2)
		s.Layer = func(b *gprogram.ProgramBuilder, _ int) *gprogram.ProgramBuilder {
			seen = append(seen, blocks.AttnMassCurrentLayer)
			return b
		}
		emitStack(t, s)
		assert.Equal(t, []int{0, 1}, seen)
		assert.Equal(t, -1, blocks.AttnMassCurrentLayer)
	})
	t.Run("a failure names the layer and stops the pass", func(t *testing.T) {
		var failed error
		s := scaleStack(3)
		s.Err = func() error { return failed }
		s.Layer = func(b *gprogram.ProgramBuilder, l int) *gprogram.ProgramBuilder {
			if l == 1 {
				failed = errors.New("no weight")
			}
			return b.Scale(0, 0, 4, 1)
		}
		b, err := s.Emit(gprogram.NewProgramBuilder())
		require.ErrorIs(t, err, failed)
		assert.ErrorContains(t, err, "layer 1")
		assert.Equal(t, 3, b.Len())
	})
}

func TestStack_Layered(t *testing.T) {
	t.Run("one program per layer between prologue and tail", func(t *testing.T) {
		out, err := scaleStack(3).Layered()
		require.NoError(t, err)
		require.NotNil(t, out.Pre)
		require.NotNil(t, out.Tail)
		require.Len(t, out.Layers, 3)
		for l, p := range out.Layers {
			assert.Equal(t, 1, p.Len(), "layer %d", l)
		}
		assert.Nil(t, out.LayerOf)
	})
	t.Run("without prologue and tail", func(t *testing.T) {
		s := scaleStack(1)
		s.Pre, s.Tail = nil, nil
		out, err := s.Layered()
		require.NoError(t, err)
		assert.Nil(t, out.Pre)
		assert.Nil(t, out.Tail)
	})
	t.Run("a looped model names the weight layer of every application", func(t *testing.T) {
		s := scaleStack(3)
		s.LayerOf = []int{0, 1, 1}
		limitLayers(t, 2)
		out, err := s.Layered()
		require.NoError(t, err)
		assert.Equal(t, []int{0, 1}, out.LayerOf)
	})
	t.Run("a build error names the layer and stops the split", func(t *testing.T) {
		calls := 0
		s := Stack{NumLayers: 3, Layer: func(b *gprogram.ProgramBuilder, l int) *gprogram.ProgramBuilder {
			calls++
			if l == 1 {
				return b.LayerNorm(0, 0, 0, 4, 1, 8, 1e-5)
			}
			return b
		}}
		out, err := s.Layered()
		require.ErrorContains(t, err, "layered block 1")
		assert.Equal(t, 2, calls)
		assert.Nil(t, out.Layers[2])
	})
	t.Run("zero layers yield an empty non-nil list and no prologue", func(t *testing.T) {
		out, err := scaleStack(0).Layered()
		require.NoError(t, err)
		assert.Nil(t, out.Pre)
		assert.NotNil(t, out.Layers)
		assert.Empty(t, out.Layers)
	})
}

func TestPinnedSplit(t *testing.T) {
	pinned := map[int]blocks.FFNPinnedSplit{2: {GateRows: 8}}
	t.Run("a layer with pinned rows", func(t *testing.T) { assert.Equal(t, 8, pinnedSplit(pinned, 2).GateRows) })
	t.Run("a layer without", func(t *testing.T) { assert.Nil(t, pinnedSplit(pinned, 1)) })
	t.Run("no pinned rows at all", func(t *testing.T) { assert.Nil(t, pinnedSplit(nil, 0)) })
}
