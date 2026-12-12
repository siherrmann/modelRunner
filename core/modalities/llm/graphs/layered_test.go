package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// TODO: add comment
func TestBuildLayered(t *testing.T) {
	buildLayer := func(b *gprogram.ProgramBuilder, l int) *gprogram.ProgramBuilder {
		return b.Scale(0, 0, 4, float32(l+1))
	}

	t.Run("no Pre/Tail: only Layers is populated", func(t *testing.T) {
		out, err := BuildLayered(3, nil, buildLayer, nil)
		require.NoError(t, err)
		assert.Nil(t, out.Pre)
		assert.Nil(t, out.Tail)
		require.Len(t, out.Layers, 3)
		for l, p := range out.Layers {
			require.NotNil(t, p, "layer=%d", l)
			assert.Greater(t, p.Len(), 0, "layer=%d", l)
		}
	})

	t.Run("Pre and Tail are each built into their own program when supplied", func(t *testing.T) {
		buildPre := func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return b.Scale(0, 0, 4, 2.0)
		}
		buildTail := func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return b.Scale(0, 0, 4, 3.0)
		}
		out, err := BuildLayered(2, buildPre, buildLayer, buildTail)
		require.NoError(t, err)
		require.NotNil(t, out.Pre)
		require.NotNil(t, out.Tail)
		require.Len(t, out.Layers, 2)
	})

	t.Run("a build error from one layer's closure surfaces with that layer's index, and stops the split", func(t *testing.T) {
		calls := 0
		failOnSecond := func(b *gprogram.ProgramBuilder, l int) *gprogram.ProgramBuilder {
			calls++
			if l == 1 {
				return b.LayerNorm(0, 0, 0, 4, 1, 8, 1e-5)
			}
			return b
		}
		out, err := BuildLayered(3, nil, failOnSecond, nil)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "layered block 1")
		assert.Equal(t, 2, calls)
		assert.Nil(t, out.Layers[2])
	})

	t.Run("zero layers still succeeds with an empty (non-nil) Layers slice", func(t *testing.T) {
		out, err := BuildLayered(0, nil, buildLayer, nil)
		require.NoError(t, err)
		assert.NotNil(t, out.Layers)
		assert.Empty(t, out.Layers)
	})
}
