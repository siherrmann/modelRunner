package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

func TestSplitProgram(t *testing.T) {
	build := func(n int) *gprogram.KernelProgram {
		b := gprogram.NewProgramBuilder()
		for i := 0; i < n; i++ {
			b.Scale(uint64(i), uint64(i), 4, float32(i))
		}
		prog, err := b.Build()
		require.NoError(t, err)
		return prog
	}

	t.Run("the parts are consecutive and add up to the original", func(t *testing.T) {
		prog := build(10)
		parts, err := SplitProgram(prog, 4)
		require.NoError(t, err)
		require.Len(t, parts, 3)
		assert.Equal(t, []int{4, 4, 2}, []int{parts[0].Len(), parts[1].Len(), parts[2].Len()})
		var joined []gprogram.VMMicroOp
		for _, p := range parts {
			joined = append(joined, p.Ops()...)
		}
		assert.Equal(t, prog.Ops(), joined)
	})

	t.Run("a program within the limit is one part", func(t *testing.T) {
		parts, err := SplitProgram(build(5), 5)
		require.NoError(t, err)
		assert.Len(t, parts, 1)
		parts, err = SplitProgram(build(5), 100)
		require.NoError(t, err)
		assert.Len(t, parts, 1)
	})

	t.Run("a part limit of one gives one op per part", func(t *testing.T) {
		parts, err := SplitProgram(build(3), 1)
		require.NoError(t, err)
		assert.Len(t, parts, 3)
	})

	t.Run("an empty or missing program and a bad limit are errors", func(t *testing.T) {
		_, err := SplitProgram(nil, 4)
		assert.ErrorContains(t, err, "empty program")
		empty, err := gprogram.NewProgramBuilder().Build()
		require.NoError(t, err)
		_, err = SplitProgram(empty, 4)
		assert.ErrorContains(t, err, "empty program")
		_, err = SplitProgram(build(3), 0)
		assert.ErrorContains(t, err, "maxOps")
	})
}
