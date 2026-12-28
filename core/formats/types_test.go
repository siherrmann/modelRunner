package formats

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestModelConfig_Trunk(t *testing.T) {
	t.Run("the blocks in front of the draft head", func(t *testing.T) {
		assert.Equal(t, 40, ModelConfig{BlockCount: 41, DraftLayers: 1}.Trunk())
		assert.Equal(t, 40, ModelConfig{BlockCount: 40}.Trunk())
	})
}

func TestModelConfig_Visits(t *testing.T) {
	t.Run("every block of the trunk once", func(t *testing.T) {
		assert.Equal(t, []int{0, 1, 2}, ModelConfig{BlockCount: 3}.Visits())
		assert.Equal(t, []int{0, 1}, ModelConfig{BlockCount: 3, DraftLayers: 1}.Visits())
	})
	t.Run("the order of a looped core", func(t *testing.T) {
		loop := &InklingConfig{Loop: true, LoopStart: 1, LoopEnd: 2, LoopPass: 2}
		assert.Equal(t, []int{0, 1, 1, 2}, ModelConfig{BlockCount: 3, Inkling: loop}.Visits())
	})
}

func TestInklingConfig_Visits(t *testing.T) {
	t.Run("no loop visits each layer once", func(t *testing.T) {
		var none *InklingConfig
		assert.Equal(t, []int{0, 1}, none.Visits(2))
		assert.Equal(t, []int{0, 1}, (&InklingConfig{}).Visits(2))
	})
	t.Run("prelude, passes of the core, coda", func(t *testing.T) {
		c := &InklingConfig{Loop: true, LoopStart: 1, LoopEnd: 3, LoopPass: 2}
		assert.Equal(t, []int{0, 1, 2, 1, 2, 3}, c.Visits(4))
	})
}
