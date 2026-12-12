package extract

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestGpuSpanRepLayer_close(t *testing.T) {
	_, _, drv := newTestGPU(t)

	t.Run("frees all three MLPs without panicking", func(t *testing.T) {
		layer := gpuSpanRepLayer{
			ProjectStart: identityGPUMLP(t, drv, 2),
			ProjectEnd:   identityGPUMLP(t, drv, 2),
			OutProject:   pickGPUMLP(t, drv, 2),
			MaxWidth:     2,
		}
		assert.NotPanics(t, func() { layer.close(drv) })
	})
}
