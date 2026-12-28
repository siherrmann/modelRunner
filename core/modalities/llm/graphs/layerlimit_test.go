package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestLayersToBuild(t *testing.T) {
	for _, c := range []struct {
		name                string
		limit, layers, want int
	}{
		{"no limit", 0, 8, 8}, {"a limit below the layer count", 3, 8, 3}, {"at it", 8, 8, 8}, {"above it", 9, 8, 8}, {"a negative one", -1, 8, 8},
	} {
		t.Run(c.name, func(t *testing.T) {
			limitLayers(t, c.limit)
			assert.Equal(t, c.want, layersToBuild(c.layers))
		})
	}
}
