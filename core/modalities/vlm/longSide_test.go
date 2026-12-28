package vlm

import (
	"testing"

	"github.com/stretchr/testify/assert"

	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

func TestResizeLongSide(t *testing.T) {
	t.Run("an image within the limit is returned as it is", func(t *testing.T) {
		img := mediaimage.NewImageTensor(3, 10, 20)
		for _, limit := range []int{0, -5, 20, 100} {
			assert.Same(t, img, resizeLongSide(img, limit), "limit %d", limit)
		}
	})
	t.Run("a larger one is scaled to the limit", func(t *testing.T) {
		got := resizeLongSide(mediaimage.NewImageTensor(3, 100, 200), 100)
		assert.Equal(t, [3]int{3, 50, 100}, [3]int{got.Channels, got.Height, got.Width})
	})
}

func TestLimitLongSide(t *testing.T) {
	for name, c := range map[string]struct{ h, w, limit, wantH, wantW int }{
		"no limit":                         {10, 20, 0, 10, 20},
		"already under the limit":          {10, 20, 20, 10, 20},
		"the width is the long side":       {100, 200, 100, 50, 100},
		"the height is the long side":      {200, 100, 100, 100, 50},
		"the short side is at least one":   {1, 500, 1, 1, 1},
		"the short side rounds to nearest": {3, 8, 4, 2, 4},
	} {
		t.Run(name, func(t *testing.T) {
			h, w := limitLongSide(c.h, c.w, c.limit)
			assert.Equal(t, [2]int{c.wantH, c.wantW}, [2]int{h, w})
		})
	}
}
