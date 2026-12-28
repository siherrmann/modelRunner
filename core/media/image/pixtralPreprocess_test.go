package image

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPixtralPreprocessConfig_Size(t *testing.T) {
	c := PixtralPreprocessConfig{PatchSize: 14, MergeSize: 2, LongestEdge: 1540}
	for name, s := range map[string][4]int{ // height, width -> height, width
		"small images only grow to whole patches": {30, 50, 56, 56},
		"the longest edge":                        {110, 2000, 112, 1540},
		"half a pixel rounds to even":             {169, 3080, 84, 1540},
		"a line keeps one pixel":                  {1, 4000, 28, 1540},
		"upright":                                 {3080, 1540, 1540, 784},
	} {
		t.Run(name, func(t *testing.T) {
			h, w, err := c.Size(s[0], s[1])
			require.NoError(t, err)
			assert.Equal(t, [2]int{s[2], s[3]}, [2]int{h, w})
		})
	}
	t.Run("no image", func(t *testing.T) {
		_, _, err := c.Size(0, 5)
		assert.Error(t, err)
	})
}

func TestPixtralPreprocessConfig_Preprocess(t *testing.T) {
	c := PixtralPreprocessConfig{PatchSize: 2, MergeSize: 2, LongestEdge: 8, Mean: []float32{1, 0, 0}, Std: []float32{2, 1, 1}}
	t.Run("patches in merge blocks, channel by channel", func(t *testing.T) {
		img := NewImageTensor(3, 4, 8)
		for i := range img.Data {
			img.Data[i] = float32(i)
		}
		p, err := c.Preprocess(img)
		require.NoError(t, err)
		assert.Equal(t, [4]int{2, 4, 12, 2}, [4]int{p.GridH, p.GridW, p.PatchDim, p.NumTokens()})
		assert.Equal(t, []float32{0, .5, 4, 4.5, 34, 35, 42, 43, 66, 67, 74, 75}, []float32{p.Patches[12] - .5, p.Patches[13] - .5, p.Patches[14] - .5, p.Patches[15] - .5,
			p.Patches[16], p.Patches[17], p.Patches[18], p.Patches[19], p.Patches[20], p.Patches[21], p.Patches[22], p.Patches[23]})
		assert.Equal(t, float32((16-1)/2.), p.Patches[24], "the third patch lies below the first")
	})
	t.Run("no picture", func(t *testing.T) {
		_, err := c.Preprocess(nil)
		assert.Error(t, err)
	})
}
