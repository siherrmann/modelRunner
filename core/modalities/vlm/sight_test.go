package vlm

import (
	"errors"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// plainSight has rows of width 1, as many as the image is high; an image of width 1 is not taken.
func plainSight(g *gpuer.Gpuer) *sight {
	return newSight(g, &eyes{
		width: 1, token: "<img>", prompt: "what is it?", sections: [2]int{3, 4},
		layout: func(w, h int) (llm.MediaLayout, error) {
			if w == 1 {
				return llm.MediaLayout{}, errors.New("too narrow")
			}
			return llm.MediaLayout{Rows: h}, nil
		},
		load: func(g *gpuer.Gpuer) (*tower[*mediaimage.File], error) {
			return &tower[*mediaimage.File]{
				encode: func(f *mediaimage.File) (backend.DevicePtr, error) {
					return backend.AllocSlice(g.Driver, detVals(f.Height, f.Width))
				},
				close: func() {},
			}, nil
		},
	})
}

func openPNG(t *testing.T, w, h int) *mediaimage.File {
	t.Helper()
	f, err := mediaimage.OpenFile(writeSolidPNG(t, w, h))
	require.NoError(t, err)
	return f
}

func TestNewSight(t *testing.T) {
	t.Run("encodes as many rows as the layout has", func(t *testing.T) {
		s := plainSight(newCPUEnv(t).G)
		out, err := s.Encode([]*mediaimage.File{openPNG(t, 4, 2), openPNG(t, 4, 5), openPNG(t, 6, 5)})
		require.NoError(t, err)
		assert.Equal(t, []int{8, 20, 20}, []int{len(out[0]), len(out[1]), len(out[2])})
		assert.NotEqual(t, out[1], out[2])
	})
	t.Run("an image without a layout", func(t *testing.T) {
		_, err := plainSight(newCPUEnv(t).G).Encode([]*mediaimage.File{openPNG(t, 1, 2)})
		assert.ErrorContains(t, err, "too narrow")
	})
}

func TestSight_Layout(t *testing.T) {
	t.Run("asks the family", func(t *testing.T) {
		l, err := plainSight(nil).Layout(4, 3)
		require.NoError(t, err)
		assert.Equal(t, 3, l.Rows)
		_, err = plainSight(nil).Layout(1, 4)
		assert.Error(t, err)
	})
}

func TestSight_Placeholder(t *testing.T) {
	t.Run("token and sections", func(t *testing.T) {
		token, sections := plainSight(nil).Placeholder()
		assert.Equal(t, "<img>", token)
		assert.Equal(t, [2]int{3, 4}, sections)
	})
}

func TestSight_Prompt(t *testing.T) {
	t.Run("of the family", func(t *testing.T) { assert.Equal(t, "what is it?", plainSight(nil).Prompt()) })
}

func TestSight_Positions(t *testing.T) {
	s := plainSight(nil)
	grid := []llm.MediaLayout{{GridT: 1, GridH: 2, GridW: 4}}
	t.Run("a model that counts images like text", func(t *testing.T) {
		var v llm.RowVisual
		require.NoError(t, s.Positions([]int32{1, 2}, grid, &v))
		assert.Equal(t, llm.RowVisual{}, v)
	})
	s.eyes.positions = &MRoPEConfig{SpatialMergeSize: 2, ImageTokenID: 7, VideoTokenID: 8, VisionStartTokenID: 6}
	t.Run("three axes", func(t *testing.T) {
		var v llm.RowVisual
		require.NoError(t, s.Positions([]int32{6, 7, 7, 5}, grid, &v))
		assert.Equal(t, []int32{0, 1, 1, 3}, v.MRoPETPos)
		assert.Equal(t, []int32{0, 1, 2, 3}, v.MRoPEWPos)
	})
	t.Run("a prompt that does not fit the images", func(t *testing.T) {
		assert.Error(t, s.Positions([]int32{6, 7, 5}, grid, &llm.RowVisual{}))
	})
}
