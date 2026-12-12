package vlm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/media/image"
)

func Test_gemma4ResizeTarget(t *testing.T) {
	t.Run("aspect preserving resize onto multiples of the pooled patch", func(t *testing.T) {
		th, tw := gemma4ResizeTarget(533, 800, 16, 280, 3)
		assert.Equal(t, 624, th)
		assert.Equal(t, 960, tw)
		gridH, gridW := th/16, tw/16
		assert.Equal(t, 260, (gridH*gridW)/9)
	})
	t.Run("sides are multiples of pooling*patch", func(t *testing.T) {
		for _, hw := range [][2]int{{100, 300}, {1000, 700}, {64, 64}, {480, 640}} {
			th, tw := gemma4ResizeTarget(hw[0], hw[1], 16, 280, 3)
			assert.Zero(t, th%48)
			assert.Zero(t, tw%48)
			assert.LessOrEqual(t, (th/16)*(tw/16), 280*9)
		}
	})
	t.Run("tiny image falls back to a single block", func(t *testing.T) {
		th, tw := gemma4ResizeTarget(1, 1, 2, 1, 1)
		assert.Equal(t, 2, th)
		assert.Equal(t, 2, tw)
	})
	t.Run("extreme wide aspect clamps the short side to one block", func(t *testing.T) {
		th, tw := gemma4ResizeTarget(1, 1000, 16, 4, 2)
		assert.Equal(t, 32, th)
		assert.LessOrEqual(t, tw, (4*4/4)*32)
		assert.Positive(t, tw)
	})
	t.Run("extreme tall aspect clamps the short side to one block", func(t *testing.T) {
		th, tw := gemma4ResizeTarget(1000, 1, 16, 4, 2)
		assert.Equal(t, 32, tw)
		assert.LessOrEqual(t, th, (4*4/4)*32)
		assert.Positive(t, th)
	})
}

func Test_gemma4Patchify(t *testing.T) {
	t.Run("patch order and positions on a CHW image", func(t *testing.T) {
		// 4x4 image, patch 2, pool 1, maxSoft 4 -> target 4x4, grid 2x2.
		const h, w, c = 4, 4, 3
		img := &image.ImageTensor{Width: w, Height: h, Channels: c, Data: make([]float32, c*h*w)}
		for ch := 0; ch < c; ch++ {
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					img.Data[ch*h*w+y*w+x] = 0.25 * float32(ch+1)
				}
			}
		}
		patches, xs, ys, gh, gw := gemma4Patchify(img, 2, 4, 1)
		require.Equal(t, 2, gh)
		require.Equal(t, 2, gw)
		assert.Equal(t, []int32{0, 1, 0, 1}, xs)
		assert.Equal(t, []int32{0, 0, 1, 1}, ys)
		require.Len(t, patches, 4*12)
		// a constant image stays constant per channel; layout is HWC within a patch.
		for p := 0; p < 4; p++ {
			for px := 0; px < 4; px++ {
				for ch := 0; ch < 3; ch++ {
					assert.InDelta(t, 0.25*float32(ch+1), patches[p*12+px*3+ch], 0.02)
				}
			}
		}
	})
	t.Run("patch count follows resize target", func(t *testing.T) {
		img := &image.ImageTensor{Width: 64, Height: 32, Channels: 3, Data: make([]float32, 3*64*32)}
		patches, xs, ys, gh, gw := gemma4Patchify(img, 4, 16, 2)
		th, tw := gemma4ResizeTarget(32, 64, 4, 16, 2)
		assert.Equal(t, th/4, gh)
		assert.Equal(t, tw/4, gw)
		assert.Len(t, xs, gh*gw)
		assert.Len(t, ys, gh*gw)
		assert.Len(t, patches, gh*gw*48)
	})
}
