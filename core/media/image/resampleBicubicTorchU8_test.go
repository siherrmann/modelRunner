package image

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// gradientTensor builds a deterministic CHW tensor whose values are exact
// multiples of 1/255 so the uint8 quantization step is lossless.
func gradientTensor(c, h, w int) *ImageTensor {
	img := NewImageTensor(c, h, w)
	for ch := 0; ch < c; ch++ {
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				img.Data[ch*h*w+y*w+x] = float32((x*7+y*13+ch*50)%256) / 255.0
			}
		}
	}
	return img
}

func TestResizeBicubicTorchU8(t *testing.T) {
	t.Run("nil input returns nil", func(t *testing.T) {
		assert.Nil(t, ResizeBicubicTorchU8(nil, 4, 4))
	})

	t.Run("same size is the identity", func(t *testing.T) {
		img := gradientTensor(3, 9, 11)

		out := ResizeBicubicTorchU8(img, 9, 11)

		require.NotNil(t, out)
		assert.Equal(t, img.Data, out.Data)
	})

	t.Run("output dimensions follow the target", func(t *testing.T) {
		out := ResizeBicubicTorchU8(gradientTensor(3, 20, 30), 7, 5)

		assert.Equal(t, 3, out.Channels)
		assert.Equal(t, 7, out.Height)
		assert.Equal(t, 5, out.Width)
		assert.Len(t, out.Data, 3*7*5)
	})

	t.Run("constant image stays constant when downscaled", func(t *testing.T) {
		img := NewImageTensor(1, 16, 16)
		for i := range img.Data {
			img.Data[i] = 100.0 / 255.0
		}

		out := ResizeBicubicTorchU8(img, 5, 7)

		for _, v := range out.Data {
			assert.InDelta(t, 100.0/255.0, v, 1.1/255.0)
		}
	})

	t.Run("upscale and downscale stay within the unit range", func(t *testing.T) {
		for _, sz := range [][2]int{{40, 50}, {3, 3}, {1, 8}} {
			out := ResizeBicubicTorchU8(gradientTensor(3, 12, 12), sz[0], sz[1])
			for _, v := range out.Data {
				assert.GreaterOrEqual(t, v, float32(0))
				assert.LessOrEqual(t, v, float32(1))
			}
		}
	})

	t.Run("agrees with the Pillow path to a few quantization steps", func(t *testing.T) {
		img := gradientTensor(3, 32, 32)

		got := ResizeBicubicTorchU8(img, 12, 12)
		want := ResizeBicubicPIL8(img, 12, 12)

		require.Len(t, got.Data, len(want.Data))
		for i := range want.Data {
			assert.InDelta(t, want.Data[i], got.Data[i], 3.0/255.0)
		}
	})

	t.Run("only one axis changes", func(t *testing.T) {
		img := gradientTensor(1, 8, 16)

		out := ResizeBicubicTorchU8(img, 8, 4)

		assert.Equal(t, 8, out.Height)
		assert.Equal(t, 4, out.Width)

		for y := 0; y < 8; y++ {
			row := make([]uint8, 16)
			for x := range row {
				row[x] = quantizeToUint8(img.Data[y*16+x])
			}
			want := resampleAxisTorchU8(row, 1, 1, 16, 4, true)
			for x := 0; x < 4; x++ {
				assert.Equal(t, float32(want[x])/255.0, out.Data[y*4+x], "row %d col %d", y, x)
			}
		}
	})
}

func Test_quantizeCoeffsBits(t *testing.T) {
	t.Run("rounds half away from zero", func(t *testing.T) {
		k, maxAbs := quantizeCoeffsBits([][]float64{{0.5, -0.5}, {0.25}}, 2)

		assert.Equal(t, [][]int64{{2, -2}, {1}}, k)
		assert.Equal(t, int64(2), maxAbs)
	})

	t.Run("max abs tracks negative coefficients", func(t *testing.T) {
		_, maxAbs := quantizeCoeffsBits([][]float64{{0.1, -0.9}}, 4)

		assert.Equal(t, int64(14), maxAbs)
	})

	t.Run("empty input", func(t *testing.T) {
		k, maxAbs := quantizeCoeffsBits(nil, 8)

		assert.Empty(t, k)
		assert.Zero(t, maxAbs)
	})

	t.Run("more bits means larger magnitudes", func(t *testing.T) {
		_, lo := quantizeCoeffsBits([][]float64{{0.75}}, 4)
		_, hi := quantizeCoeffsBits([][]float64{{0.75}}, 14)

		assert.Greater(t, hi, lo)
		assert.Equal(t, int64(12288), hi)
	})
}

func Test_resampleAxisTorchU8(t *testing.T) {
	t.Run("identity size keeps pixels", func(t *testing.T) {
		src := []uint8{1, 2, 3, 4, 5, 6}

		assert.Equal(t, src, resampleAxisTorchU8(src, 1, 2, 3, 3, true))
		assert.Equal(t, src, resampleAxisTorchU8(src, 1, 2, 3, 2, false))
	})

	t.Run("horizontal downscale averages neighbours", func(t *testing.T) {
		src := []uint8{0, 0, 200, 200}

		out := resampleAxisTorchU8(src, 1, 1, 4, 2, true)

		require.Len(t, out, 2)
		assert.Less(t, out[0], uint8(100))
		assert.Greater(t, out[1], uint8(100))
	})

	t.Run("vertical output shape", func(t *testing.T) {
		src := make([]uint8, 2*6*3)

		out := resampleAxisTorchU8(src, 2, 6, 3, 2, false)

		assert.Len(t, out, 2*2*3)
	})

	t.Run("constant plane stays constant", func(t *testing.T) {
		src := make([]uint8, 10*10)
		for i := range src {
			src[i] = 77
		}

		for _, horizontal := range []bool{true, false} {
			out := resampleAxisTorchU8(src, 1, 10, 10, 4, horizontal)
			for _, v := range out {
				assert.InDelta(t, 77, int(v), 1)
			}
		}
	})

	t.Run("channels are independent", func(t *testing.T) {
		src := append(make([]uint8, 16), []uint8{255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255}...)

		out := resampleAxisTorchU8(src, 2, 4, 4, 2, true)

		require.Len(t, out, 2*4*2)
		for i := 0; i < 8; i++ {
			assert.Equal(t, uint8(0), out[i])
			assert.InDelta(t, 255, int(out[8+i]), 1)
		}
	})

	t.Run("overshoot is clipped to the byte range", func(t *testing.T) {
		src := []uint8{0, 0, 0, 255, 255, 255}

		out := resampleAxisTorchU8(src, 1, 1, 6, 12, true)

		require.Len(t, out, 12)
		assert.Equal(t, []uint8{0, 0, 0, 0, 0, 52, 203, 255, 255, 255, 255, 255}, out)
	})
}
