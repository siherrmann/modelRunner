package image

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TODO: add comment
func TestBicubicFilter(t *testing.T) {
	t.Run("center value is 1.0", func(t *testing.T) {
		assert.InDelta(t, 1.0, bicubicFilter(0), 1e-12)
	})

	t.Run("inner region |x|<1 matches the cubic formula", func(t *testing.T) {
		const a = -0.5
		for _, x := range []float64{0.25, 0.5, 0.75, 0.999} {
			want := ((a+2.0)*x-(a+3.0))*x*x + 1.0
			assert.InDelta(t, want, bicubicFilter(x), 1e-12, "x=%v", x)
		}
		assert.InDelta(t, 111.0/128.0, bicubicFilter(0.25), 1e-12)
		assert.InDelta(t, 29.0/128.0, bicubicFilter(0.75), 1e-12)
	})

	t.Run("outer region 1<=|x|<2 matches the cubic formula", func(t *testing.T) {
		const a = -0.5
		for _, x := range []float64{1.0, 1.25, 1.5, 1.999} {
			want := (((x-5.0)*x+8.0)*x - 4.0) * a
			assert.InDelta(t, want, bicubicFilter(x), 1e-12, "x=%v", x)
		}
		assert.InDelta(t, -9.0/128.0, bicubicFilter(1.25), 1e-12)
	})

	t.Run("beyond support is exactly zero", func(t *testing.T) {
		for _, x := range []float64{2.0, 2.0001, 3.0, 100.0, -2.0, -50.0} {
			assert.Equal(t, 0.0, bicubicFilter(x), "x=%v", x)
		}
	})

	t.Run("even function: f(x) == f(-x)", func(t *testing.T) {
		for _, x := range []float64{0.1, 0.5, 0.9999, 1.0, 1.5, 1.9999, 2.0, 3.0} {
			assert.Equal(t, bicubicFilter(x), bicubicFilter(-x), "x=%v", x)
		}
	})
}

// TODO: add comment
func TestResampleCoeffs(t *testing.T) {
	t.Run("upscale does not widen the filter regardless of ratio", func(t *testing.T) {
		_, lensSmall, _ := resampleCoeffs(2, 8)
		_, lensBig, _ := resampleCoeffs(2, 1000)
		maxLen := func(lens []int) int {
			m := 0
			for _, l := range lens {
				if l > m {
					m = l
				}
			}
			return m
		}
		assert.LessOrEqual(t, maxLen(lensSmall), 5)
		assert.LessOrEqual(t, maxLen(lensBig), 5)
	})

	t.Run("downscale widens the filter proportionally to the reduction ratio", func(t *testing.T) {
		_, lens2x, _ := resampleCoeffs(8, 4)
		_, lens8x, _ := resampleCoeffs(32, 4)
		maxLen := func(lens []int) int {
			m := 0
			for _, l := range lens {
				if l > m {
					m = l
				}
			}
			return m
		}
		assert.Greater(t, maxLen(lens8x), maxLen(lens2x),
			"a larger reduction ratio must widen the antialiasing window")
	})

	t.Run("weights sum to ~1.0 for every output index", func(t *testing.T) {
		for _, tc := range []struct{ in, out int }{
			{4, 4},
			{2, 9},
			{9, 2},
			{32, 3},
			{3, 32},
		} {
			_, lens, weights := resampleCoeffs(tc.in, tc.out)
			for xx := 0; xx < tc.out; xx++ {
				sum := 0.0
				require.Len(t, weights[xx], lens[xx])
				for _, w := range weights[xx] {
					sum += w
				}
				assert.InDelta(t, 1.0, sum, 1e-9, "in=%d out=%d xx=%d", tc.in, tc.out, xx)
			}
		}
	})

	t.Run("hand-computed downscale window: inSize=4, outSize=2", func(t *testing.T) {
		starts, lens, weights := resampleCoeffs(4, 2)

		require.Equal(t, []int{0, 0}, starts)
		require.Equal(t, []int{4, 4}, lens)

		want0 := []float64{111.0 / 242.0, 111.0 / 242.0, 29.0 / 242.0, -9.0 / 242.0}
		want1 := []float64{-9.0 / 242.0, 29.0 / 242.0, 111.0 / 242.0, 111.0 / 242.0}
		for i := range want0 {
			assert.InDelta(t, want0[i], weights[0][i], 1e-12, "xx=0 i=%d", i)
			assert.InDelta(t, want1[i], weights[1][i], 1e-12, "xx=1 i=%d", i)
		}
	})

	t.Run("hand-computed upscale window: inSize=2, outSize=4", func(t *testing.T) {
		starts, lens, weights := resampleCoeffs(2, 4)

		require.Equal(t, 0, starts[0])
		require.Equal(t, 2, lens[0])
		want := []float64{111.0 / 102.0, -9.0 / 102.0}
		for i := range want {
			assert.InDelta(t, want[i], weights[0][i], 1e-12, "i=%d", i)
		}
	})

	t.Run("zero-length input axis falls back to one clamped tap", func(t *testing.T) {
		starts, lens, weights := resampleCoeffs(0, 3)
		for xx := 0; xx < 3; xx++ {
			assert.Equal(t, 0, starts[xx], "xx=%d", xx)
			assert.Equal(t, 1, lens[xx], "xx=%d", xx)
			assert.Equal(t, []float64{1}, weights[xx], "xx=%d", xx)
		}
	})
}

// TODO: add comment
func TestResizeBicubic(t *testing.T) {
	t.Run("nil input returns nil", func(t *testing.T) {
		assert.Nil(t, ResizeBicubic(nil, 4, 4))
	})

	t.Run("identity size returns an exact copy", func(t *testing.T) {
		img := NewImageTensor(3, 5, 7)
		for i := range img.Data {
			img.Data[i] = float32(i%251) / 251.0
		}
		out := ResizeBicubic(img, 5, 7)
		require.NotNil(t, out)
		assert.Equal(t, img.Height, out.Height)
		assert.Equal(t, img.Width, out.Width)
		assert.Equal(t, img.Data, out.Data)
		out.Data[0] = 999
		assert.NotEqual(t, out.Data[0], img.Data[0])
	})

	t.Run("pure upscale preserves a uniform color", func(t *testing.T) {
		img := NewImageTensor(3, 4, 4)
		for i := range img.Data {
			img.Data[i] = 0.42
		}
		out := ResizeBicubic(img, 9, 11)
		require.NotNil(t, out)
		assert.Equal(t, 9, out.Height)
		assert.Equal(t, 11, out.Width)
		for i, v := range out.Data {
			assert.InDelta(t, 0.42, v, 1e-4, "index %d", i)
		}
	})

	t.Run("pure downscale preserves a uniform color", func(t *testing.T) {
		img := NewImageTensor(3, 20, 24)
		for i := range img.Data {
			img.Data[i] = 0.17
		}
		out := ResizeBicubic(img, 5, 8)
		require.NotNil(t, out)
		assert.Equal(t, 5, out.Height)
		assert.Equal(t, 8, out.Width)
		for i, v := range out.Data {
			assert.InDelta(t, 0.17, v, 1e-4, "index %d", i)
		}
	})

	t.Run("independent per-axis scale factors: gradient stays monotonic and row-invariant", func(t *testing.T) {
		const h, w = 10, 6
		img := NewImageTensor(1, h, w)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				img.Data[y*w+x] = float32(x) / float32(w-1)
			}
		}

		const targetH, targetW = 17, 15
		out := ResizeBicubic(img, targetH, targetW)
		require.NotNil(t, out)

		horizOnly := resampleAxisFloat(img, targetW, true)
		refRow := horizOnly.Data[0:targetW]

		for y := 0; y < targetH; y++ {
			row := out.Data[y*targetW : (y+1)*targetW]
			for x := 0; x < targetW; x++ {
				assert.InDelta(t, float64(refRow[x]), float64(row[x]), 1e-3,
					"row %d should match every other row (y-invariant input) at col %d", y, x)
			}
			for x := 1; x < targetW; x++ {
				assert.GreaterOrEqual(t, float64(row[x])+0.02, float64(row[x-1]),
					"row %d should stay ~monotonic at col %d", y, x)
			}
		}
		assert.InDelta(t, 0.0, float64(out.Data[0]), 0.05, "left edge near 0")
		assert.InDelta(t, 1.0, float64(out.Data[targetW-1]), 0.05, "right edge near 1")
	})
}

// TODO: add comment
func TestResampleAxisFloat(t *testing.T) {
	t.Run("identity size returns an exact copy", func(t *testing.T) {
		img := NewImageTensor(2, 3, 4)
		for i := range img.Data {
			img.Data[i] = float32(i) * 0.01
		}
		out := resampleAxisFloat(img, 4, true)
		assert.Equal(t, img.Data, out.Data)

		outV := resampleAxisFloat(img, 3, false)
		assert.Equal(t, img.Data, outV.Data)
	})

	t.Run("hand-computed horizontal downscale", func(t *testing.T) {
		img := NewImageTensor(1, 1, 4)
		copy(img.Data, []float32{0, 1, 2, 3})
		out := resampleAxisFloat(img, 2, true)
		require.Equal(t, 2, out.Width)
		require.Equal(t, 1, out.Height)
		assert.InDelta(t, 142.0/242.0, out.Data[0], 1e-4)
		assert.InDelta(t, 584.0/242.0, out.Data[1], 1e-4)
	})

	t.Run("hand-computed vertical downscale matches the horizontal case", func(t *testing.T) {
		img := NewImageTensor(1, 4, 1)
		copy(img.Data, []float32{0, 1, 2, 3})
		out := resampleAxisFloat(img, 2, false)
		require.Equal(t, 2, out.Height)
		require.Equal(t, 1, out.Width)
		assert.InDelta(t, 142.0/242.0, out.Data[0], 1e-4)
		assert.InDelta(t, 584.0/242.0, out.Data[1], 1e-4)
	})
}

// TODO: add comment
func TestResizeBicubicPIL8(t *testing.T) {
	t.Run("nil input returns nil", func(t *testing.T) {
		assert.Nil(t, ResizeBicubicPIL8(nil, 4, 4))
	})

	t.Run("identity size still quantizes to the nearest 8-bit level", func(t *testing.T) {
		img := NewImageTensor(1, 2, 2)
		copy(img.Data, []float32{0.1234, 0.5001, 0.9999, 0.00001})
		out := ResizeBicubicPIL8(img, 2, 2)
		require.NotNil(t, out)
		for i, v := range img.Data {
			want := float32(quantizeToUint8(v)) / 255.0
			assert.Equal(t, want, out.Data[i], "index %d", i)
		}
	})

	t.Run("every output value is an exact multiple of 1/255", func(t *testing.T) {
		img := NewImageTensor(1, 6, 6)
		for y := 0; y < 6; y++ {
			for x := 0; x < 6; x++ {
				img.Data[y*6+x] = float32((y*6+x)%17) / 16.0
			}
		}
		out := ResizeBicubicPIL8(img, 11, 9)
		require.NotNil(t, out)
		for i, v := range out.Data {
			scaled := float64(v) * 255.0
			assert.InDelta(t, math.Round(scaled), scaled, 1e-3, "index %d not a multiple of 1/255", i)
		}
	})

	t.Run("uniform color round-trips exactly through up and down scale", func(t *testing.T) {
		img := NewImageTensor(3, 5, 5)
		for i := range img.Data {
			img.Data[i] = 0.6
		}
		want := float32(153) / 255.0

		up := ResizeBicubicPIL8(img, 12, 10)
		require.NotNil(t, up)
		for i, v := range up.Data {
			assert.Equal(t, want, v, "upscale index %d", i)
		}

		down := ResizeBicubicPIL8(img, 2, 3)
		require.NotNil(t, down)
		for i, v := range down.Data {
			assert.Equal(t, want, v, "downscale index %d", i)
		}
	})

	t.Run("independent per-axis scale factors: gradient stays monotonic and row-invariant", func(t *testing.T) {
		const h, w = 10, 6
		img := NewImageTensor(1, h, w)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				img.Data[y*w+x] = float32(x) / float32(w-1)
			}
		}

		const targetH, targetW = 17, 15
		out := ResizeBicubicPIL8(img, targetH, targetW)
		require.NotNil(t, out)

		refRow := out.Data[0:targetW]
		for y := 0; y < targetH; y++ {
			row := out.Data[y*targetW : (y+1)*targetW]
			assert.Equal(t, refRow, row, "row %d should equal row 0 exactly", y)
			for x := 1; x < targetW; x++ {
				assert.GreaterOrEqual(t, float64(row[x])+2.0/255.0, float64(row[x-1]),
					"row %d should stay ~monotonic at col %d", y, x)
			}
		}
	})
}

// TODO: add comment
func TestResampleAxisPIL8(t *testing.T) {
	t.Run("hand-computed horizontal downscale", func(t *testing.T) {
		src := []uint8{0, 85, 170, 255}
		out := resampleAxisPIL8(src, 1, 1, 4, 2, true)
		require.Len(t, out, 2)
		assert.Equal(t, uint8(50), out[0])
		assert.Equal(t, uint8(205), out[1])
	})

	t.Run("hand-computed vertical downscale matches the horizontal case", func(t *testing.T) {
		src := []uint8{0, 85, 170, 255}
		out := resampleAxisPIL8(src, 1, 4, 1, 2, false)
		require.Len(t, out, 2)
		assert.Equal(t, uint8(50), out[0])
		assert.Equal(t, uint8(205), out[1])
	})

	t.Run("multi-channel planar data is resampled independently per channel", func(t *testing.T) {
		src := []uint8{0, 85, 170, 255, 0, 85, 170, 255}
		out := resampleAxisPIL8(src, 2, 1, 4, 2, true)
		require.Len(t, out, 4)
		assert.Equal(t, []uint8{50, 205, 50, 205}, out)
	})
}

// TODO: add comment
func TestQuantizeToUint8(t *testing.T) {
	t.Run("clamps values below 0", func(t *testing.T) {
		assert.Equal(t, uint8(0), quantizeToUint8(-0.5))
		assert.Equal(t, uint8(0), quantizeToUint8(-0.0001))
	})

	t.Run("clamps values above 1.0", func(t *testing.T) {
		assert.Equal(t, uint8(255), quantizeToUint8(1.5))
		assert.Equal(t, uint8(255), quantizeToUint8(1.0001))
	})

	t.Run("rounds ordinary mid-range values", func(t *testing.T) {
		assert.Equal(t, uint8(0), quantizeToUint8(0))
		assert.Equal(t, uint8(255), quantizeToUint8(1.0))
		assert.Equal(t, uint8(153), quantizeToUint8(0.6))
		assert.Equal(t, uint8(128), quantizeToUint8(0.5))
	})
}

// TODO: add comment
func TestQuantizeCoeffs(t *testing.T) {
	one := float64(int64(1) << PIL_PRECISION_BITS)
	halfULP := 0.5 / one

	weights := [][]float64{{halfULP, -halfULP, 0.375, -0.375, 0}}
	got := quantizeCoeffs(weights)
	require.Len(t, got, 1)

	want := []int64{1, -1, 1572864, -1572864, 0}
	assert.Equal(t, want, got[0])
}

// TODO: add comment
func TestClip8(t *testing.T) {
	const one = int64(1) << PIL_PRECISION_BITS

	t.Run("clamps at the low end", func(t *testing.T) {
		assert.Equal(t, uint8(0), clip8(0))
		assert.Equal(t, uint8(0), clip8(-1))
		assert.Equal(t, uint8(0), clip8(-100*one))
	})

	t.Run("clamps at the high end", func(t *testing.T) {
		assert.Equal(t, uint8(255), clip8(255*one))
		assert.Equal(t, uint8(255), clip8(300*one))
	})

	t.Run("passes through a normal mid-range value", func(t *testing.T) {
		assert.Equal(t, uint8(128), clip8(128*one))
		assert.Equal(t, uint8(200), clip8(200*one+one/2))
		assert.Equal(t, uint8(1), clip8(one+1))
	})
}
