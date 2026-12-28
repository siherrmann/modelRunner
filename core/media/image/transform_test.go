package image

import (
	"bytes"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// writePNG encodes img to dir/name and returns the path.
func writePNG(t *testing.T, dir, name string, img image.Image) string {
	t.Helper()
	path := filepath.Join(dir, name)
	f, err := os.Create(path)
	require.NoError(t, err)
	defer f.Close()
	require.NoError(t, png.Encode(f, img))
	return path
}

// writeJPEG encodes img to dir/name and returns the path.
func writeJPEG(t *testing.T, dir, name string, img image.Image) string {
	t.Helper()
	path := filepath.Join(dir, name)
	f, err := os.Create(path)
	require.NoError(t, err)
	defer f.Close()
	require.NoError(t, jpeg.Encode(f, img, &jpeg.Options{Quality: 100}))
	return path
}

func solidRGBA(w, h int, c color.RGBA) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetRGBA(x, y, c)
		}
	}
	return img
}

func TestNewImageTensor(t *testing.T) {
	t.Run("allocates zeroed CHW buffer", func(t *testing.T) {
		tensor := NewImageTensor(3, 16, 8)
		require.NotNil(t, tensor)
		assert.Equal(t, 3, tensor.Channels)
		assert.Equal(t, 16, tensor.Height)
		assert.Equal(t, 8, tensor.Width)
		require.Len(t, tensor.Data, 3*16*8)
		for _, v := range tensor.Data {
			require.Zero(t, v)
		}
	})

	t.Run("zero sized dimension gives empty data", func(t *testing.T) {
		tensor := NewImageTensor(3, 0, 5)
		require.NotNil(t, tensor)
		assert.Empty(t, tensor.Data)
	})

	t.Run("single channel", func(t *testing.T) {
		tensor := NewImageTensor(1, 2, 2)
		assert.Len(t, tensor.Data, 4)
	})
}

func TestLoadImage(t *testing.T) {
	dir := t.TempDir()

	t.Run("PNG keeps CHW layout and exact values", func(t *testing.T) {
		img := image.NewRGBA(image.Rect(0, 0, 3, 2))
		img.SetRGBA(0, 0, color.RGBA{R: 255, A: 255})
		img.SetRGBA(2, 1, color.RGBA{B: 255, A: 255})
		path := writePNG(t, dir, "px.png", img)

		got, err := LoadImage(path)
		require.NoError(t, err)
		require.NotNil(t, got)
		assert.Equal(t, 3, got.Channels)
		assert.Equal(t, 2, got.Height)
		assert.Equal(t, 3, got.Width)
		require.Len(t, got.Data, 3*2*3)
		hw := 2 * 3
		assert.Equal(t, float32(1), got.Data[0*hw+0*3+0], "R of pixel (0,0)")
		assert.Equal(t, float32(0), got.Data[1*hw+0*3+0], "G of pixel (0,0)")
		assert.Equal(t, float32(1), got.Data[2*hw+1*3+2], "B of pixel (2,1)")
		assert.Equal(t, float32(0), got.Data[0*hw+1*3+2], "R of pixel (2,1)")
	})

	t.Run("JPEG 4:2:0 solid color decodes close to source", func(t *testing.T) {
		path := writeJPEG(t, dir, "solid.jpg", solidRGBA(16, 16, color.RGBA{R: 255, G: 128, B: 0, A: 255}))
		got, err := LoadImage(path)
		require.NoError(t, err)
		assert.Equal(t, 16, got.Height)
		assert.Equal(t, 16, got.Width)
		hw := 16 * 16
		assert.InDelta(t, 1.0, got.Data[0*hw+8*16+8], 0.08)
		assert.InDelta(t, 0.5, got.Data[1*hw+8*16+8], 0.08)
		assert.InDelta(t, 0.0, got.Data[2*hw+8*16+8], 0.08)
	})

	t.Run("JPEG with odd dimensions stays in range", func(t *testing.T) {
		img := image.NewRGBA(image.Rect(0, 0, 7, 5))
		for y := 0; y < 5; y++ {
			for x := 0; x < 7; x++ {
				img.SetRGBA(x, y, color.RGBA{R: uint8(x * 36), G: uint8(y * 50), B: 100, A: 255})
			}
		}
		got, err := LoadImage(writeJPEG(t, dir, "odd.jpg", img))
		require.NoError(t, err)
		assert.Equal(t, 5, got.Height)
		assert.Equal(t, 7, got.Width)
		for i, v := range got.Data {
			require.GreaterOrEqual(t, v, float32(0), "index %d", i)
			require.LessOrEqual(t, v, float32(1), "index %d", i)
		}
	})

	t.Run("grayscale JPEG decodes to equal channels", func(t *testing.T) {
		g := image.NewGray(image.Rect(0, 0, 8, 8))
		for i := range g.Pix {
			g.Pix[i] = 200
		}
		got, err := LoadImage(writeJPEG(t, dir, "gray.jpg", g))
		require.NoError(t, err)
		hw := 8 * 8
		for c := 0; c < 3; c++ {
			assert.InDelta(t, 200.0/255.0, got.Data[c*hw+3], 0.02, "channel %d", c)
		}
	})

	t.Run("errors", func(t *testing.T) {
		corrupt := filepath.Join(dir, "corrupt.png")
		require.NoError(t, os.WriteFile(corrupt, []byte("not an image"), 0o644))
		truncatedJPEG := filepath.Join(dir, "truncated.jpg")
		require.NoError(t, os.WriteFile(truncatedJPEG, []byte{0xFF, 0xD8, 0xFF, 0xD9}, 0o644))
		empty := filepath.Join(dir, "empty.png")
		require.NoError(t, os.WriteFile(empty, nil, 0o644))

		for _, tc := range []struct {
			name string
			path string
			msg  string
		}{
			{"missing file", filepath.Join(dir, "missing.png"), "failed to open"},
			{"corrupt data", corrupt, "failed to decode"},
			{"empty file", empty, "failed to decode"},
			{"JPEG without a frame", truncatedJPEG, "failed to decode"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				got, err := LoadImage(tc.path)
				assert.ErrorContains(t, err, tc.msg)
				assert.Nil(t, got)
			})
		}
	})
}

func TestResizeBilinear(t *testing.T) {
	t.Run("same size is identity", func(t *testing.T) {
		src := NewImageTensor(3, 4, 5)
		for i := range src.Data {
			src.Data[i] = float32(i) / 100
		}
		got := ResizeBilinear(src, 4, 5)
		require.Len(t, got.Data, len(src.Data))
		for i := range src.Data {
			assert.InDelta(t, src.Data[i], got.Data[i], 1e-5, "index %d", i)
		}
	})

	t.Run("upscale keeps shape and corners", func(t *testing.T) {
		src := NewImageTensor(1, 2, 2)
		copy(src.Data, []float32{0, 1, 2, 3})
		got := ResizeBilinear(src, 4, 4)
		assert.Equal(t, 1, got.Channels)
		assert.Equal(t, 4, got.Height)
		assert.Equal(t, 4, got.Width)
		require.Len(t, got.Data, 16)
		assert.InDelta(t, 0, got.Data[0], 1e-5)
		assert.InDelta(t, 1, got.Data[3], 1e-5)
		assert.InDelta(t, 2, got.Data[12], 1e-5)
		assert.InDelta(t, 3, got.Data[15], 1e-5)
		for i, v := range got.Data {
			require.GreaterOrEqual(t, v, float32(0), "index %d", i)
			require.LessOrEqual(t, v, float32(3), "index %d", i)
		}
	})

	t.Run("downscale averages neighbours", func(t *testing.T) {
		src := NewImageTensor(1, 2, 2)
		copy(src.Data, []float32{0, 2, 4, 6})
		got := ResizeBilinear(src, 1, 1)
		require.Len(t, got.Data, 1)
		assert.InDelta(t, 3, got.Data[0], 1e-5)
	})

	t.Run("constant image stays constant", func(t *testing.T) {
		src := NewImageTensor(3, 6, 6)
		for i := range src.Data {
			src.Data[i] = 0.25
		}
		got := ResizeBilinear(src, 10, 3)
		require.Len(t, got.Data, 3*10*3)
		for _, v := range got.Data {
			require.InDelta(t, 0.25, v, 1e-6)
		}
	})

	t.Run("channels are independent", func(t *testing.T) {
		src := NewImageTensor(2, 3, 3)
		for i := 9; i < 18; i++ {
			src.Data[i] = 1
		}
		got := ResizeBilinear(src, 5, 5)
		for i := 0; i < 25; i++ {
			require.InDelta(t, 0, got.Data[i], 1e-6)
			require.InDelta(t, 1, got.Data[25+i], 1e-6)
		}
	})
}

func TestNormalize(t *testing.T) {
	t.Run("per-channel mean and std", func(t *testing.T) {
		src := NewImageTensor(3, 1, 2)
		copy(src.Data, []float32{1, 1, 0.5, 0.5, 0, 0})
		got := Normalize(src, []float32{0.5, 0.25, 0}, []float32{0.5, 0.25, 2})
		assert.Equal(t, []float32{1, 1, 1, 1, 0, 0}, got.Data)
	})

	t.Run("nil mean and std are the identity", func(t *testing.T) {
		src := NewImageTensor(3, 2, 2)
		for i := range src.Data {
			src.Data[i] = float32(i)
		}
		got := Normalize(src, nil, nil)
		assert.Equal(t, src.Data, got.Data)
	})

	t.Run("zero std falls back to one", func(t *testing.T) {
		src := NewImageTensor(1, 1, 2)
		copy(src.Data, []float32{3, 5})
		got := Normalize(src, []float32{1}, []float32{0})
		assert.Equal(t, []float32{2, 4}, got.Data)
	})

	t.Run("short mean and std only cover leading channels", func(t *testing.T) {
		src := NewImageTensor(2, 1, 1)
		copy(src.Data, []float32{4, 4})
		got := Normalize(src, []float32{2}, []float32{2})
		assert.Equal(t, []float32{1, 4}, got.Data)
	})

	t.Run("input is not mutated and metadata is kept", func(t *testing.T) {
		src := NewImageTensor(3, 2, 4)
		for i := range src.Data {
			src.Data[i] = 1
		}
		got := Normalize(src, []float32{1, 1, 1}, []float32{1, 1, 1})
		assert.Equal(t, 3, got.Channels)
		assert.Equal(t, 2, got.Height)
		assert.Equal(t, 4, got.Width)
		for _, v := range src.Data {
			require.Equal(t, float32(1), v)
		}
		for _, v := range got.Data {
			require.Equal(t, float32(0), v)
		}
	})
}

func TestPatchify(t *testing.T) {
	t.Run("layout is patch-major then channel then row", func(t *testing.T) {
		const c, h, w = 2, 4, 4
		src := NewImageTensor(c, h, w)
		for i := range src.Data {
			src.Data[i] = float32(i)
		}
		patches, n, dim := Patchify(src, 2, 2)
		assert.Equal(t, 4, n)
		assert.Equal(t, c*2*2, dim)
		require.Len(t, patches, n*dim)
		// patch 1 = top-right (py=0, px=1); channel 1; second row, second col
		want := float32(1*h*w + 1*w + 3)
		assert.Equal(t, want, patches[1*dim+1*4+3])
		// patch 2 = bottom-left; channel 0; first element
		assert.Equal(t, float32(2*w), patches[2*dim])
	})

	t.Run("spatial partitioning counts", func(t *testing.T) {
		patches, n, dim := Patchify(NewImageTensor(3, 8, 8), 4, 4)
		assert.Equal(t, 4, n)
		assert.Equal(t, 48, dim)
		assert.Len(t, patches, 4*48)
	})

	t.Run("non-rectangular patches", func(t *testing.T) {
		_, n, dim := Patchify(NewImageTensor(1, 4, 6), 2, 3)
		assert.Equal(t, 4, n)
		assert.Equal(t, 6, dim)
	})

	t.Run("remainder rows and columns are dropped", func(t *testing.T) {
		_, n, _ := Patchify(NewImageTensor(1, 10, 10), 4, 4)
		assert.Equal(t, 4, n)
	})

	t.Run("patch larger than image yields no patches", func(t *testing.T) {
		patches, n, _ := Patchify(NewImageTensor(1, 3, 3), 4, 4)
		assert.Zero(t, n)
		assert.Empty(t, patches)
	})
}

func TestClampFloat(t *testing.T) {
	for _, tc := range []struct {
		name            string
		v, lo, hi, want float32
	}{
		{"below range", -1, 0, 1, 0},
		{"above range", 2, 0, 1, 1},
		{"inside range", 0.5, 0, 1, 0.5},
		{"on lower bound", 0, 0, 1, 0},
		{"on upper bound", 1, 0, 1, 1},
		{"degenerate range", 5, 2, 2, 2},
		{"negative range", -7, -5, -1, -5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, ClampFloat(tc.v, tc.lo, tc.hi))
		})
	}
}

func TestImageTensor_ToNRGBA(t *testing.T) {
	t.Run("maps CHW floats to opaque bytes", func(t *testing.T) {
		src := NewImageTensor(3, 1, 2)
		copy(src.Data, []float32{1, 0, 0.5, 0.5, 0, 1})
		got := src.ToNRGBA()
		require.NotNil(t, got)
		assert.Equal(t, 2, got.Bounds().Dx())
		assert.Equal(t, 1, got.Bounds().Dy())
		assert.Equal(t, color.NRGBA{R: 255, G: 127, B: 0, A: 255}, got.NRGBAAt(0, 0))
		assert.Equal(t, color.NRGBA{R: 0, G: 127, B: 255, A: 255}, got.NRGBAAt(1, 0))
	})

	t.Run("out-of-range values are clamped", func(t *testing.T) {
		src := NewImageTensor(3, 1, 1)
		copy(src.Data, []float32{5, -3, 1})
		assert.Equal(t, color.NRGBA{R: 255, G: 0, B: 255, A: 255}, src.ToNRGBA().NRGBAAt(0, 0))
	})

	t.Run("fewer than three channels leave the rest black", func(t *testing.T) {
		one := NewImageTensor(1, 1, 1)
		one.Data[0] = 1
		assert.Equal(t, color.NRGBA{R: 255, A: 255}, one.ToNRGBA().NRGBAAt(0, 0))

		two := NewImageTensor(2, 1, 1)
		two.Data[0], two.Data[1] = 1, 1
		assert.Equal(t, color.NRGBA{R: 255, G: 255, A: 255}, two.ToNRGBA().NRGBAAt(0, 0))
	})

	t.Run("zero channels is opaque black", func(t *testing.T) {
		zero := &ImageTensor{Channels: 0, Height: 1, Width: 1}
		assert.Equal(t, color.NRGBA{A: 255}, zero.ToNRGBA().NRGBAAt(0, 0))
	})

	t.Run("empty tensor gives empty image", func(t *testing.T) {
		got := NewImageTensor(3, 0, 0).ToNRGBA()
		require.NotNil(t, got)
		assert.True(t, got.Bounds().Empty())
	})
}

func TestImageTensor_SavePNG(t *testing.T) {
	t.Run("round trips through LoadImage", func(t *testing.T) {
		src := NewImageTensor(3, 2, 3)
		for i := range src.Data {
			src.Data[i] = float32(i % 2) // 0 or 1: exact after quantization
		}
		path := filepath.Join(t.TempDir(), "out.png")
		require.NoError(t, src.SavePNG(path))

		got, err := LoadImage(path)
		require.NoError(t, err)
		assert.Equal(t, src.Height, got.Height)
		assert.Equal(t, src.Width, got.Width)
		assert.Equal(t, src.Data, got.Data)
	})

	t.Run("creating the file fails for a missing directory", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "missing", "out.png")
		err := NewImageTensor(3, 2, 2).SavePNG(path)
		assert.ErrorContains(t, err, "failed to create PNG file")
	})

	t.Run("encoding fails for an empty image", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "empty.png")
		err := NewImageTensor(3, 0, 0).SavePNG(path)
		assert.ErrorContains(t, err, "failed to encode PNG file")
	})
}

func TestSavePNG(t *testing.T) {
	t.Run("writes a decodable file", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "saved.png")
		require.NoError(t, SavePNG(path, NewImageTensor(3, 4, 4)))
		got, err := LoadImage(path)
		require.NoError(t, err)
		assert.Equal(t, 4, got.Height)
		assert.Equal(t, 4, got.Width)
	})

	t.Run("nil tensor is rejected", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "nil.png")
		assert.ErrorContains(t, SavePNG(path, nil), "nil image tensor")
		_, err := os.Stat(path)
		assert.True(t, os.IsNotExist(err), "no file must be created")
	})

	t.Run("propagates the method error", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "missing", "x.png")
		assert.Error(t, SavePNG(path, NewImageTensor(3, 1, 1)))
	})
}

func TestDecode(t *testing.T) {
	red := color.RGBA{R: 255, A: 255}
	t.Run("png bytes become a CHW tensor in [0,1]", func(t *testing.T) {
		var buf bytes.Buffer
		require.NoError(t, png.Encode(&buf, solidRGBA(3, 2, red)))
		got, err := Decode(buf.Bytes())
		require.NoError(t, err)
		assert.Equal(t, []int{3, 2, 3}, []int{got.Channels, got.Height, got.Width})
		assert.InDelta(t, 1, got.Data[0], 1e-6)
		assert.InDelta(t, 0, got.Data[6], 1e-6)
	})
	t.Run("jpeg bytes use the exact decoder", func(t *testing.T) {
		var buf bytes.Buffer
		require.NoError(t, jpeg.Encode(&buf, solidRGBA(16, 8, red), &jpeg.Options{Quality: 100}))
		got, err := Decode(buf.Bytes())
		require.NoError(t, err)
		assert.Equal(t, []int{3, 8, 16}, []int{got.Channels, got.Height, got.Width})
		assert.InDelta(t, 1, got.Data[0], 0.02)
	})
	for name, data := range map[string][]byte{"empty": nil, "not an image": []byte("hello"), "truncated jpeg": {0xFF, 0xD8, 0xFF}} {
		t.Run(name, func(t *testing.T) {
			_, err := Decode(data)
			assert.Error(t, err)
		})
	}
}
