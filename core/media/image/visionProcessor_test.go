package image

import (
	"context"
	"image"
	"image/color"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewVisionProcessor(t *testing.T) {
	t.Run("stores target dimensions", func(t *testing.T) {
		vp := NewVisionProcessor(224, 112)
		require.NotNil(t, vp)
		assert.Equal(t, 224, vp.targetWidth)
		assert.Equal(t, 112, vp.targetHeight)
	})

	t.Run("implements FeatureExtractor", func(t *testing.T) {
		var _ FeatureExtractor = NewVisionProcessor(1, 1)
	})
}

func TestVisionProcessor_Process(t *testing.T) {
	ctx := context.Background()

	t.Run("image.Image input is converted and resized", func(t *testing.T) {
		vp := NewVisionProcessor(32, 24)
		src := image.NewRGBA(image.Rect(0, 0, 16, 16))
		for y := 0; y < 16; y++ {
			for x := 0; x < 16; x++ {
				src.Set(x, y, color.RGBA{R: 255, G: 0, B: 0, A: 255})
			}
		}
		res, err := vp.Process(ctx, src)
		require.NoError(t, err)
		tensor, ok := res.(*ImageTensor)
		require.True(t, ok)
		assert.Equal(t, 3, tensor.Channels)
		assert.Equal(t, 24, tensor.Height)
		assert.Equal(t, 32, tensor.Width)
		hw := 24 * 32
		assert.InDelta(t, 1.0, tensor.Data[5], 1e-5, "red")
		assert.InDelta(t, 0.0, tensor.Data[hw+5], 1e-5, "green")
		assert.InDelta(t, 0.0, tensor.Data[2*hw+5], 1e-5, "blue")
	})

	t.Run("image with non-zero origin uses its bounds", func(t *testing.T) {
		vp := NewVisionProcessor(4, 4)
		src := image.NewRGBA(image.Rect(10, 10, 14, 14))
		for y := 10; y < 14; y++ {
			for x := 10; x < 14; x++ {
				src.Set(x, y, color.RGBA{B: 255, A: 255})
			}
		}
		res, err := vp.Process(ctx, src)
		require.NoError(t, err)
		tensor := res.(*ImageTensor)
		assert.InDelta(t, 1.0, tensor.Data[2*16], 1e-5)
	})

	t.Run("*ImageTensor input is resized", func(t *testing.T) {
		vp := NewVisionProcessor(32, 32)
		in := NewImageTensor(3, 16, 16)
		for i := range in.Data {
			in.Data[i] = 0.5
		}
		res, err := vp.Process(ctx, in)
		require.NoError(t, err)
		tensor, ok := res.(*ImageTensor)
		require.True(t, ok)
		assert.Equal(t, 32, tensor.Height)
		assert.Equal(t, 32, tensor.Width)
		assert.InDelta(t, 0.5, tensor.Data[100], 1e-5)
	})

	t.Run("invalid input type is rejected", func(t *testing.T) {
		vp := NewVisionProcessor(32, 32)
		for _, tc := range []struct {
			name  string
			input any
		}{
			{"string", "invalid payload"},
			{"nil", nil},
			{"tensor value instead of pointer", ImageTensor{}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				res, err := vp.Process(ctx, tc.input)
				assert.ErrorContains(t, err, "expected image.Image or *image.ImageTensor")
				assert.Nil(t, res)
			})
		}
	})
}
