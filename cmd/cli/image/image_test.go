package image

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// testPNG is a PNG of 3 x 2 pixels.
func testPNG(t *testing.T) []byte {
	t.Helper()
	var b bytes.Buffer
	require.NoError(t, png.Encode(&b, image.NewNRGBA(image.Rect(0, 0, 3, 2))))
	return b.Bytes()
}

// withImage is a mock API on which the model m loads as "sd" and generates the
// image want, emitting two steps.
func withImage(t *testing.T, m *model.Model, want *model.Image) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, m).Return(&model.Model{ID: "sd"}, nil)
	pngBytes := testPNG(t)
	api.EXPECT().CreateImage(mock.Anything, want, mock.Anything).
		RunAndReturn(func(_ context.Context, i *model.Image, emit func(model.ImageStep)) (*model.Image, error) {
			emit(model.ImageStep{Step: 1, Steps: 2})
			emit(model.ImageStep{Step: 2, Steps: 2})
			out := *i
			out.PNG = pngBytes
			return &out, nil
		})
	return api
}

func TestImage_Columns(t *testing.T) {
	t.Run("out, size, seed and prompt", func(t *testing.T) {
		assert.Equal(t, []string{"out", "width", "height", "seed", "prompt"}, (&Image{}).Columns())
	})
}

func TestImage_Rows(t *testing.T) {
	t.Run("one row with the file and the generation", func(t *testing.T) {
		i := &Image{Image: model.Image{Prompt: "a cat", Width: 3, Height: 2, Seed: 7}, Out: "cat.png"}
		assert.Equal(t, [][]string{{"cat.png", "3", "2", "7", "a cat"}}, i.Rows())
	})
}

func TestImage_Keys(t *testing.T) {
	t.Run("the file is the key", func(t *testing.T) {
		assert.Equal(t, []string{"cat.png"}, (&Image{Out: "cat.png"}).Keys())
	})
}

func TestResource(t *testing.T) {
	sd := &model.Model{Kind: model.KIND_IMAGE, Path: "./sd.gguf"}

	t.Run("create image writes the png, prints its row and reports the steps on stderr", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "cat.png")
		api := withImage(t, sd, &model.Image{Model: "sd", Prompt: "a cat", Seed: 7})
		stdout, stderr, err := clitest.Run(t, api, Resource, "", "create", "image", "--model", "./sd.gguf", "--prompt", "a cat", "--seed", "7", "--out", out)
		require.NoError(t, err)
		assert.Equal(t, "OUT"+pad(out, "OUT")+"  WIDTH  HEIGHT  SEED  PROMPT\n"+out+"  3      2       7     a cat\n", stdout)
		assert.Equal(t, "step 1/2\nstep 2/2\n", stderr)
		got, err := os.ReadFile(out)
		require.NoError(t, err)
		assert.Equal(t, testPNG(t), got)
	})

	t.Run("every flag reaches the model and the image, -o json prints it without the png", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "house.png")
		m := &model.Model{Kind: model.KIND_IMAGE, Path: "./sd.gguf", ControlNet: "./canny", Adapter: "lcm.safetensors", AdapterScale: 0.5}
		scale := float32(0.8)
		want := &model.Image{
			Model: "sd", Prompt: "a house", Negative: "blur", Width: 64, Height: 32, Steps: 4, GuidanceScale: 1.5,
			Seed: 3, Scheduler: "ddim", ControlImage: "edges.png", ControlScale: &scale,
		}
		stdout, _, err := clitest.Run(t, withImage(t, m, want), Resource, "", "create", "image", "-m", "./sd.gguf",
			"--controlnet", "./canny", "--adapter", "lcm.safetensors", "--adapter-scale", "0.5",
			"--prompt", "a house", "--negative", "blur", "--width", "64", "--height", "32", "--steps", "4", "--guidance", "1.5",
			"--seed", "3", "--scheduler", "ddim", "--control-image", "edges.png", "--control-scale", "0.8", "--out", out, "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, stdout, `"out": `+strconv.Quote(out))
		assert.Contains(t, stdout, `"width": 3`)
		assert.Contains(t, stdout, `"controlScale": 0.8`)
		assert.NotContains(t, stdout, `"png"`)
	})

	t.Run("-o id prints the file", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "cat.png")
		stdout, _, err := clitest.Run(t, withImage(t, sd, &model.Image{Model: "sd", Prompt: "a cat"}), Resource, "", "create", "image", "--model", "./sd.gguf", "--prompt", "a cat", "--out", out, "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, out+"\n", stdout)
	})

	t.Run("without --out the image goes to output.png", func(t *testing.T) {
		t.Chdir(t.TempDir())
		_, _, err := clitest.Run(t, withImage(t, sd, &model.Image{Model: "sd", Prompt: "a cat"}), Resource, "", "create", "image", "--model", "./sd.gguf", "--prompt", "a cat")
		require.NoError(t, err)
		assert.FileExists(t, "output.png")
	})

	t.Run("an empty --out is refused before loading", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "image", "--model", "./sd.gguf", "--prompt", "a cat", "--out", "")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("--prompt is required", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "image", "--model", "./sd.gguf")
		assert.ErrorContains(t, err, "prompt")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "sd"}, nil)
		api.EXPECT().CreateImage(mock.Anything, mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "image", "--model", "./sd.gguf", "--prompt", "a cat", "--out", filepath.Join(t.TempDir(), "x.png"))
		assert.ErrorIs(t, err, boom)
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "image", "--model", "./sd.gguf", "--prompt", "a cat")
		assert.ErrorIs(t, err, boom)
	})
}

func Test_written(t *testing.T) {
	t.Run("writes the png and returns its size without the png", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "a.png")
		got, err := written(&model.Image{Prompt: "p", PNG: testPNG(t)}, out)
		require.NoError(t, err)
		assert.Nil(t, got.PNG)
		assert.Equal(t, 3, got.Width)
		assert.Equal(t, 2, got.Height)
		assert.Equal(t, out, got.Out)
		assert.FileExists(t, out)
	})

	t.Run("bytes that are no png are an error", func(t *testing.T) {
		_, err := written(&model.Image{PNG: []byte("nope")}, filepath.Join(t.TempDir(), "a.png"))
		assert.ErrorContains(t, err, "no PNG")
	})

	t.Run("a file that cannot be written is an error", func(t *testing.T) {
		_, err := written(&model.Image{PNG: testPNG(t)}, filepath.Join(t.TempDir(), "missing", "a.png"))
		assert.Error(t, err)
	})
}

// pad is the spaces the table puts after header to align it with the cell
// below it.
func pad(cell, header string) string {
	return string(bytes.Repeat([]byte(" "), len(cell)-len(header)))
}
