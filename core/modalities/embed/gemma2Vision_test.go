package embed

import (
	"math"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/media/image"
)

// synthImage builds a c x h x w image whose values are exact uint8 steps, so
// that an identity resize reproduces them bit for bit.
func synthImage(c, h, w int) *image.ImageTensor {
	img := image.NewImageTensor(c, h, w)
	for i := range img.Data {
		img.Data[i] = float32((i*7)%256) / 255
	}
	return img
}

// visionHarness opens the synthetic checkpoint's vision tower on the CPU platform.
type visionHarness struct {
	g  *gpuer.Gpuer
	ck *gemma2Checkpoint
	st backend.Stream
	v  *gemma2Vision
}

func newVisionHarness(t *testing.T, o synthOpts) *visionHarness {
	t.Helper()
	o.Vision = true
	ck, err := openGemma2Checkpoint(synthGemma2Dir(t, o))
	require.NoError(t, err)
	t.Cleanup(func() { _ = ck.Close() })
	g := newCPUGpuer(t)
	st, err := g.Driver.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Driver.DestroyStream(st) })
	v, err := newGemma2Vision(ck, g.Driver, g.Engine, st)
	require.NoError(t, err)
	t.Cleanup(v.Close)
	return &visionHarness{g: g, ck: ck, st: st, v: v}
}

func TestNewGemma2Vision(t *testing.T) {
	t.Run("builds the tower from a synthetic checkpoint", func(t *testing.T) {
		h := newVisionHarness(t, synthOpts{})
		assert.Equal(t, synthPatch, h.v.patchSize)
		assert.Equal(t, synthMaxSoft, h.v.maxSoftTokens)
		assert.Equal(t, synthPoolK, h.v.poolK)
		assert.Equal(t, synthHidden, h.v.outDim, "outDim follows the embed_vision projection")
		assert.NotNil(t, h.v.enc)
	})

	t.Run("applies defaults for omitted vision config values", func(t *testing.T) {
		h := newVisionHarness(t, synthOpts{Config: func(cfg map[string]any) {
			vc := cfg["vision_config"].(map[string]any)
			delete(vc, "default_output_length")
			delete(vc, "rms_norm_eps")
			delete(vc, "rope_parameters")
		}})
		assert.Equal(t, 280, h.v.maxSoftTokens, "processor default of 280 soft tokens")
	})

	t.Run("nil checkpoint errors", func(t *testing.T) {
		g := newCPUGpuer(t)
		_, err := newGemma2Vision(nil, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "no vision_config")
	})

	t.Run("checkpoint without vision config errors", func(t *testing.T) {
		ck, err := openGemma2Checkpoint(synthGemma2Dir(t, synthOpts{}))
		require.NoError(t, err)
		defer ck.Close()
		g := newCPUGpuer(t)
		_, err = newGemma2Vision(ck, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "no vision_config")
	})

	t.Run("standardize=true is rejected", func(t *testing.T) {
		ck, err := openGemma2Checkpoint(synthGemma2Dir(t, synthOpts{Vision: true, Config: func(cfg map[string]any) {
			cfg["vision_config"].(map[string]any)["standardize"] = true
		}}))
		require.NoError(t, err)
		defer ck.Close()
		g := newCPUGpuer(t)
		_, err = newGemma2Vision(ck, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "standardize")
	})

	t.Run("missing embed_vision projection errors", func(t *testing.T) {
		ck, err := openGemma2Checkpoint(synthGemma2Dir(t, synthOpts{Vision: true, Drop: []string{"embed_vision.embedding_projection.weight"}}))
		require.NoError(t, err)
		defer ck.Close()
		g := newCPUGpuer(t)
		_, err = newGemma2Vision(ck, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "embedding_projection.weight missing")
	})

	t.Run("missing patch embedder weight errors", func(t *testing.T) {
		ck, err := openGemma2Checkpoint(synthGemma2Dir(t, synthOpts{Vision: true, Drop: []string{"vision_tower.patch_embedder.input_proj.weight"}}))
		require.NoError(t, err)
		defer ck.Close()
		g := newCPUGpuer(t)
		_, err = newGemma2Vision(ck, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "vision tower")
	})
}

func TestGemma2Vision_NumSoftTokens(t *testing.T) {
	h := newVisionHarness(t, synthOpts{})

	t.Run("matches the resize target grid", func(t *testing.T) {
		assert.Equal(t, 4, h.v.NumSoftTokens(8, 8))
		assert.Equal(t, 4, h.v.NumSoftTokens(16, 4))
	})

	t.Run("never exceeds the soft token budget", func(t *testing.T) {
		for _, hw := range [][2]int{{1, 1}, {100, 100}, {4, 64}, {64, 4}, {500, 20}, {20, 500}, {7, 9}} {
			n := h.v.NumSoftTokens(hw[0], hw[1])
			assert.Positive(t, n, "%v", hw)
			assert.LessOrEqual(t, n, synthMaxSoft, "%v", hw)
		}
	})

	t.Run("agrees with the tokens Encode produces", func(t *testing.T) {
		for _, hw := range [][2]int{{8, 8}, {12, 20}, {5, 40}} {
			img := synthImage(3, hw[0], hw[1])
			d, n, err := h.v.Encode(img)
			require.NoError(t, err, "%v", hw)
			_ = h.g.Driver.Free(d)
			assert.Equal(t, h.v.NumSoftTokens(hw[0], hw[1]), n, "%v", hw)
		}
	})
}

func TestGemma2Vision_Encode(t *testing.T) {
	h := newVisionHarness(t, synthOpts{})
	encode := func(t *testing.T, img *image.ImageTensor) ([]float32, int) {
		t.Helper()
		d, n, err := h.v.Encode(img)
		require.NoError(t, err)
		require.NotNil(t, d)
		out := downloadDevice(t, h.g, d, n*h.v.outDim)
		require.NoError(t, h.g.Driver.Free(d))
		return out, n
	}

	t.Run("produces finite soft tokens of the projected width", func(t *testing.T) {
		out, n := encode(t, synthImage(3, 8, 8))
		assert.Equal(t, 4, n)
		assert.Len(t, out, 4*synthHidden)
		assert.True(t, allFinite(out))
		assert.NotEqual(t, make([]float32, len(out)), out)
	})

	t.Run("deterministic", func(t *testing.T) {
		a, _ := encode(t, synthImage(3, 8, 8))
		b, _ := encode(t, synthImage(3, 8, 8))
		assert.Equal(t, a, b)
	})

	t.Run("different pixels give different tokens", func(t *testing.T) {
		img := synthImage(3, 8, 8)
		other := synthImage(3, 8, 8)
		for i := range other.Data {
			other.Data[i] = 1 - other.Data[i]
		}
		a, _ := encode(t, img)
		b, _ := encode(t, other)
		assert.NotEqual(t, a, b)
	})

	t.Run("non-square images use their own grid", func(t *testing.T) {
		out, n := encode(t, synthImage(3, 12, 20))
		assert.Equal(t, h.v.NumSoftTokens(12, 20), n)
		assert.True(t, allFinite(out))
	})

	t.Run("an image with the wrong channel count errors", func(t *testing.T) {
		d, n, err := h.v.Encode(synthImage(1, 8, 8))
		assert.Error(t, err)
		assert.Nil(t, d)
		assert.Zero(t, n)
	})

	t.Run("matches the HF reference on the real checkpoint", func(t *testing.T) {
		requireRealGemma2(t)
		ref := loadGemma2ImageRef(t)
		ck, err := openGemma2Checkpoint(gemma2CkptDir)
		require.NoError(t, err)
		defer ck.Close()
		g, err := gpuer.New(gpuer.PLATFORM_AUTO)
		require.NoError(t, err)
		defer g.Close()
		stream, err := g.Driver.CreateStream()
		require.NoError(t, err)
		defer g.Driver.DestroyStream(stream)
		v, err := newGemma2Vision(ck, g.Driver, g.Engine, stream)
		require.NoError(t, err)
		defer v.Close()

		for _, tc := range []struct {
			path string
			tol  float64
			cos  float64
		}{{gemma2TestImagePNG, 2e-3, 0.99999}, {gemma2TestImage, 2e-3, 0.99999}} {
			t.Run(tc.path, func(t *testing.T) {
				img, err := image.LoadImage(tc.path)
				if err != nil {
					t.Skip(err)
				}
				require.Equal(t, ref.SoftTokens, v.NumSoftTokens(img.Height, img.Width))
				d, n, err := v.Encode(img)
				require.NoError(t, err)
				require.Equal(t, ref.SoftTokens, n)
				dim := v.outDim
				out := downloadDevice(t, &gpuer.Gpuer{Driver: g.Driver}, d, n*dim)
				_ = g.Driver.Free(d)
				var maxd, sum, dot, na, nb float64
				for _, x := range out {
					sum += float64(x)
				}
				for i, tok := range []int{0, 1, n / 2, n - 1} {
					for j, want := range ref.SoftHead[i] {
						got := float64(out[tok*dim+j])
						maxd = math.Max(maxd, math.Abs(got-want))
						dot += got * want
						na += got * got
						nb += want * want
					}
				}
				assert.LessOrEqual(t, maxd, tc.tol, "soft head max abs diff")
				assert.GreaterOrEqual(t, dot/math.Sqrt(na*nb), tc.cos, "head cosine")
				assert.InDelta(t, ref.SoftSum, sum, 0.05, "soft token sum")
			})
		}
	})
}

func TestGemma2Vision_Close(t *testing.T) {
	t.Run("nil tower is a no-op", func(t *testing.T) {
		var v *gemma2Vision
		assert.NotPanics(t, v.Close)
	})

	t.Run("tower without encoder is a no-op", func(t *testing.T) {
		assert.NotPanics(t, (&gemma2Vision{}).Close)
	})

	t.Run("closing twice is safe and drops the encoder", func(t *testing.T) {
		h := newVisionHarness(t, synthOpts{})
		h.v.Close()
		assert.Nil(t, h.v.enc)
		assert.NotPanics(t, h.v.Close)
	})
}

func TestGemma2Patchify(t *testing.T) {
	t.Run("lays an exact-size image out as row-major patches", func(t *testing.T) {
		img := synthImage(3, 8, 8)
		patches, xs, ys, gh, gw := gemma2Patchify(img, 2, 4, 2)
		assert.Equal(t, 4, gh)
		assert.Equal(t, 4, gw)
		require.Len(t, patches, 16*12)
		require.Len(t, xs, 16)
		require.Len(t, ys, 16)
		for ph := 0; ph < gh; ph++ {
			for pw := 0; pw < gw; pw++ {
				idx := ph*gw + pw
				assert.Equal(t, int32(pw), xs[idx])
				assert.Equal(t, int32(ph), ys[idx])
				for py := 0; py < 2; py++ {
					for px := 0; px < 2; px++ {
						for c := 0; c < 3; c++ {
							want := img.Data[c*64+(ph*2+py)*8+pw*2+px]
							got := patches[idx*12+(py*2+px)*3+c]
							require.InDelta(t, want, got, 1e-6, "patch %d px (%d,%d) c%d", idx, py, px, c)
						}
					}
				}
			}
		}
	})

	t.Run("resizes large images down to the soft token budget", func(t *testing.T) {
		patches, xs, ys, gh, gw := gemma2Patchify(synthImage(3, 64, 64), 2, 4, 2)
		assert.Equal(t, 4, gh)
		assert.Equal(t, 4, gw)
		assert.Len(t, patches, gh*gw*12)
		assert.Len(t, xs, gh*gw)
		assert.Len(t, ys, gh*gw)
		for _, v := range patches {
			require.GreaterOrEqual(t, v, float32(0))
			require.LessOrEqual(t, v, float32(1))
		}
	})

	t.Run("grid keeps the aspect ratio of wide images", func(t *testing.T) {
		_, _, _, gh, gw := gemma2Patchify(synthImage(3, 8, 32), 2, 4, 2)
		assert.Less(t, gh, gw)
		assert.Equal(t, 0, gh%2)
		assert.Equal(t, 0, gw%2)
	})

	t.Run("matches the HF preprocessing reference", func(t *testing.T) {
		ref := loadGemma2ImageRef(t)
		for _, path := range []string{gemma2TestImagePNG, gemma2TestImage} {
			t.Run(path, func(t *testing.T) {
				if _, err := os.Stat(path); err != nil {
					t.Skip("no test image")
				}
				img, err := image.LoadImage(path)
				require.NoError(t, err)
				require.Equal(t, ref.ImageSize[0], img.Width)
				require.Equal(t, ref.ImageSize[1], img.Height)
				patches, xs, ys, gh, gw := gemma2Patchify(img, 16, 280, 3)
				require.Equal(t, ref.NumValid, gh*gw)
				var maxd float64
				for i, r := range []int{0, 1, gh*gw - 1} {
					for j, want := range ref.PixelHeadRows[i] {
						maxd = math.Max(maxd, math.Abs(float64(patches[r*768+j])-want))
					}
				}
				assert.LessOrEqual(t, maxd, 1e-3, "pixel max abs diff")
				for i, r := range []int{0, 1, 2, gh*gw - 1} {
					assert.Equal(t, int32(ref.PositionRows[i][0]), xs[r], "x of row %d", r)
					assert.Equal(t, int32(ref.PositionRows[i][1]), ys[r], "y of row %d", r)
				}
			})
		}
	})
}
