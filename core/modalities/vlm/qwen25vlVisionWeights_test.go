package vlm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	gpuerbackend "github.com/siherrmann/gpuer/backend"
)

// realAutoDriverAndEngine opens the best available real backend (Metal, HIP,
// CUDA, ...) for the heavyweight real-checkpoint scenarios.
func realAutoDriverAndEngine(t *testing.T) (gpuerbackend.GPUDriver, gpuerbackend.MathEngine, error) {
	t.Helper()
	p, err := gpuer.New(gpuer.PLATFORM_AUTO)
	if err != nil {
		return nil, nil, err
	}
	t.Cleanup(func() { _ = p.Close() })
	return p.Driver, p.Engine, nil
}

func TestLoadQwen25VLVisionWeights(t *testing.T) {
	env := newCPUEnv(t)
	d := env.G.Driver

	t.Run("rejects nil arguments", func(t *testing.T) {
		_, err := LoadQwen25VLVisionWeights(nil, nil, nil, nil)
		assert.Error(t, err)
		_, err = LoadQwen25VLVisionWeights(d, nil, nil, tinyQwenCanonical(2))
		assert.Error(t, err)
		_, err = LoadQwen25VLVisionWeights(d, nil, tinyQwenCfg(), nil)
		assert.Error(t, err)
	})
	t.Run("rejects a raw mmproj that was not wrapped", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, nil)
		_, err := LoadQwen25VLVisionWeights(d, nil, tinyQwenCfg(), openGGUFReader(t, path))
		require.Error(t, err)
		assert.ErrorContains(t, err, "OpenQwen25VLMMProj")
	})
	t.Run("loads every block of the synthetic tower", func(t *testing.T) {
		cfg := tinyQwenCfg()
		w, err := LoadQwen25VLVisionWeights(d, nil, cfg, tinyQwenCanonical(2))
		require.NoError(t, err)
		assert.Equal(t, 3*2*cfg.PatchSize*cfg.PatchSize, w.PatchDim)
		require.Len(t, w.Blocks, cfg.Depth)
		for i, b := range w.Blocks {
			for name, p := range map[string]gpuerbackend.DevicePtr{
				"LN1W": b.LN1W, "LN2W": b.LN2W, "QW": b.QW, "QB": b.QB, "KW": b.KW, "KB": b.KB,
				"VW": b.VW, "VB": b.VB, "OutW": b.OutW, "OutB": b.OutB, "GateW": b.GateW, "GateB": b.GateB,
				"UpW": b.UpW, "UpB": b.UpB, "DownW": b.DownW, "DownB": b.DownB,
			} {
				assert.NotNilf(t, p, "block %d %s", i, name)
			}
		}
		assert.NotNil(t, w.PostLNW)
		assert.NotNil(t, w.Merge0W)
		assert.NotNil(t, w.Merge0B)
		assert.NotNil(t, w.Merge2W)
		assert.NotNil(t, w.Merge2B)
		assert.NotNil(t, w.PatchEmbedW)
	})
	t.Run("q k v are split out of the fused projection in order", func(t *testing.T) {
		cfg := tinyQwenCfg()
		prov := tinyQwenCanonical(2)
		w, err := LoadQwen25VLVisionWeights(d, nil, cfg, prov)
		require.NoError(t, err)
		n := cfg.EmbeddingDim * cfg.EmbeddingDim
		fused := prov.tensors["visual.blocks.1.attn.qkv.weight"]
		assert.Equal(t, fused[:n], downloadF32(t, d, w.Blocks[1].QW, n))
		assert.Equal(t, fused[n:2*n], downloadF32(t, d, w.Blocks[1].KW, n))
		assert.Equal(t, fused[2*n:], downloadF32(t, d, w.Blocks[1].VW, n))
	})
	t.Run("patch embedding is repacked from an mmproj", func(t *testing.T) {
		path, raw := syntheticQwenMMProj(t, 2, nil)
		f, cfg, provider, err := OpenQwen25VLMMProj(path)
		require.NoError(t, err)
		defer f.Close()
		w, err := LoadQwen25VLVisionWeights(d, nil, cfg, provider)
		require.NoError(t, err)

		const area = 4
		combined := downloadF32(t, d, w.PatchEmbedW, cfg.EmbeddingDim*w.PatchDim)
		w0, w1 := raw["v.patch_embd.weight"], raw["v.patch_embd.weight.1"]
		for o := 0; o < cfg.EmbeddingDim; o++ {
			for c := 0; c < 3; c++ {
				for k := 0; k < area; k++ {
					src := (o*3+c)*area + k
					assert.Equal(t, w0[src], combined[o*w.PatchDim+(c*2+0)*area+k])
					assert.Equal(t, w1[src], combined[o*w.PatchDim+(c*2+1)*area+k])
				}
			}
		}
	})
	t.Run("real olmOCR-2 checkpoint loads every block", func(t *testing.T) {
		requireE2E(t)
		_, cfg, provider := openOlmocrMMProjMapped(t)
		driver, engine, err := realAutoDriverAndEngine(t)
		if err != nil {
			t.Skipf("no GPU backend: %v", err)
		}
		weights, err := LoadQwen25VLVisionWeights(driver, engine, cfg, provider)
		require.NoError(t, err)
		require.Len(t, weights.Blocks, cfg.Depth)
		for i, b := range weights.Blocks {
			assert.NotNil(t, b.LN1W, "block %d LN1W", i)
			assert.NotNil(t, b.QW, "block %d QW", i)
			assert.NotNil(t, b.GateW, "block %d GateW", i)
			assert.NotNil(t, b.DownB, "block %d DownB", i)
		}
		assert.NotNil(t, weights.PostLNW)
		assert.NotNil(t, weights.Merge0W)
		assert.NotNil(t, weights.Merge2W)
		assert.NotNil(t, weights.PatchEmbedW)
	})
	t.Run("real olmOCR-2 patch embedding repack matches the source tensors", func(t *testing.T) {
		requireE2E(t)
		f, cfg, provider := openOlmocrMMProjMapped(t)
		r := f.Reader()
		w0, err := r.GetTensorFloat32("v.patch_embd.weight")
		require.NoError(t, err)
		w1, err := r.GetTensorFloat32("v.patch_embd.weight.1")
		require.NoError(t, err)
		require.True(t, r.HasTensor("v.patch_embd.weight.1"))

		driver, engine, err := realAutoDriverAndEngine(t)
		if err != nil {
			t.Skipf("no GPU backend: %v", err)
		}
		weights, err := LoadQwen25VLVisionWeights(driver, engine, cfg, provider)
		require.NoError(t, err)

		const patchArea = 14 * 14
		require.Equal(t, 3*2*patchArea, weights.PatchDim)
		combined := downloadF32(t, driver, weights.PatchEmbedW, cfg.EmbeddingDim*weights.PatchDim)
		check := func(o, c, tt, py, px int) {
			src := w0
			if tt == 1 {
				src = w1
			}
			srcVal := src[((o*3+c)*14+py)*14+px]
			dstIdx := o*weights.PatchDim + (c*2+tt)*patchArea + py*14 + px
			assert.Equal(t, srcVal, combined[dstIdx], "o=%d c=%d t=%d py=%d px=%d", o, c, tt, py, px)
		}
		for _, o := range []int{0, 1, 639, 1279} {
			for _, c := range []int{0, 1, 2} {
				for _, tt := range []int{0, 1} {
					check(o, c, tt, 0, 0)
					check(o, c, tt, 13, 13)
					check(o, c, tt, 5, 9)
				}
			}
		}
	})
}

func Test_loadQwen25VLVisionWeightsHF(t *testing.T) {
	env := newCPUEnv(t)
	d := env.G.Driver
	cfg := tinyQwenCfg()

	clone := func() *mockTensorProvider {
		src := tinyQwenCanonical(2)
		out := &mockTensorProvider{tensors: map[string][]float32{}}
		for k, v := range src.tensors {
			out.tensors[k] = v
		}
		return out
	}

	t.Run("loads the synthetic tower", func(t *testing.T) {
		w, err := loadQwen25VLVisionWeightsHF(d, nil, cfg, tinyQwenCanonical(2))
		require.NoError(t, err)
		assert.Len(t, w.Blocks, cfg.Depth)
		assert.Equal(t, 24, w.PatchDim)
	})
	t.Run("single temporal slice derives PatchDim from the tensor", func(t *testing.T) {
		w, err := loadQwen25VLVisionWeightsHF(d, nil, cfg, tinyQwenCanonical(1))
		require.NoError(t, err)
		assert.Equal(t, 12, w.PatchDim)
	})
	t.Run("missing patch embedding", func(t *testing.T) {
		p := clone()
		delete(p.tensors, "visual.patch_embed.proj.weight")
		_, err := loadQwen25VLVisionWeightsHF(d, nil, cfg, p)
		assert.Error(t, err)
	})
	t.Run("patch embedding not divisible by the embedding dim", func(t *testing.T) {
		p := clone()
		p.tensors["visual.patch_embed.proj.weight"] = make([]float32, 7)
		_, err := loadQwen25VLVisionWeightsHF(d, nil, cfg, p)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not divisible by EmbeddingDim")
	})
	t.Run("non positive embedding dim", func(t *testing.T) {
		bad := *cfg
		bad.EmbeddingDim = 0
		_, err := loadQwen25VLVisionWeightsHF(d, nil, &bad, tinyQwenCanonical(2))
		assert.Error(t, err)
	})
	t.Run("fused qkv not divisible by three", func(t *testing.T) {
		p := clone()
		p.tensors["visual.blocks.0.attn.qkv.weight"] = make([]float32, 10)
		_, err := loadQwen25VLVisionWeightsHF(d, nil, cfg, p)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not divisible by 3")
	})
	t.Run("missing block tensor names the tensor", func(t *testing.T) {
		p := clone()
		delete(p.tensors, "visual.blocks.1.mlp.down_proj.bias")
		_, err := loadQwen25VLVisionWeightsHF(d, nil, cfg, p)
		require.Error(t, err)
		assert.ErrorContains(t, err, "visual.blocks.1.mlp.down_proj.bias")
	})
	t.Run("empty tensor is rejected", func(t *testing.T) {
		p := clone()
		p.tensors["visual.blocks.0.norm1.weight"] = []float32{}
		_, err := loadQwen25VLVisionWeightsHF(d, nil, cfg, p)
		require.Error(t, err)
		assert.ErrorContains(t, err, "empty")
	})
	t.Run("missing merger tensor", func(t *testing.T) {
		p := clone()
		delete(p.tensors, "visual.merger.mlp.2.weight")
		_, err := loadQwen25VLVisionWeightsHF(d, nil, cfg, p)
		assert.Error(t, err)
	})
}

func Test_freeQwen25VLVisionWeights(t *testing.T) {
	env := newCPUEnv(t)
	d := env.G.Driver

	t.Run("nil arguments are a no-op", func(t *testing.T) {
		assert.NotPanics(t, func() {
			freeQwen25VLVisionWeights(nil, nil)
			freeQwen25VLVisionWeights(d, nil)
		})
	})
	t.Run("frees populated and skips nil pointers", func(t *testing.T) {
		p, err := d.Alloc(16)
		require.NoError(t, err)
		w := &Qwen25VLVisionWeights{PatchEmbedW: p, Blocks: []Qwen25VLVisionBlockWeights{{}}}
		assert.NotPanics(t, func() { freeQwen25VLVisionWeights(d, w) })
	})
}
