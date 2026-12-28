package vlm

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

type visionEncoderReference struct {
	Config struct {
		Depth           int   `json:"depth"`
		Hidden          int   `json:"hidden"`
		Heads           int   `json:"heads"`
		Inter           int   `json:"inter"`
		Patch           int   `json:"patch"`
		Merge           int   `json:"merge"`
		TPS             int   `json:"tps"`
		Window          int   `json:"window"`
		OutHidden       int   `json:"out_hidden"`
		InCh            int   `json:"in_ch"`
		FullAttnIndexes []int `json:"fullatt_block_indexes"`
	} `json:"config"`
	Grid           []int                `json:"grid"`
	Patches        []float32            `json:"patches"`
	Weights        map[string][]float32 `json:"weights"`
	ExpectedMerged []float32            `json:"expected_merged"`
	ExpectedShape  []int                `json:"expected_shape"`
}

func loadVisionEncoderReference(t *testing.T) *visionEncoderReference {
	t.Helper()
	raw, err := os.ReadFile("testdata/qwen25vl_vision_reference.json")
	require.NoError(t, err)
	ref := &visionEncoderReference{}
	require.NoError(t, json.Unmarshal(raw, ref))
	return ref
}

func cosineSimilarity(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// tinyQwenInput builds a valid VisionForwardInput for the miniature tower on a
// 4x4 patch grid (merge 2 -> 4 merged tokens).
func tinyQwenInput(t *testing.T, cfg *Qwen25VLVisionConfig, patchDim int) VisionForwardInput {
	t.Helper()
	const gridT, gridH, gridW, merge = 1, 4, 4, 2
	mergeUnit := merge * merge
	numPatches := gridT * gridH * gridW
	win, err := ComputeVisionWindowIndex(gridT, gridH, gridW, merge, cfg.WindowSize, cfg.PatchSize)
	require.NoError(t, err)
	pos, err := ComputeVisionPatchPositions(gridT, gridH, gridW, merge)
	require.NoError(t, err)
	patches, err := ReorderPatchRowsByWindow(detVals(numPatches*patchDim, 77), patchDim, win.Index, mergeUnit)
	require.NoError(t, err)
	h, err := ReorderByWindowGroups(pos.HPos, win.Index, mergeUnit)
	require.NoError(t, err)
	w, err := ReorderByWindowGroups(pos.WPos, win.Index, mergeUnit)
	require.NoError(t, err)
	return VisionForwardInput{
		Patches: patches, HPos: h, WPos: w, NumPatches: numPatches,
		CuSeqlens: []int32{0, int32(numPatches)}, CuWindowSeqlens: win.CuWindowSeqlens,
		ReverseIndex: win.ReverseIndex, MergeUnit: mergeUnit,
	}
}

func newTinyQwenEncoder(t *testing.T, env *cpuEnv) (*Qwen25VLVisionEncoder, *Qwen25VLVisionWeights) {
	t.Helper()
	cfg := tinyQwenCfg()
	w, err := LoadQwen25VLVisionWeights(env.G.Driver, env.G.Engine, cfg, tinyQwenCanonical(2))
	require.NoError(t, err)
	enc, err := NewQwen25VLVisionEncoder(env.G.Driver, env.G.Engine, env.Stream, cfg, w)
	require.NoError(t, err)
	return enc, w
}

func TestNewQwen25VLVisionEncoder(t *testing.T) {
	env := newCPUEnv(t)
	cfg := tinyQwenCfg()
	w, err := LoadQwen25VLVisionWeights(env.G.Driver, env.G.Engine, cfg, tinyQwenCanonical(2))
	require.NoError(t, err)

	t.Run("builds with all arguments", func(t *testing.T) {
		enc, err := NewQwen25VLVisionEncoder(env.G.Driver, env.G.Engine, env.Stream, cfg, w)
		require.NoError(t, err)
		assert.Same(t, cfg, enc.Config)
		assert.Same(t, w, enc.Weights)
	})
	t.Run("a nil stream is allowed", func(t *testing.T) {
		_, err := NewQwen25VLVisionEncoder(env.G.Driver, env.G.Engine, nil, cfg, w)
		assert.NoError(t, err)
	})
	t.Run("every other argument is required", func(t *testing.T) {
		_, err := NewQwen25VLVisionEncoder(nil, env.G.Engine, nil, cfg, w)
		assert.Error(t, err)
		_, err = NewQwen25VLVisionEncoder(env.G.Driver, nil, nil, cfg, w)
		assert.Error(t, err)
		_, err = NewQwen25VLVisionEncoder(env.G.Driver, env.G.Engine, nil, nil, w)
		assert.Error(t, err)
		_, err = NewQwen25VLVisionEncoder(env.G.Driver, env.G.Engine, nil, cfg, nil)
		assert.Error(t, err)
	})
}

func TestQwen25VLVisionEncoder_gpuCtx(t *testing.T) {
	env := newCPUEnv(t)
	enc, _ := newTinyQwenEncoder(t, env)
	ctx := enc.gpuCtx()
	assert.Equal(t, env.G.Driver, ctx.Driver)
	assert.Equal(t, env.Stream, ctx.Stream)
	assert.Nil(t, ctx.BufferPool)
}

func TestQwen25VLVisionEncoder_Forward(t *testing.T) {
	t.Run("matches the transformers reference", func(t *testing.T) {
		ref := loadVisionEncoderReference(t)
		c := ref.Config
		env := newCPUEnv(t)
		driver := env.G.Driver

		cfg := &Qwen25VLVisionConfig{
			EmbeddingDim: c.Hidden, Depth: c.Depth, NumHeads: c.Heads, InterDim: c.Inter,
			PatchSize: c.Patch, OutHiddenDim: c.OutHidden, NormEps: 1e-6, WAPattern: 2, WindowSize: c.Window,
		}
		full := cfg.FullAttentionLayers()
		require.Equal(t, 1, len(c.FullAttnIndexes))
		for i, isFull := range full {
			require.Equal(t, i == c.FullAttnIndexes[0], isFull, "FullAttentionLayers()[%d]", i)
		}

		src := &mockTensorProvider{tensors: ref.Weights}
		mapping, err := Qwen25VLVisionMMProjMapping(src, cfg)
		require.NoError(t, err)
		provider, err := mmproj.NewProvider(src, mapping)
		require.NoError(t, err)
		weights, err := LoadQwen25VLVisionWeights(driver, env.G.Engine, cfg, provider)
		require.NoError(t, err)
		require.Equal(t, c.InCh*c.TPS*c.Patch*c.Patch, weights.PatchDim)

		gridT, gridH, gridW := ref.Grid[0], ref.Grid[1], ref.Grid[2]
		mergeUnit := c.Merge * c.Merge
		numPatches := gridT * gridH * gridW
		require.Equal(t, numPatches*weights.PatchDim, len(ref.Patches))

		win, err := ComputeVisionWindowIndex(gridT, gridH, gridW, c.Merge, c.Window, c.Patch)
		require.NoError(t, err)
		pos, err := ComputeVisionPatchPositions(gridT, gridH, gridW, c.Merge)
		require.NoError(t, err)
		reorderedPatches, err := ReorderPatchRowsByWindow(ref.Patches, weights.PatchDim, win.Index, mergeUnit)
		require.NoError(t, err)
		reorderedHPos, err := ReorderByWindowGroups(pos.HPos, win.Index, mergeUnit)
		require.NoError(t, err)
		reorderedWPos, err := ReorderByWindowGroups(pos.WPos, win.Index, mergeUnit)
		require.NoError(t, err)

		encoder, err := NewQwen25VLVisionEncoder(driver, env.G.Engine, nil, cfg, weights)
		require.NoError(t, err)
		out, err := encoder.Forward(VisionForwardInput{
			Patches: reorderedPatches, HPos: reorderedHPos, WPos: reorderedWPos, NumPatches: numPatches,
			CuSeqlens: []int32{0, int32(numPatches)}, CuWindowSeqlens: win.CuWindowSeqlens,
			ReverseIndex: win.ReverseIndex, MergeUnit: mergeUnit,
		})
		require.NoError(t, err)

		numMerged := numPatches / mergeUnit
		require.Equal(t, []int{numMerged, cfg.OutHiddenDim}, ref.ExpectedShape)
		got := downloadF32(t, driver, out, numMerged*cfg.OutHiddenDim)
		require.Len(t, got, len(ref.ExpectedMerged))
		assert.Greater(t, cosineSimilarity(got, ref.ExpectedMerged), 0.999, "cosine similarity vs transformers reference")
		for i := range got {
			assert.InDelta(t, ref.ExpectedMerged[i], got[i], 5e-3, "element %d", i)
		}
	})

	t.Run("synthetic tower produces finite distinct tokens", func(t *testing.T) {
		env := newCPUEnv(t)
		enc, w := newTinyQwenEncoder(t, env)
		in := tinyQwenInput(t, enc.Config, w.PatchDim)
		out, err := enc.Forward(in)
		require.NoError(t, err)
		got := downloadF32(t, env.G.Driver, out, 4*enc.Config.OutHiddenDim)
		requireFinite(t, got)
		d := enc.Config.OutHiddenDim
		assert.NotEqual(t, got[:d], got[d:2*d], "merged tokens must differ")
	})

	t.Run("deterministic", func(t *testing.T) {
		env := newCPUEnv(t)
		enc, w := newTinyQwenEncoder(t, env)
		in := tinyQwenInput(t, enc.Config, w.PatchDim)
		a, err := enc.Forward(in)
		require.NoError(t, err)
		b, err := enc.Forward(in)
		require.NoError(t, err)
		n := 4 * enc.Config.OutHiddenDim
		assert.Equal(t, downloadF32(t, env.G.Driver, a, n), downloadF32(t, env.G.Driver, b, n))
	})

	t.Run("input validation", func(t *testing.T) {
		env := newCPUEnv(t)
		enc, w := newTinyQwenEncoder(t, env)
		good := tinyQwenInput(t, enc.Config, w.PatchDim)

		cases := map[string]func(in *VisionForwardInput){
			"empty patches":        func(in *VisionForwardInput) { in.Patches = nil },
			"zero patches":         func(in *VisionForwardInput) { in.NumPatches = 0 },
			"patch length":         func(in *VisionForwardInput) { in.Patches = in.Patches[:len(in.Patches)-1] },
			"hpos length":          func(in *VisionForwardInput) { in.HPos = in.HPos[:3] },
			"wpos length":          func(in *VisionForwardInput) { in.WPos = in.WPos[:3] },
			"merge unit zero":      func(in *VisionForwardInput) { in.MergeUnit = 0 },
			"merge unit not a div": func(in *VisionForwardInput) { in.MergeUnit = 3 },
		}
		for name, mutate := range cases {
			t.Run(name, func(t *testing.T) {
				in := good
				mutate(&in)
				out, err := enc.Forward(in)
				assert.Nil(t, out)
				assert.Error(t, err)
			})
		}
		t.Run("empty window boundaries", func(t *testing.T) {
			in := good
			in.CuWindowSeqlens = nil
			_, err := enc.Forward(in)
			require.Error(t, err)
			assert.ErrorContains(t, err, "CuWindowSeqlens")
		})
		t.Run("empty reverse index", func(t *testing.T) {
			in := good
			in.ReverseIndex = nil
			_, err := enc.Forward(in)
			require.Error(t, err)
			assert.ErrorContains(t, err, "reverse index")
		})
	})

	t.Run("real olmOCR-2 weights on a real image", func(t *testing.T) {
		requireE2E(t)
		const jpegPath = "../../../.cache/test_mountain.jpg"
		img, err := mediaimage.LoadImage(jpegPath)
		if err != nil {
			t.Skipf("test image not available: %v", err)
		}
		_, cfg, provider := openOlmocrMMProjMapped(t)
		driver, engine, err := realAutoDriverAndEngine(t)
		if err != nil {
			t.Skipf("no GPU backend: %v", err)
		}
		weights, err := LoadQwen25VLVisionWeights(driver, engine, cfg, provider)
		require.NoError(t, err)

		patched, err := mediaimage.PreprocessQwen2VL(img, mediaimage.DefaultQwen2VLPreprocessConfig())
		require.NoError(t, err)
		mergeSize := 2
		require.Equal(t, mergeSize, patched.MergeSize)
		mergeUnit := mergeSize * mergeSize

		win, err := ComputeVisionWindowIndex(patched.GridT, patched.GridH, patched.GridW, mergeSize, cfg.WindowSize, cfg.PatchSize)
		require.NoError(t, err)
		pos, err := ComputeVisionPatchPositions(patched.GridT, patched.GridH, patched.GridW, mergeSize)
		require.NoError(t, err)
		ragged := false
		for i := 1; i < len(win.CuWindowSeqlens); i++ {
			if (win.CuWindowSeqlens[i] - win.CuWindowSeqlens[i-1]) != (win.CuWindowSeqlens[1] - win.CuWindowSeqlens[0]) {
				ragged = true
				break
			}
		}
		assert.True(t, ragged, "expected at least one irregular window on a real page grid")

		reorderedPatches, err := ReorderPatchRowsByWindow(patched.Patches, weights.PatchDim, win.Index, mergeUnit)
		require.NoError(t, err)
		reorderedHPos, err := ReorderByWindowGroups(pos.HPos, win.Index, mergeUnit)
		require.NoError(t, err)
		reorderedWPos, err := ReorderByWindowGroups(pos.WPos, win.Index, mergeUnit)
		require.NoError(t, err)

		encoder, err := NewQwen25VLVisionEncoder(driver, engine, nil, cfg, weights)
		require.NoError(t, err)
		out, err := encoder.Forward(VisionForwardInput{
			Patches: reorderedPatches, HPos: reorderedHPos, WPos: reorderedWPos,
			NumPatches: patched.NumPatches(), CuSeqlens: []int32{0, int32(patched.NumPatches())},
			CuWindowSeqlens: win.CuWindowSeqlens, ReverseIndex: win.ReverseIndex, MergeUnit: mergeUnit,
		})
		require.NoError(t, err)

		numMerged := patched.NumTokens()
		got := downloadF32(t, driver, out, numMerged*cfg.OutHiddenDim)
		var sumAbs, maxAbs float64
		nanOrInf := 0
		for _, v := range got {
			f := float64(v)
			if math.IsNaN(f) || math.IsInf(f, 0) {
				nanOrInf++
				continue
			}
			a := math.Abs(f)
			sumAbs += a
			if a > maxAbs {
				maxAbs = a
			}
		}
		assert.Zero(t, nanOrInf, "no NaN/Inf values in the real-weight output")
		assert.Greater(t, sumAbs/float64(len(got)), 1e-4, "output should not be near-zero/degenerate")
		assert.Less(t, maxAbs, 1e4, "output should not have blown up")

		firstRow := got[0:cfg.OutHiddenDim]
		allSame := true
		for tok := 1; tok < numMerged && allSame; tok++ {
			row := got[tok*cfg.OutHiddenDim : (tok+1)*cfg.OutHiddenDim]
			for i := range row {
				if row[i] != firstRow[i] {
					allSame = false
					break
				}
			}
		}
		assert.False(t, allSame, "merged tokens must not all be identical")
	})
}

func TestQwen25VLVisionEncoder_Encode(t *testing.T) {
	env := newCPUEnv(t)
	enc, w := newTinyQwenEncoder(t, env)
	img := &mediaimage.PatchedImage{Patches: detVals(16*w.PatchDim, 77), PatchDim: w.PatchDim, GridT: 1, GridH: 4, GridW: 4, MergeSize: 2}
	t.Run("puts the patches into window order for the tower", func(t *testing.T) {
		out, err := enc.Encode(img)
		require.NoError(t, err)
		defer env.G.Driver.Free(out)
		want, err := enc.Forward(tinyQwenInput(t, enc.Config, w.PatchDim))
		require.NoError(t, err)
		defer env.G.Driver.Free(want)
		n := 4 * enc.Config.OutHiddenDim
		assert.Equal(t, downloadF32(t, env.G.Driver, want, n), downloadF32(t, env.G.Driver, out, n))
	})
	t.Run("an image without patches is an error", func(t *testing.T) {
		_, err := enc.Encode(&mediaimage.PatchedImage{PatchDim: w.PatchDim, MergeSize: 2})
		assert.Error(t, err)
	})
	t.Run("fewer patches than the grid has is an error", func(t *testing.T) {
		short := *img
		short.Patches = img.Patches[:w.PatchDim]
		_, err := enc.Encode(&short)
		assert.Error(t, err)
	})
}
