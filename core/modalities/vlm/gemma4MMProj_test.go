package vlm

import (
	"math"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/model"
)

// GEMMA_4_MM_PROJ_PATH is the BF16 vision/audio companion checkpoint from
// ggml-org/gemma-4-E4B-it-GGUF. BF16 deliberately, not Q8_0: it stores the
// same bf16 values the safetensors checkpoint does, which makes a bit-exact
// comparison possible (a quantized mmproj would force a tolerance that
// cannot tell a wrong mapping from quantizer rounding).
const GEMMA_4_MM_PROJ_PATH = "../../../.cache/mmproj-gemma-4-E4B-it-BF16.gguf"

func requireGemma4MMProj(t *testing.T) *mmproj.File {
	t.Helper()
	if _, err := os.Stat(GEMMA_4_MM_PROJ_PATH); err != nil {
		t.Skipf("Gemma 4 mmproj not present at %s: %v", GEMMA_4_MM_PROJ_PATH, err)
	}
	f, err := mmproj.Open(GEMMA_4_MM_PROJ_PATH)
	require.NoError(t, err)
	t.Cleanup(func() { _ = f.Close() })
	return f
}

func Test_gemma4VisionBlockRules(t *testing.T) {
	rules := gemma4VisionBlockRules()

	t.Run("required rules cover every block weight", func(t *testing.T) {
		var required int
		for _, r := range rules {
			if !r.Optional {
				required++
			}
		}
		assert.Equal(t, 13, required)
		assert.Len(t, rules, 13+7*4, "13 weights plus 4 calibration scalars for each of the 7 clipped linears")
	})
	t.Run("every rule is block parameterised", func(t *testing.T) {
		for _, r := range rules {
			assert.Contains(t, r.Canonical, "%d", r.Canonical)
			require.Len(t, r.Stored, 1, r.Canonical)
			assert.Contains(t, r.Stored[0], "%d", r.Canonical)
		}
	})
	t.Run("only calibration scalars are optional", func(t *testing.T) {
		for _, r := range rules {
			isScalar := strings.HasSuffix(r.Canonical, ".input_min") || strings.HasSuffix(r.Canonical, ".input_max") ||
				strings.HasSuffix(r.Canonical, ".output_min") || strings.HasSuffix(r.Canonical, ".output_max")
			assert.Equal(t, isScalar, r.Optional, r.Canonical)
		}
	})
	t.Run("synthetic mmproj builds a provider covering block zero only", func(t *testing.T) {
		_, f := syntheticGemma4MMProj(t, 64, false, nil)
		p, err := f.Provider(Gemma4VisionMMProjMapping)
		require.NoError(t, err)
		assert.True(t, p.HasTensor("model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight"))
		assert.False(t, p.HasTensor("model.vision_tower.encoder.layers.1.self_attn.q_proj.linear.weight"))
		assert.True(t, p.HasTensor("model.embed_vision.embedding_projection.weight"))
		assert.False(t, p.HasTensor("model.vision_tower.std_bias"), "optional tensors that are absent stay absent")
	})
	t.Run("mapping matches the safetensors checkpoint bit-exactly", func(t *testing.T) {
		ref := requireGemma4VisionCheckpoint(t)
		f := requireGemma4MMProj(t)
		provider, err := f.Provider(Gemma4VisionMMProjMapping)
		require.NoError(t, err, "building the provider validates every mapped name exists")
		names := provider.TensorNames()
		require.NotEmpty(t, names)

		var compared int
		for _, name := range names {
			got, errG := provider.GetTensorFloat32(name)
			require.NoError(t, errG, "mmproj read of %s", name)
			want, errW := ref.GetTensorFloat32(name)
			if errW != nil || len(want) == 0 {
				continue
			}
			require.Equalf(t, len(want), len(got), "%s: element count", name)
			var maxDiff float64
			var at int
			for i := range want {
				if d := math.Abs(float64(want[i]) - float64(got[i])); d > maxDiff {
					maxDiff, at = d, i
				}
			}
			require.Zerof(t, maxDiff, "%s: differs at element %d (want %g, got %g)", name, at, want[at], got[at])
			compared++
		}
		assert.GreaterOrEqual(t, compared, 16*13+3, "mapping should cover every block's weights")
	})
	t.Run("patch embedding needs its transform", func(t *testing.T) {
		ref := requireGemma4VisionCheckpoint(t)
		f := requireGemma4MMProj(t)
		const canonical = "model.vision_tower.patch_embedder.input_proj.weight"
		want, err := ref.GetTensorFloat32(canonical)
		require.NoError(t, err)
		raw, err := f.Reader().GetTensorFloat32("v.patch_embd.weight")
		require.NoError(t, err)
		require.Equal(t, len(want), len(raw), "same element count, different order")
		assert.NotEqual(t, want, raw, "a plain rename must NOT match")

		provider, err := f.Provider(Gemma4VisionMMProjMapping)
		require.NoError(t, err)
		got, err := provider.GetTensorFloat32(canonical)
		require.NoError(t, err)
		assert.Equal(t, want, got, "the transformed patch embedding must be bit-exact")
	})
	t.Run("provider rejects a mapping naming missing tensors", func(t *testing.T) {
		f := requireGemma4MMProj(t)
		_, err := f.Provider(mmproj.Mapping{
			Name:   "broken",
			Global: []mmproj.Rule{{Canonical: "some.canonical.name", Stored: []string{"v.does_not_exist"}}},
			Blocks: 1,
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "v.does_not_exist")
		assert.Contains(t, err.Error(), "some.canonical.name")

		p, err := f.Provider(mmproj.Mapping{
			Name:   "optional",
			Global: []mmproj.Rule{{Canonical: "some.canonical.name", Stored: []string{"v.does_not_exist"}, Optional: true}},
			Blocks: 1,
		})
		require.NoError(t, err)
		assert.False(t, p.HasTensor("some.canonical.name"))
	})
	t.Run("mmproj tower encodes identically to the safetensors tower", func(t *testing.T) {
		ref := requireGemma4VisionCheckpoint(t)
		f := requireGemma4MMProj(t)
		const imgPath = "../../../.cache/test_mountain.jpg"
		if _, err := os.Stat(imgPath); err != nil {
			t.Skipf("test image not present at %s: %v", imgPath, err)
		}
		env := newCPUEnv(t)
		img, err := mediaimage.LoadImage(imgPath)
		require.NoError(t, err)

		encode := func(provider core.TensorFloat32Provider, spec *VisionEncoderSpec) []float32 {
			t.Helper()
			spec.MaxSoftTokens = 70
			adapter, err := NewGemma4MultimodalAdapterWithSpec(env.G.Driver, env.G.Engine, env.Stream, provider, spec)
			require.NoError(t, err)
			defer adapter.Close()
			ctx := backend.DriverContext{Driver: env.G.Driver, Stream: env.Stream}
			res, err := adapter.EncodeVision(ctx, *img)
			require.NoError(t, err)
			dProj, err := adapter.ProjectToLLM(ctx, res.TokensPtr, res.NumTokens, "vision")
			require.NoError(t, err)
			defer env.G.Driver.Free(dProj)
			return downloadF32(t, env.G.Driver, dProj, res.NumTokens*spec.LLMHiddenDim)
		}

		pv := model.PresetGemma4E4B().Vision
		fromSafetensors := encode(ref, &VisionEncoderSpec{
			HiddenDim: pv.VisionDim, NumLayers: pv.NumVisionLayers, NumHeads: pv.NumHeads,
			HeadDim: pv.HeadDim, IntermediateSize: pv.IntermediateSize, PatchSize: pv.PatchSize,
			PoolingKernelSize: pv.PoolingKernelSize, RMSNormEps: pv.RMSNormEps, RopeTheta: pv.RopeTheta,
			LLMHiddenDim: pv.LLMHiddenDim, PositionEmbeddingSize: pv.PositionEmbeddingSize,
		})
		mmProvider, err := f.Provider(Gemma4VisionMMProjMapping)
		require.NoError(t, err)
		mmSpec, err := Gemma4VisionSpecFromMMProj(f)
		require.NoError(t, err)
		fromMMProj := encode(mmProvider, mmSpec)

		require.Equal(t, len(fromSafetensors), len(fromMMProj))
		require.NotEmpty(t, fromSafetensors)
		var maxDiff float64
		for i := range fromSafetensors {
			if d := math.Abs(float64(fromSafetensors[i]) - float64(fromMMProj[i])); d > maxDiff {
				maxDiff = d
			}
		}
		assert.Zero(t, maxDiff, "projected embeddings must be bit-identical")
	})
}

func TestGemma4VisionSpecFromMMProj(t *testing.T) {
	t.Run("nil file", func(t *testing.T) {
		spec, err := Gemma4VisionSpecFromMMProj(nil)
		assert.Nil(t, spec)
		assert.ErrorContains(t, err, "nil file")
	})
	t.Run("synthetic file maps config and preset defaults", func(t *testing.T) {
		_, f := syntheticGemma4MMProj(t, 64, false, nil)
		spec, err := Gemma4VisionSpecFromMMProj(f)
		require.NoError(t, err)
		assert.Equal(t, 8, spec.HiddenDim)
		assert.Equal(t, 1, spec.NumLayers)
		assert.Equal(t, 2, spec.NumHeads)
		assert.Equal(t, 4, spec.HeadDim)
		assert.Equal(t, 16, spec.IntermediateSize)
		assert.Equal(t, 2, spec.PatchSize)
		assert.Equal(t, 64, spec.LLMHiddenDim)
		assert.Equal(t, 16, spec.PositionEmbeddingSize, "read off v.position_embd.weight shape")
		preset := model.PresetGemma4E4B().Vision
		assert.Equal(t, preset.PoolingKernelSize, spec.PoolingKernelSize)
		assert.Equal(t, preset.RopeTheta, spec.RopeTheta)
		assert.Equal(t, preset.MaxSoftTokens, spec.MaxSoftTokens)
		assert.InDelta(t, 1e-6, spec.RMSNormEps, 1e-12)
	})
	t.Run("missing epsilon falls back to the preset", func(t *testing.T) {
		_, f := syntheticGemma4MMProj(t, 64, false, func(m map[string]any) {
			delete(m, "clip.vision.attention.layer_norm_epsilon")
		})
		spec, err := Gemma4VisionSpecFromMMProj(f)
		require.NoError(t, err)
		assert.Equal(t, model.PresetGemma4E4B().Vision.RMSNormEps, spec.RMSNormEps)
	})
	t.Run("wrong projector type", func(t *testing.T) {
		_, f := syntheticGemma4MMProj(t, 64, false, func(m map[string]any) {
			m["clip.vision.projector_type"] = "idefics3"
		})
		_, err := Gemma4VisionSpecFromMMProj(f)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not gemma4v")
	})
	t.Run("missing required fields", func(t *testing.T) {
		for _, key := range []string{"embedding_length", "block_count", "attention.head_count", "feed_forward_length", "patch_size", "projection_dim"} {
			key := key
			t.Run(key, func(t *testing.T) {
				_, f := syntheticGemma4MMProj(t, 64, false, func(m map[string]any) {
					delete(m, "clip.vision."+key)
				})
				_, err := Gemma4VisionSpecFromMMProj(f)
				require.Error(t, err)
				assert.ErrorContains(t, err, key)
			})
		}
	})
	t.Run("file without a vision tower", func(t *testing.T) {
		f := writeSyntheticMMProj(t, map[string]any{
			"general.architecture":        "clip",
			"general.alignment":           uint64(32),
			"clip.has_audio_encoder":      true,
			"clip.audio.projector_type":   "gemma4a",
			"clip.audio.embedding_length": uint32(8),
		}, []testTensorInfo{f32TensorInfo("a.blk.0.ln2.weight", 2)})
		_, err := Gemma4VisionSpecFromMMProj(f)
		require.Error(t, err)
		assert.ErrorContains(t, err, "no vision encoder")
	})
	t.Run("real config", func(t *testing.T) {
		f := requireGemma4MMProj(t)
		cfg := f.Config(mmproj.VISION)
		require.NotNil(t, cfg)
		assert.Equal(t, "gemma4v", cfg.ProjectorType)
		spec, err := Gemma4VisionSpecFromMMProj(f)
		require.NoError(t, err)
		assert.Equal(t, 768, spec.HiddenDim)
		assert.Equal(t, 16, spec.NumLayers)
		assert.Equal(t, 12, spec.NumHeads)
		assert.Equal(t, 64, spec.HeadDim)
		assert.Equal(t, 3072, spec.IntermediateSize)
		assert.Equal(t, 16, spec.PatchSize)
		assert.Equal(t, 2560, spec.LLMHiddenDim)
		assert.Equal(t, 10240, spec.PositionEmbeddingSize)
		assert.InDelta(t, 1e-6, spec.RMSNormEps, 1e-12)
		assert.Equal(t, 3, spec.PoolingKernelSize)
		assert.InDelta(t, 100.0, spec.RopeTheta, 1e-6)
		require.NotNil(t, f.Audio, "this mmproj also carries an audio tower")
		assert.Equal(t, "gemma4a", f.Audio.ProjectorType)
	})
	t.Run("text model gguf is not an mmproj", func(t *testing.T) {
		const textModel = "../../../.cache/gemma-4-E4B-it-Q4_K_M.gguf"
		if _, err := os.Stat(textModel); err != nil {
			t.Skipf("text-model GGUF not present at %s: %v", textModel, err)
		}
		_, err := mmproj.Open(textModel)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "not an mmproj")
	})
}

func TestGemma4VisionMMProjMappingFor(t *testing.T) {
	patchTransform := func(m mmproj.Mapping) func([][]float32, [][]uint64) ([]float32, error) {
		for _, r := range m.Global {
			if r.Canonical == "model.vision_tower.patch_embedder.input_proj.weight" {
				return r.Transform
			}
		}
		require.Fail(t, "mapping has no patch embedding rule")
		return nil
	}
	t.Run("patch transform follows hidden width and patch size", func(t *testing.T) {
		// E2B like geometry: hidden 4, patch 2 -> 4 * (3*2*2) stored elements
		src := make([]float32, 4*3*2*2)
		for i := range src {
			src[i] = float32(i)
		}
		out, err := patchTransform(Gemma4VisionMMProjMappingFor(4, 2))([][]float32{src}, nil)
		require.NoError(t, err)
		assert.Len(t, out, len(src))
	})
	t.Run("E4B default mapping rejects a differently sized tensor", func(t *testing.T) {
		_, err := patchTransform(Gemma4VisionMMProjMapping)([][]float32{make([]float32, 4*3*2*2)}, nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "TransposeInner")
	})
	t.Run("default mapping equals the 768/16 mapping", func(t *testing.T) {
		assert.Equal(t, len(Gemma4VisionMMProjMappingFor(768, 16).Block), len(Gemma4VisionMMProjMapping.Block))
	})
}
