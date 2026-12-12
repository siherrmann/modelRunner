package vlm

import (
	"math"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats/mmproj"
)

func Test_gemma4AudioBlockRules(t *testing.T) {
	rules := gemma4AudioBlockRules()

	t.Run("rule counts", func(t *testing.T) {
		var required, optional int
		for _, r := range rules {
			if r.Optional {
				optional++
			} else {
				required++
			}
		}
		assert.Equal(t, 22, required)
		assert.Equal(t, 10*4, optional, "4 calibration scalars for each of the 10 clipped linears")
	})
	t.Run("every rule is block parameterised", func(t *testing.T) {
		for _, r := range rules {
			assert.Contains(t, r.Canonical, "%d", r.Canonical)
			require.Len(t, r.Stored, 1, r.Canonical)
			assert.Contains(t, r.Stored[0], "%d", r.Canonical)
		}
	})
	t.Run("llama.cpp and HF swap the two conv norms", func(t *testing.T) {
		stored := map[string]string{}
		for _, r := range rules {
			stored[r.Canonical] = r.Stored[0]
		}
		const p = "model.audio_tower.layers.%d."
		assert.Equal(t, "a.blk.%d.conv_norm.weight", stored[p+"lconv1d.pre_layer_norm.weight"])
		assert.Equal(t, "a.blk.%d.norm_conv.weight", stored[p+"lconv1d.conv_norm.weight"])
	})
	t.Run("only per_dim_scale carries a transform", func(t *testing.T) {
		for _, r := range rules {
			assert.Equal(t, strings.HasSuffix(r.Canonical, "per_dim_scale"), r.Transform != nil, r.Canonical)
		}
	})
	t.Run("mapping is audio modality", func(t *testing.T) {
		assert.Equal(t, mmproj.AUDIO, Gemma4AudioMMProjMapping.Modality)
		assert.Equal(t, "gemma4a", Gemma4AudioMMProjMapping.Name)
		assert.Len(t, Gemma4AudioMMProjMapping.Block, len(rules))
	})
	t.Run("synthetic audio tower builds a one block provider", func(t *testing.T) {
		_, f := syntheticGemma4MMProj(t, 64, true, nil)
		assert.Equal(t, 1, f.BlockCount(mmproj.AUDIO))
		p, err := f.Provider(Gemma4AudioMMProjMapping)
		require.NoError(t, err)
		assert.True(t, p.HasTensor("model.audio_tower.layers.0.norm_out.weight"))
		assert.False(t, p.HasTensor("model.audio_tower.layers.1.norm_out.weight"))
	})
	t.Run("real mapping matches the safetensors checkpoint bit-exactly", func(t *testing.T) {
		ref := requireGemma4VisionCheckpoint(t)
		f := requireGemma4MMProj(t)
		provider, err := f.Provider(Gemma4AudioMMProjMapping)
		require.NoError(t, err, "building the provider validates every mapped name exists")
		names := provider.TensorNames()
		require.NotEmpty(t, names)

		var compared int
		for _, name := range names {
			if strings.HasSuffix(name, "per_dim_scale") {
				continue
			}
			got, errG := provider.GetTensorFloat32(name)
			require.NoErrorf(t, errG, "mmproj read of %s", name)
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
		assert.GreaterOrEqual(t, compared, 12*22+8-12, "mapping should cover every block")
	})
	t.Run("real mapping covers exactly the audio blocks", func(t *testing.T) {
		f := requireGemma4MMProj(t)
		assert.Equal(t, 12, f.BlockCount(mmproj.AUDIO))
		assert.Equal(t, 16, f.BlockCount(mmproj.VISION))
		p, err := f.Provider(Gemma4AudioMMProjMapping)
		require.NoError(t, err)
		assert.True(t, p.HasTensor("model.audio_tower.layers.11.norm_out.weight"), "last audio block must be mapped")
		assert.False(t, p.HasTensor("model.audio_tower.layers.12.norm_out.weight"), "there is no 13th audio block")
	})
}

func Test_inverseSoftplusTransform(t *testing.T) {
	fn := inverseSoftplusTransform()

	t.Run("rejects non positive values", func(t *testing.T) {
		_, err := fn([][]float32{{0.5, -1.0}}, nil)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "strictly positive")
	})
	t.Run("rejects zero", func(t *testing.T) {
		_, err := fn([][]float32{{0}}, nil)
		assert.Error(t, err)
	})
	t.Run("requires exactly one source", func(t *testing.T) {
		_, err := fn(nil, nil)
		assert.ErrorContains(t, err, "expected 1 source")
		_, err = fn([][]float32{{1}, {2}}, nil)
		assert.ErrorContains(t, err, "expected 1 source")
	})
	t.Run("inverse of ln2 is 0", func(t *testing.T) {
		out, err := fn([][]float32{{float32(math.Log(2))}}, nil)
		require.NoError(t, err)
		assert.InDelta(t, 0.0, out[0], 1e-6)
	})
	t.Run("round trips softplus", func(t *testing.T) {
		xs := []float64{-3, -0.5, 0, 0.7, 5, 20}
		src := make([]float32, len(xs))
		for i, x := range xs {
			src[i] = float32(math.Log1p(math.Exp(x)))
		}
		out, err := fn([][]float32{src}, nil)
		require.NoError(t, err)
		for i, x := range xs {
			assert.InDelta(t, x, out[i], 1e-3)
		}
	})
	t.Run("large values pass through unchanged", func(t *testing.T) {
		out, err := fn([][]float32{{31, 100}}, nil)
		require.NoError(t, err)
		assert.Equal(t, []float32{31, 100}, out)
	})
	t.Run("empty tensor", func(t *testing.T) {
		out, err := fn([][]float32{{}}, nil)
		require.NoError(t, err)
		assert.Empty(t, out)
	})
	t.Run("real per_dim_scale is softplus of the checkpoint", func(t *testing.T) {
		ref := requireGemma4VisionCheckpoint(t)
		f := requireGemma4MMProj(t)
		provider, err := f.Provider(Gemma4AudioMMProjMapping)
		require.NoError(t, err)

		const canonical = "model.audio_tower.layers.0.self_attn.per_dim_scale"
		want, err := ref.GetTensorFloat32(canonical)
		require.NoError(t, err)
		require.NotEmpty(t, want)
		stored, err := f.Reader().GetTensorFloat32("a.blk.0.per_dim_scale.weight")
		require.NoError(t, err)
		require.Len(t, stored, len(want))
		got, err := provider.GetTensorFloat32(canonical)
		require.NoError(t, err)
		require.Len(t, got, len(want))

		assert.NotEqual(t, want, stored, "a plain rename must not match; llama.cpp transforms this tensor")
		var fwdErr, invErr float64
		for i := range want {
			if d := math.Abs(math.Log(1+math.Exp(float64(want[i]))) - float64(stored[i])); d > fwdErr {
				fwdErr = d
			}
			if d := math.Abs(float64(want[i]) - float64(got[i])); d > invErr {
				invErr = d
			}
		}
		assert.Less(t, fwdErr, 1e-6, "softplus(checkpoint) should reproduce the stored tensor")
		assert.Less(t, invErr, 1e-2, "inverse softplus should recover the checkpoint value")
	})
}

func TestGemma4AudioSpecFromMMProj(t *testing.T) {
	t.Run("nil file", func(t *testing.T) {
		spec, err := Gemma4AudioSpecFromMMProj(nil)
		assert.Nil(t, spec)
		assert.ErrorContains(t, err, "nil file")
	})
	t.Run("file without audio tower", func(t *testing.T) {
		_, f := syntheticGemma4MMProj(t, 64, false, nil)
		_, err := Gemma4AudioSpecFromMMProj(f)
		require.Error(t, err)
		assert.ErrorContains(t, err, "no audio encoder")
	})
	t.Run("synthetic audio tower", func(t *testing.T) {
		_, f := syntheticGemma4MMProj(t, 64, true, nil)
		spec, err := Gemma4AudioSpecFromMMProj(f)
		require.NoError(t, err)
		assert.Equal(t, 8, spec.HiddenDim)
		assert.Equal(t, 1, spec.NumLayers)
		assert.Equal(t, 2, spec.NumHeads)
		assert.Equal(t, 4, spec.HeadDim)
		assert.Equal(t, 16, spec.IntermediateSize)
		assert.Equal(t, 16, spec.NumMelBins)
		assert.Equal(t, 5, spec.ConvKernelSize, "read off the depthwise conv kernel shape")
		assert.Equal(t, 12, spec.OutputDim, "read off the output projection bias length")
		assert.Equal(t, 64, spec.LLMHiddenDim)
		assert.InDelta(t, 1e-6, spec.RMSNormEps, 1e-12)
		assert.Equal(t, gemma4AudioChunkSize, spec.ChunkSize, "architecture constants fill what the GGUF does not record")
		assert.Equal(t, gemma4AudioContextLeft, spec.ContextLeft)
	})
	t.Run("wrong projector type", func(t *testing.T) {
		_, f := syntheticGemma4MMProj(t, 64, true, func(m map[string]any) {
			m["clip.audio.projector_type"] = "whisper"
		})
		_, err := Gemma4AudioSpecFromMMProj(f)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not gemma4a")
	})
	t.Run("missing required fields", func(t *testing.T) {
		for _, key := range []string{"embedding_length", "block_count", "attention.head_count", "feed_forward_length", "projection_dim", "num_mel_bins"} {
			key := key
			t.Run(key, func(t *testing.T) {
				_, f := syntheticGemma4MMProj(t, 64, true, func(m map[string]any) {
					delete(m, "clip.audio."+key)
				})
				_, err := Gemma4AudioSpecFromMMProj(f)
				require.Error(t, err)
			})
		}
	})
	t.Run("heads times head dim must equal the width", func(t *testing.T) {
		_, f := syntheticGemma4MMProj(t, 64, true, func(m map[string]any) {
			m["clip.audio.embedding_length"] = uint32(9)
		})
		_, err := Gemma4AudioSpecFromMMProj(f)
		require.Error(t, err)
		assert.ErrorContains(t, err, "!= embedding length")
	})
	t.Run("real audio tower", func(t *testing.T) {
		f := requireGemma4MMProj(t)
		spec, err := Gemma4AudioSpecFromMMProj(f)
		require.NoError(t, err)
		assert.Equal(t, 1024, spec.HiddenDim)
		assert.Equal(t, 12, spec.NumLayers)
		assert.Equal(t, 8, spec.NumHeads)
		assert.Equal(t, 128, spec.HeadDim)
		assert.Equal(t, 4096, spec.IntermediateSize)
		assert.Equal(t, 128, spec.NumMelBins)
		assert.Equal(t, 5, spec.ConvKernelSize)
		assert.Equal(t, 1536, spec.OutputDim)
		assert.Equal(t, 2560, spec.LLMHiddenDim)
		assert.InDelta(t, 1e-6, spec.RMSNormEps, 1e-12)
		assert.Equal(t, [2]int{128, 32}, spec.ConvChannels, "read off the two conv kernel shapes")
		assert.Equal(t, 12, spec.ChunkSize)
		assert.Equal(t, 13, spec.ContextLeft)
		assert.Equal(t, 0, spec.ContextRight)
		assert.Equal(t, float32(50), spec.LogitCap)
		assert.Equal(t, float32(0.5), spec.ResidualWeight)
		assert.True(t, spec.UseClippedLinears)
	})
}
