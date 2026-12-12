package vlm

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats/mmproj"
)

func requireQwen25VLMMProj(t *testing.T) (*mmproj.File, *Qwen25VLVisionConfig, *mmproj.Provider) {
	t.Helper()
	return openOlmocrMMProjMapped(t)
}

func TestQwen25VLVisionMMProjMapping(t *testing.T) {
	t.Run("requires source and config", func(t *testing.T) {
		_, err := Qwen25VLVisionMMProjMapping(nil, tinyQwenCfg())
		require.Error(t, err)
		assert.ErrorContains(t, err, "both required")

		path, _ := syntheticQwenMMProj(t, 2, nil)
		_, err = Qwen25VLVisionMMProjMapping(openGGUFReader(t, path), nil)
		assert.Error(t, err)
	})
	t.Run("temporal patch size two maps both patch slices", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, nil)
		m, err := Qwen25VLVisionMMProjMapping(openGGUFReader(t, path), tinyQwenCfg())
		require.NoError(t, err)
		assert.Equal(t, "qwen2.5vl_merger", m.Name)
		assert.Equal(t, tinyQwenCfg().Depth, m.Blocks)
		assert.Equal(t, []string{"v.patch_embd.weight", "v.patch_embd.weight.1"}, m.Global[0].Stored)
		assert.NotNil(t, m.Global[0].Transform)
		assert.Len(t, m.Global, 6)
		assert.Len(t, m.Block, 12)
	})
	t.Run("temporal patch size one maps a single slice", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 1, nil)
		m, err := Qwen25VLVisionMMProjMapping(openGGUFReader(t, path), tinyQwenCfg())
		require.NoError(t, err)
		assert.Equal(t, []string{"v.patch_embd.weight"}, m.Global[0].Stored)
	})
	t.Run("provider fuses qkv and renames the rest", func(t *testing.T) {
		path, raw := syntheticQwenMMProj(t, 2, nil)
		f, err := mmproj.Open(path)
		require.NoError(t, err)
		defer f.Close()
		cfg := tinyQwenCfg()
		m, err := Qwen25VLVisionMMProjMapping(f.Reader(), cfg)
		require.NoError(t, err)
		provider, err := f.Provider(m)
		require.NoError(t, err)

		for l := 0; l < cfg.Depth; l++ {
			for _, suffix := range []string{"weight", "bias"} {
				fused, err := provider.GetTensorFloat32(fmt.Sprintf("visual.blocks.%d.attn.qkv.%s", l, suffix))
				require.NoError(t, err)
				third := len(fused) / 3
				for i, part := range []string{"attn_q", "attn_k", "attn_v"} {
					assert.Equalf(t, raw[fmt.Sprintf("v.blk.%d.%s.%s", l, part, suffix)], fused[i*third:(i+1)*third], "layer %d %s %s", l, suffix, part)
				}
			}
			got, err := provider.GetTensorFloat32(fmt.Sprintf("visual.blocks.%d.norm1.weight", l))
			require.NoError(t, err)
			assert.Equal(t, raw[fmt.Sprintf("v.blk.%d.ln1.weight", l)], got)
		}
		merger, err := provider.GetTensorFloat32("visual.merger.mlp.2.bias")
		require.NoError(t, err)
		assert.Equal(t, raw["mm.2.bias"], merger)
	})
	t.Run("real mapping matches the olmOCR-2 GGUF", func(t *testing.T) {
		f, cfg, provider := requireQwen25VLMMProj(t)
		raw := f.Reader()

		renames := map[string]string{
			"visual.merger.ln_q.weight":  "v.post_ln.weight",
			"visual.merger.mlp.0.weight": "mm.0.weight",
			"visual.merger.mlp.0.bias":   "mm.0.bias",
			"visual.merger.mlp.2.weight": "mm.2.weight",
			"visual.merger.mlp.2.bias":   "mm.2.bias",
		}
		for _, l := range []int{0, cfg.Depth - 1} {
			for canonical, stored := range map[string]string{
				"visual.blocks.%d.norm1.weight":         "v.blk.%d.ln1.weight",
				"visual.blocks.%d.norm2.weight":         "v.blk.%d.ln2.weight",
				"visual.blocks.%d.attn.proj.weight":     "v.blk.%d.attn_out.weight",
				"visual.blocks.%d.attn.proj.bias":       "v.blk.%d.attn_out.bias",
				"visual.blocks.%d.mlp.gate_proj.weight": "v.blk.%d.ffn_gate.weight",
				"visual.blocks.%d.mlp.gate_proj.bias":   "v.blk.%d.ffn_gate.bias",
				"visual.blocks.%d.mlp.up_proj.weight":   "v.blk.%d.ffn_up.weight",
				"visual.blocks.%d.mlp.up_proj.bias":     "v.blk.%d.ffn_up.bias",
				"visual.blocks.%d.mlp.down_proj.weight": "v.blk.%d.ffn_down.weight",
				"visual.blocks.%d.mlp.down_proj.bias":   "v.blk.%d.ffn_down.bias",
			} {
				renames[fmt.Sprintf(canonical, l)] = fmt.Sprintf(stored, l)
			}
		}
		for canonical, stored := range renames {
			got, err := provider.GetTensorFloat32(canonical)
			require.NoErrorf(t, err, "canonical %s", canonical)
			want, err := raw.GetTensorFloat32(stored)
			require.NoErrorf(t, err, "stored %s", stored)
			require.Equalf(t, want, got, "%s should be a plain rename of %s", canonical, stored)
		}

		for _, l := range []int{0, cfg.Depth - 1} {
			for _, suffix := range []string{"weight", "bias"} {
				fused, err := provider.GetTensorFloat32(fmt.Sprintf("visual.blocks.%d.attn.qkv.%s", l, suffix))
				require.NoError(t, err)
				require.Zero(t, len(fused)%3, "fused qkv must divide into three")
				third := len(fused) / 3
				for i, part := range []string{"attn_q", "attn_k", "attn_v"} {
					want, err := raw.GetTensorFloat32(fmt.Sprintf("v.blk.%d.%s.%s", l, part, suffix))
					require.NoError(t, err)
					assert.Equalf(t, want, fused[i*third:(i+1)*third], "layer %d %s: third %d of the fused qkv must be %s", l, suffix, i, part)
				}
			}
		}

		got, err := provider.GetTensorFloat32("visual.patch_embed.proj.weight")
		require.NoError(t, err)
		slice0, err := raw.GetTensorFloat32("v.patch_embd.weight")
		require.NoError(t, err)
		slices := [][]float32{slice0}
		if _, ok := f.TensorDims("v.patch_embd.weight.1"); ok {
			s1, err := raw.GetTensorFloat32("v.patch_embd.weight.1")
			require.NoError(t, err)
			slices = append(slices, s1)
		}
		require.Len(t, slices, 2, "this checkpoint is expected to have temporal_patch_size=2")

		const inChannels = 3
		patchArea := cfg.PatchSize * cfg.PatchSize
		temporal := len(slices)
		patchDim := inChannels * temporal * patchArea
		require.Equal(t, cfg.EmbeddingDim*patchDim, len(got))
		for _, o := range []int{0, 1, cfg.EmbeddingDim - 1} {
			for c := 0; c < inChannels; c++ {
				for tt := 0; tt < temporal; tt++ {
					for _, k := range []int{0, patchArea - 1} {
						want := slices[tt][(o*inChannels+c)*patchArea+k]
						gotV := got[o*patchDim+(c*temporal+tt)*patchArea+k]
						assert.Equalf(t, want, gotV, "patch embed out=%d channel=%d temporal=%d k=%d", o, c, tt, k)
					}
				}
			}
		}
	})
	t.Run("real provider covers everything the loader asks for", func(t *testing.T) {
		_, cfg, provider := requireQwen25VLMMProj(t)
		required := []string{
			"visual.patch_embed.proj.weight",
			"visual.merger.ln_q.weight",
			"visual.merger.mlp.0.weight", "visual.merger.mlp.0.bias",
			"visual.merger.mlp.2.weight", "visual.merger.mlp.2.bias",
		}
		for l := 0; l < cfg.Depth; l++ {
			for _, suffix := range []string{
				"attn.qkv.weight", "attn.qkv.bias", "norm1.weight", "norm2.weight",
				"attn.proj.weight", "attn.proj.bias", "mlp.gate_proj.weight", "mlp.gate_proj.bias",
				"mlp.up_proj.weight", "mlp.up_proj.bias", "mlp.down_proj.weight", "mlp.down_proj.bias",
			} {
				required = append(required, fmt.Sprintf("visual.blocks.%d.%s", l, suffix))
			}
		}
		for _, name := range required {
			assert.Truef(t, provider.HasTensor(name), "mapping must provide %s", name)
		}
	})
}

func Test_qwen25VLPatchEmbedTransform(t *testing.T) {
	const embed, patch = 2, 2 // patch area 4, per-slice size 2*3*4 = 24
	fn := qwen25VLPatchEmbedTransform(embed, patch)
	slice := func(offset float32) []float32 {
		s := make([]float32, embed*3*4)
		for i := range s {
			s[i] = offset + float32(i)
		}
		return s
	}

	t.Run("single temporal slice is returned unchanged", func(t *testing.T) {
		s := slice(0)
		out, err := fn([][]float32{s}, nil)
		require.NoError(t, err)
		assert.Equal(t, s, out)
	})
	t.Run("two slices interleave per channel", func(t *testing.T) {
		s0, s1 := slice(0), slice(1000)
		out, err := fn([][]float32{s0, s1}, nil)
		require.NoError(t, err)
		patchDim := 3 * 2 * 4
		require.Len(t, out, embed*patchDim)
		for o := 0; o < embed; o++ {
			for c := 0; c < 3; c++ {
				for k := 0; k < 4; k++ {
					src := (o*3+c)*4 + k
					assert.Equal(t, s0[src], out[o*patchDim+(c*2+0)*4+k], "o=%d c=%d t=0 k=%d", o, c, k)
					assert.Equal(t, s1[src], out[o*patchDim+(c*2+1)*4+k], "o=%d c=%d t=1 k=%d", o, c, k)
				}
			}
		}
	})
	t.Run("no sources", func(t *testing.T) {
		_, err := fn(nil, nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "no source tensors")
	})
	t.Run("slice of the wrong size", func(t *testing.T) {
		_, err := fn([][]float32{make([]float32, 5)}, nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "expected")
	})
	t.Run("invalid dimensions", func(t *testing.T) {
		_, err := qwen25VLPatchEmbedTransform(0, 14)([][]float32{{1}}, nil)
		assert.Error(t, err)
		_, err = qwen25VLPatchEmbedTransform(4, 0)([][]float32{{1}}, nil)
		assert.Error(t, err)
	})
}

func TestOpenQwen25VLMMProj(t *testing.T) {
	t.Run("missing file", func(t *testing.T) {
		f, cfg, p, err := OpenQwen25VLMMProj(filepath.Join(t.TempDir(), "none.gguf"))
		assert.Nil(t, f)
		assert.Nil(t, cfg)
		assert.Nil(t, p)
		assert.Error(t, err)
	})
	t.Run("synthetic mmproj opens with config and provider", func(t *testing.T) {
		path, raw := syntheticQwenMMProj(t, 2, nil)
		f, cfg, p, err := OpenQwen25VLMMProj(path)
		require.NoError(t, err)
		defer f.Close()
		assert.Equal(t, tinyQwenCfg().Depth, cfg.Depth)
		require.True(t, p.HasTensor("visual.patch_embed.proj.weight"))
		got, err := p.GetTensorFloat32("visual.merger.ln_q.weight")
		require.NoError(t, err)
		assert.Equal(t, raw["v.post_ln.weight"], got)
	})
	t.Run("non qwen mmproj is rejected", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, func(m map[string]any) { m["clip.projector_type"] = "idefics3" })
		f, _, _, err := OpenQwen25VLMMProj(path)
		assert.Nil(t, f)
		assert.Error(t, err)
	})
	t.Run("file that is not an mmproj", func(t *testing.T) {
		path := createSyntheticVLMLLM(t)
		_, _, _, err := OpenQwen25VLMMProj(path)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not an mmproj")
	})
	t.Run("missing tensors fail provider construction", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "partial.gguf")
		meta := map[string]any{
			"general.architecture": "clip", "general.alignment": uint64(32),
			"clip.projector_type": "qwen2.5vl_merger", "clip.use_silu": true, "clip.has_vision_encoder": true,
			"clip.vision.embedding_length": uint32(16), "clip.vision.block_count": uint32(2),
			"clip.vision.attention.head_count": uint32(2), "clip.vision.feed_forward_length": uint32(12),
			"clip.vision.patch_size": uint32(2), "clip.vision.projection_dim": uint32(10),
			"clip.vision.n_wa_pattern": uint32(2),
		}
		require.NoError(t, os.WriteFile(path, createTestGGUF(t, meta, []testTensorInfo{f32TensorInfo("v.patch_embd.weight", 4)}), 0o644))
		f, _, _, err := OpenQwen25VLMMProj(path)
		assert.Nil(t, f)
		assert.Error(t, err)
	})
	t.Run("real olmOCR-2 mmproj", func(t *testing.T) {
		f, cfg, p := requireQwen25VLMMProj(t)
		assert.Equal(t, 32, cfg.Depth)
		assert.True(t, p.HasTensor("visual.patch_embed.proj.weight"))
		assert.NotNil(t, f)
	})
}
