package vlm

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mropeReference is testdata/mrope_reference.json, produced by calling
// transformers' own Qwen2_5_VLModel.get_rope_index on each token sequence.
type mropeReference struct {
	Cases []struct {
		Name   string  `json:"name"`
		Tokens []int32 `json:"tokens"`
		Grids  [][]int `json:"grids"`
		T      []int32 `json:"t"`
		H      []int32 `json:"h"`
		W      []int32 `json:"w"`
		Delta  int32   `json:"delta"`
	} `json:"cases"`
}

func loadMRoPEReference(t *testing.T) *mropeReference {
	t.Helper()
	raw, err := os.ReadFile("testdata/mrope_reference.json")
	require.NoError(t, err)
	ref := &mropeReference{}
	require.NoError(t, json.Unmarshal(raw, ref))
	require.NotEmpty(t, ref.Cases)
	return ref
}

func TestDefaultQwen25VLMRoPEConfig(t *testing.T) {
	cfg := DefaultQwen25VLMRoPEConfig()
	assert.Equal(t, 2, cfg.SpatialMergeSize)
	assert.Equal(t, int32(151655), cfg.ImageTokenID)
	assert.Equal(t, int32(151656), cfg.VideoTokenID)
	assert.Equal(t, int32(151652), cfg.VisionStartTokenID)
}

func TestMRoPEPositions_NextDecodePosition(t *testing.T) {
	t.Run("continues from the highest prompt position", func(t *testing.T) {
		ref := loadMRoPEReference(t)
		cfg := DefaultQwen25VLMRoPEConfig()
		for _, c := range ref.Cases {
			grids := make([]MRoPEImageGrid, 0, len(c.Grids))
			for _, g := range c.Grids {
				grids = append(grids, MRoPEImageGrid{GridT: g[0], GridH: g[1], GridW: g[2]})
			}
			got, err := ComputeMRoPEPositions(c.Tokens, grids, cfg)
			require.NoError(t, err, c.Name)

			var maxPos int32
			for i := range c.Tokens {
				for _, v := range []int32{got.T[i], got.H[i], got.W[i]} {
					if v > maxPos {
						maxPos = v
					}
				}
			}
			assert.Equal(t, maxPos+1, got.NextDecodePosition(len(c.Tokens), 0), "%s: first decode position", c.Name)
			assert.Equal(t, maxPos+5, got.NextDecodePosition(len(c.Tokens), 4), "%s: fifth decode position", c.Name)
		}
	})
	t.Run("negative delta after an image", func(t *testing.T) {
		p := &MRoPEPositions{PositionDelta: -10}
		assert.Equal(t, int32(25), p.NextDecodePosition(30, 5))
	})
	t.Run("zero delta is the plain index", func(t *testing.T) {
		assert.Equal(t, int32(7), (&MRoPEPositions{}).NextDecodePosition(7, 0))
	})
}

func TestComputeMRoPEPositions(t *testing.T) {
	cfg := DefaultQwen25VLMRoPEConfig()
	pad := cfg.ImageTokenID

	t.Run("matches transformers reference", func(t *testing.T) {
		ref := loadMRoPEReference(t)
		for _, c := range ref.Cases {
			t.Run(c.Name, func(t *testing.T) {
				grids := make([]MRoPEImageGrid, 0, len(c.Grids))
				for _, g := range c.Grids {
					require.Len(t, g, 3)
					grids = append(grids, MRoPEImageGrid{GridT: g[0], GridH: g[1], GridW: g[2]})
				}
				got, err := ComputeMRoPEPositions(c.Tokens, grids, cfg)
				require.NoError(t, err)
				assert.Equal(t, c.T, got.T, "temporal positions")
				assert.Equal(t, c.H, got.H, "height positions")
				assert.Equal(t, c.W, got.W, "width positions")
				assert.Equal(t, c.Delta, got.PositionDelta, "mrope position delta")
			})
		}
	})
	t.Run("text only is plain RoPE", func(t *testing.T) {
		tokens := []int32{5, 6, 7, 8, 9, 10}
		got, err := ComputeMRoPEPositions(tokens, nil, cfg)
		require.NoError(t, err)
		for i := range tokens {
			assert.Equal(t, int32(i), got.T[i], "token %d temporal", i)
			assert.Equal(t, int32(i), got.H[i], "token %d height", i)
			assert.Equal(t, int32(i), got.W[i], "token %d width", i)
		}
		assert.Zero(t, got.PositionDelta, "no image means no position/index divergence")
	})
	t.Run("empty prompt", func(t *testing.T) {
		got, err := ComputeMRoPEPositions(nil, nil, cfg)
		require.NoError(t, err)
		assert.Empty(t, got.T)
		assert.Zero(t, got.PositionDelta)
	})
	t.Run("single image gets 2D coordinates and text resumes after the span", func(t *testing.T) {
		// 4x4 patch grid, merge 2 -> 2x2 = 4 placeholders occupying 2 positions
		tokens := []int32{1, pad, pad, pad, pad, 2}
		got, err := ComputeMRoPEPositions(tokens, []MRoPEImageGrid{{1, 4, 4}}, cfg)
		require.NoError(t, err)
		assert.Equal(t, []int32{0, 1, 1, 1, 1, 3}, got.T)
		assert.Equal(t, []int32{0, 1, 1, 2, 2, 3}, got.H)
		assert.Equal(t, []int32{0, 1, 2, 1, 2, 3}, got.W)
		assert.Equal(t, int32(4-6), got.PositionDelta)
	})
	t.Run("rejects non positive merge size", func(t *testing.T) {
		bad := cfg
		bad.SpatialMergeSize = 0
		_, err := ComputeMRoPEPositions([]int32{1}, nil, bad)
		require.Error(t, err)
		assert.ErrorContains(t, err, "SpatialMergeSize")
	})
	t.Run("rejects mismatched grids", func(t *testing.T) {
		tokens := []int32{1, cfg.VisionStartTokenID, pad, pad, pad, pad, pad, pad, 2}
		_, err := ComputeMRoPEPositions(tokens, []MRoPEImageGrid{{1, 4, 8}}, cfg)
		assert.Error(t, err, "short placeholder run must be rejected")

		_, err = ComputeMRoPEPositions([]int32{1, 2, 3}, []MRoPEImageGrid{{1, 4, 8}}, cfg)
		assert.Error(t, err, "unused image grid must be rejected")

		_, err = ComputeMRoPEPositions([]int32{pad, pad, pad, pad}, nil, cfg)
		assert.Error(t, err, "image tokens with no grid must be rejected")
	})
	t.Run("rejects run that is too short at the end of the sequence", func(t *testing.T) {
		_, err := ComputeMRoPEPositions([]int32{pad, pad}, []MRoPEImageGrid{{1, 4, 4}}, cfg)
		require.Error(t, err)
		assert.ErrorContains(t, err, "placeholder tokens")
	})
	t.Run("rejects degenerate merged grid", func(t *testing.T) {
		_, err := ComputeMRoPEPositions([]int32{pad}, []MRoPEImageGrid{{1, 1, 1}}, cfg)
		require.Error(t, err)
		assert.ErrorContains(t, err, "degenerate")
	})
	t.Run("rejects video", func(t *testing.T) {
		_, err := ComputeMRoPEPositions([]int32{1, cfg.VideoTokenID, 2}, nil, cfg)
		require.Error(t, err)
		assert.ErrorContains(t, err, "video")
	})
}
