package vlm

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// visionWindowReference is testdata/vision_window_reference.json, generated
// by calling transformers' own get_vision_window_index /
// get_vision_position_ids. Cases deliberately include grids NOT evenly
// divisible by the window size (irregular_6x10, irregular_odd_edges,
// tall_thin, and the real 38x58 page grid from test_mountain.jpg) -- that's
// the actual stress case: a ragged window at the grid's edge, which is the
// norm for a real document image, not an exception.
type visionWindowReference struct {
	Cases []struct {
		Name            string  `json:"name"`
		T               int     `json:"t"`
		H               int     `json:"h"`
		W               int     `json:"w"`
		Merge           int     `json:"merge"`
		Window          int     `json:"window"`
		Patch           int     `json:"patch"`
		WindowIndex     []int32 `json:"window_index"`
		CuWindowSeqlens []int32 `json:"cu_window_seqlens"`
		HPos            []int32 `json:"hpos"`
		WPos            []int32 `json:"wpos"`
	} `json:"cases"`
}

func loadVisionWindowReference(t *testing.T) *visionWindowReference {
	t.Helper()
	raw, err := os.ReadFile("testdata/vision_window_reference.json")
	require.NoError(t, err)
	ref := &visionWindowReference{}
	require.NoError(t, json.Unmarshal(raw, ref))
	require.NotEmpty(t, ref.Cases)
	return ref
}

func TestComputeVisionWindowIndex(t *testing.T) {
	t.Run("matches transformers", func(t *testing.T) {
		ref := loadVisionWindowReference(t)
		for _, c := range ref.Cases {
			t.Run(c.Name, func(t *testing.T) {
				got, err := ComputeVisionWindowIndex(c.T, c.H, c.W, c.Merge, c.Window, c.Patch)
				require.NoError(t, err)
				assert.Equal(t, c.WindowIndex, got.Index, "window index permutation")
				assert.Equal(t, c.CuWindowSeqlens, got.CuWindowSeqlens, "cumulative window boundaries")
				for i, orig := range got.Index {
					require.Equal(t, int32(i), got.ReverseIndex[orig], "reverse[%d]", orig)
				}
			})
		}
	})
	t.Run("single window covers a small grid", func(t *testing.T) {
		// 4x4 patches, merge 2 -> 2x2 merged tokens; window 112/2/14 = 4 merged -> one window
		got, err := ComputeVisionWindowIndex(1, 4, 4, 2, 112, 14)
		require.NoError(t, err)
		assert.Equal(t, []int32{0, 1, 2, 3}, got.Index)
		assert.Equal(t, []int32{0, 16}, got.CuWindowSeqlens)
		assert.Equal(t, []int32{0, 1, 2, 3}, got.ReverseIndex)
	})
	t.Run("multiple frames each get their own windows", func(t *testing.T) {
		// 2 frames of a 2x6 merged grid with 2-wide windows: 3 windows per frame
		got, err := ComputeVisionWindowIndex(2, 4, 12, 2, 56, 14)
		require.NoError(t, err)
		assert.Equal(t, int32(2*2*6*4), got.CuWindowSeqlens[len(got.CuWindowSeqlens)-1])
		assert.Len(t, got.Index, 24)
		assert.Len(t, got.CuWindowSeqlens, 7)
	})
	t.Run("index is a permutation", func(t *testing.T) {
		got, err := ComputeVisionWindowIndex(1, 38, 58, 2, 112, 14)
		require.NoError(t, err)
		seen := make([]bool, len(got.Index))
		for _, v := range got.Index {
			require.False(t, seen[v], "duplicate %d", v)
			seen[v] = true
		}
	})
	t.Run("rejects bad input", func(t *testing.T) {
		_, err := ComputeVisionWindowIndex(1, 6, 6, 4, 112, 14)
		assert.Error(t, err, "grid not a multiple of merge size")
		_, err = ComputeVisionWindowIndex(1, 8, 8, 0, 112, 14)
		assert.Error(t, err, "zero merge size")
		_, err = ComputeVisionWindowIndex(1, 8, 8, 2, 0, 14)
		assert.Error(t, err, "zero window size")
		_, err = ComputeVisionWindowIndex(1, 8, 8, 2, 112, 0)
		assert.Error(t, err, "zero patch size")
	})
	t.Run("rejects a window smaller than one merged token", func(t *testing.T) {
		_, err := ComputeVisionWindowIndex(1, 8, 8, 2, 14, 14)
		require.Error(t, err)
		assert.ErrorContains(t, err, "too small")
	})
}

func TestReorderPatchRowsByWindow(t *testing.T) {
	t.Run("groups move together", func(t *testing.T) {
		const mergeUnit = 4
		const rowWidth = 3
		rows := make([]float32, 0, 3*mergeUnit*rowWidth)
		for g := 0; g < 3; g++ {
			for r := 0; r < mergeUnit; r++ {
				for c := 0; c < rowWidth; c++ {
					rows = append(rows, float32(10*g+r))
				}
			}
		}
		windowIndex := []int32{2, 0, 1}

		got, err := ReorderPatchRowsByWindow(rows, rowWidth, windowIndex, mergeUnit)
		require.NoError(t, err)
		require.Len(t, got, len(rows))

		groupWidth := mergeUnit * rowWidth
		for dstGroup, wantSrcGroup := range windowIndex {
			gotGroup := got[dstGroup*groupWidth : (dstGroup+1)*groupWidth]
			wantGroup := rows[int(wantSrcGroup)*groupWidth : (int(wantSrcGroup)+1)*groupWidth]
			assert.Equal(t, wantGroup, gotGroup, "dst group %d should hold src group %d's rows intact", dstGroup, wantSrcGroup)
		}
	})
	t.Run("inverse permutation restores the input", func(t *testing.T) {
		rows := []float32{0, 1, 2, 3, 4, 5, 6, 7}
		win := &VisionWindowIndex{Index: []int32{1, 0}, ReverseIndex: []int32{1, 0}}
		fwd, err := ReorderPatchRowsByWindow(rows, 2, win.Index, 2)
		require.NoError(t, err)
		back, err := ReorderPatchRowsByWindow(fwd, 2, win.ReverseIndex, 2)
		require.NoError(t, err)
		assert.Equal(t, rows, back)
	})
	t.Run("rejects non positive widths", func(t *testing.T) {
		_, err := ReorderPatchRowsByWindow([]float32{1}, 0, []int32{0}, 1)
		assert.Error(t, err)
		_, err = ReorderPatchRowsByWindow([]float32{1}, 1, []int32{0}, 0)
		assert.Error(t, err)
	})
	t.Run("rejects length not a multiple of a group", func(t *testing.T) {
		_, err := ReorderPatchRowsByWindow([]float32{1, 2, 3}, 2, []int32{0}, 2)
		assert.Error(t, err)
	})
	t.Run("rejects window index length mismatch", func(t *testing.T) {
		_, err := ReorderPatchRowsByWindow(make([]float32, 8), 2, []int32{0}, 2)
		require.Error(t, err)
		assert.ErrorContains(t, err, "windowIndex has")
	})
}
