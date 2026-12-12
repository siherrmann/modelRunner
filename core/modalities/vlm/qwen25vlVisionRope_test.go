package vlm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TODO: add comment
func referenceVisionHWPositions(gridH, gridW, mergeSize int) (hPos, wPos []int32) {
	type coord struct{ h, w int }
	full := make([]coord, gridH*gridW)
	for h := 0; h < gridH; h++ {
		for w := 0; w < gridW; w++ {
			full[h*gridW+w] = coord{h, w}
		}
	}
	hBlocks, wBlocks := gridH/mergeSize, gridW/mergeSize

	for hb := 0; hb < hBlocks; hb++ {
		for wb := 0; wb < wBlocks; wb++ {
			for hm := 0; hm < mergeSize; hm++ {
				for wm := 0; wm < mergeSize; wm++ {
					h := hb*mergeSize + hm
					w := wb*mergeSize + wm
					c := full[h*gridW+w]
					hPos = append(hPos, int32(c.h))
					wPos = append(wPos, int32(c.w))
				}
			}
		}
	}
	return hPos, wPos
}

func TestComputeVisionPatchPositions(t *testing.T) {
	t.Run("HandComputedSmallGrid", func(t *testing.T) {
		got, err := ComputeVisionPatchPositions(1, 4, 4, 2)
		require.NoError(t, err)

		wantH := []int32{0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3}
		wantW := []int32{0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3}
		assert.Equal(t, wantH, got.HPos)
		assert.Equal(t, wantW, got.WPos)
	})

	t.Run("CrossCheckAgainstReshapePermuteReference", func(t *testing.T) {
		cases := []struct {
			name                         string
			gridT, gridH, gridW, mergeSz int
		}{
			{"1x4x4_merge2", 1, 4, 4, 2},
			{"1x6x8_merge2", 1, 6, 8, 2},
			{"3x4x4_merge2_multiFrame", 3, 4, 4, 2},
			{"1x6x6_merge3", 1, 6, 6, 3},
			{"2x8x4_merge2", 2, 8, 4, 2},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				got, err := ComputeVisionPatchPositions(c.gridT, c.gridH, c.gridW, c.mergeSz)
				require.NoError(t, err)

				frameH, frameW := referenceVisionHWPositions(c.gridH, c.gridW, c.mergeSz)
				var wantH, wantW []int32
				for frame := 0; frame < c.gridT; frame++ {
					wantH = append(wantH, frameH...)
					wantW = append(wantW, frameW...)
				}

				assert.Equal(t, wantH, got.HPos, "h positions")
				assert.Equal(t, wantW, got.WPos, "w positions")
				assert.Len(t, got.HPos, c.gridT*c.gridH*c.gridW)
				assert.Len(t, got.WPos, c.gridT*c.gridH*c.gridW)
			})
		}
	})

	t.Run("RejectsNonPositiveMergeSize", func(t *testing.T) {
		_, err := ComputeVisionPatchPositions(1, 4, 4, 0)
		assert.Error(t, err)
		_, err = ComputeVisionPatchPositions(1, 4, 4, -1)
		assert.Error(t, err)
	})

	t.Run("RejectsGridNotMultipleOfMergeSize", func(t *testing.T) {
		_, err := ComputeVisionPatchPositions(1, 5, 4, 2)
		assert.Error(t, err, "gridH not a multiple of mergeSize")
		_, err = ComputeVisionPatchPositions(1, 4, 5, 2)
		assert.Error(t, err, "gridW not a multiple of mergeSize")
	})

	t.Run("MatchesTransformers", func(t *testing.T) {
		ref := loadVisionWindowReference(t)
		for _, c := range ref.Cases {
			t.Run(c.Name, func(t *testing.T) {
				got, err := ComputeVisionPatchPositions(c.T, c.H, c.W, c.Merge)
				require.NoError(t, err)
				assert.Equal(t, c.HPos, got.HPos, "h positions")
				assert.Equal(t, c.WPos, got.WPos, "w positions")
			})
		}
	})

	t.Run("RejectsGridNotMultipleOfMergeSizeWithMerge4", func(t *testing.T) {
		_, err := ComputeVisionPatchPositions(1, 6, 8, 4)
		assert.Error(t, err)
	})
}

func TestReorderByWindowGroups(t *testing.T) {
	t.Run("IdentityPermutationReturnsSameValues", func(t *testing.T) {
		vals := []int32{10, 11, 12, 13, 14, 15, 16, 17}
		windowIndex := []int32{0, 1, 2, 3}
		got, err := ReorderByWindowGroups(vals, windowIndex, 2)
		require.NoError(t, err)
		assert.Equal(t, vals, got)
	})

	t.Run("PermutesGroupsPreservingInternalOrder", func(t *testing.T) {
		vals := []int32{0, 1, 2, 3, 4, 5, 6, 7}
		windowIndex := []int32{2, 0, 3, 1}
		got, err := ReorderByWindowGroups(vals, windowIndex, 2)
		require.NoError(t, err)
		want := []int32{4, 5, 0, 1, 6, 7, 2, 3}
		assert.Equal(t, want, got)
	})

	t.Run("PreservesLargerMergeUnitGroupInternalOrder", func(t *testing.T) {
		vals := []int32{100, 101, 102, 103, 200, 201, 202, 203, 300, 301, 302, 303}
		windowIndex := []int32{1, 2, 0}
		got, err := ReorderByWindowGroups(vals, windowIndex, 4)
		require.NoError(t, err)
		want := []int32{200, 201, 202, 203, 300, 301, 302, 303, 100, 101, 102, 103}
		assert.Equal(t, want, got)
	})

	t.Run("RejectsNonPositiveMergeUnit", func(t *testing.T) {
		_, err := ReorderByWindowGroups([]int32{1, 2}, []int32{0}, 0)
		assert.Error(t, err)
	})

	t.Run("RejectsLengthNotMultipleOfMergeUnit", func(t *testing.T) {
		_, err := ReorderByWindowGroups([]int32{1, 2, 3}, []int32{0}, 2)
		assert.Error(t, err)
	})

	t.Run("RejectsWindowIndexLengthMismatch", func(t *testing.T) {
		_, err := ReorderByWindowGroups([]int32{1, 2, 3, 4}, []int32{0}, 2)
		assert.Error(t, err)
	})

	t.Run("MatchesPatchRowReorder", func(t *testing.T) {
		hPos := []int32{0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5}
		windowIndex := []int32{1, 0, 2}
		got, err := ReorderByWindowGroups(hPos, windowIndex, 4)
		require.NoError(t, err)
		assert.Equal(t, []int32{2, 2, 3, 3, 0, 0, 1, 1, 4, 4, 5, 5}, got)
	})
}
