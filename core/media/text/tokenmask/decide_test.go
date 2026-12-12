package tokenmask

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestPick(t *testing.T) {
	t.Run("takes the highest score", func(t *testing.T) {
		got, ok := Pick([]int32{10, 20, 30}, []float32{1, 3, 2})
		assert.True(t, ok)
		assert.Equal(t, int32(20), got)
	})
	t.Run("mismatched lengths do not pick", func(t *testing.T) {
		_, ok := Pick([]int32{10}, nil)
		assert.False(t, ok)
	})
	t.Run("empty input does not pick", func(t *testing.T) {
		_, ok := Pick(nil, nil)
		assert.False(t, ok)
	})
	t.Run("single token", func(t *testing.T) {
		got, ok := Pick([]int32{7}, []float32{-5})
		assert.True(t, ok)
		assert.Equal(t, int32(7), got)
	})
	t.Run("tie keeps the first", func(t *testing.T) {
		got, ok := Pick([]int32{1, 2, 3}, []float32{4, 4, 4})
		assert.True(t, ok)
		assert.Equal(t, int32(1), got)
	})
	t.Run("negative scores", func(t *testing.T) {
		got, ok := Pick([]int32{1, 2}, []float32{-3, -1})
		assert.True(t, ok)
		assert.Equal(t, int32(2), got)
	})
}

func TestPickFromCandidates(t *testing.T) {
	allowed := []int32{10, 20, 30}

	t.Run("takes the best legal one", func(t *testing.T) {
		got, informed := PickFromCandidates(allowed,
			[]int32{99, 15, 20, 10, 30},
			[]float32{9.0, 8.0, 7.0, 6.0, 5.0})
		assert.True(t, informed)
		assert.Equal(t, int32(20), got)
	})
	t.Run("stays legal without an opinion", func(t *testing.T) {
		got, informed := PickFromCandidates(allowed,
			[]int32{99, 98, 97},
			[]float32{9.0, 8.0, 7.0})
		assert.False(t, informed)
		assert.Contains(t, allowed, got)
	})
	t.Run("single legal token", func(t *testing.T) {
		got, informed := PickFromCandidates([]int32{42}, nil, nil)
		assert.True(t, informed)
		assert.Equal(t, int32(42), got)
	})
	t.Run("empty allowed", func(t *testing.T) {
		_, informed := PickFromCandidates(nil, []int32{1}, []float32{1})
		assert.False(t, informed)
	})
	t.Run("skips unused slots", func(t *testing.T) {
		got, informed := PickFromCandidates([]int32{10, 20},
			[]int32{-1, -1, 20},
			[]float32{0, 0, 1.0})
		assert.True(t, informed)
		assert.Equal(t, int32(20), got)
	})
	t.Run("shorter values slice limits the scan", func(t *testing.T) {
		got, informed := PickFromCandidates([]int32{10, 20},
			[]int32{99, 20},
			[]float32{1})
		assert.False(t, informed)
		assert.Equal(t, int32(10), got)
	})
	t.Run("does not allocate", func(t *testing.T) {
		idx := []int32{99, 15, 20, 10, 30}
		vals := []float32{9.0, 8.0, 7.0, 6.0, 5.0}
		n := testing.AllocsPerRun(100, func() { _, _ = PickFromCandidates(allowed, idx, vals) })
		assert.Zero(t, n)
	})
}

func Test_contains(t *testing.T) {
	allowed := []int32{2, 4, 6, 8, 10}
	tests := []struct {
		name    string
		allowed []int32
		token   int32
		want    bool
	}{
		{"first", allowed, 2, true},
		{"middle", allowed, 6, true},
		{"last", allowed, 10, true},
		{"missing between", allowed, 5, false},
		{"below range", allowed, 1, false},
		{"above range", allowed, 11, false},
		{"empty", nil, 1, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, contains(tc.allowed, tc.token))
		})
	}
}
