package tensor

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNew(t *testing.T) {
	t.Run("zeroed with the product of the shape", func(t *testing.T) {
		shape := []int{2, 3}
		x := New(shape...)
		assert.Equal(t, []int{2, 3}, x.Shape)
		assert.Equal(t, make([]float32, 6), x.Data)
		shape[0] = 9
		assert.Equal(t, []int{2, 3}, x.Shape, "the shape is copied")
	})
	t.Run("scalar", func(t *testing.T) {
		x := New()
		assert.Len(t, x.Data, 1)
	})
}

func TestFromData(t *testing.T) {
	t.Run("wraps without copying", func(t *testing.T) {
		d := []float32{1, 2, 3, 4}
		x := FromData(d, 2, 2)
		assert.Equal(t, []int{2, 2}, x.Shape)
		d[0] = 7
		assert.Equal(t, float32(7), x.Data[0])
	})
	t.Run("panics on a size mismatch", func(t *testing.T) {
		assert.Panics(t, func() { FromData([]float32{1, 2, 3}, 2, 2) })
	})
}

func TestIds(t *testing.T) {
	t.Run("one dimension of the id count", func(t *testing.T) {
		x := Ids([]int32{4, 5, 6})
		assert.Equal(t, []int{3}, x.Shape)
		assert.Equal(t, []int32{4, 5, 6}, x.IDs)
		assert.Nil(t, x.Data)
	})
}

func TestT_Size(t *testing.T) {
	t.Run("product of the shape", func(t *testing.T) {
		assert.Equal(t, 24, (&T{Shape: []int{2, 3, 4}}).Size())
	})
	t.Run("scalar is one", func(t *testing.T) {
		assert.Equal(t, 1, (&T{}).Size())
	})
}

func TestT_Cols(t *testing.T) {
	t.Run("last dimension", func(t *testing.T) {
		assert.Equal(t, 4, (&T{Shape: []int{2, 3, 4}}).Cols())
	})
	t.Run("scalar is one", func(t *testing.T) {
		assert.Equal(t, 1, (&T{}).Cols())
	})
}

func TestT_Rows(t *testing.T) {
	t.Run("product of all but the last dimension", func(t *testing.T) {
		assert.Equal(t, 6, (&T{Shape: []int{2, 3, 4}}).Rows())
	})
	t.Run("vector is one row", func(t *testing.T) {
		assert.Equal(t, 1, (&T{Shape: []int{5}}).Rows())
	})
	t.Run("scalar is one", func(t *testing.T) {
		assert.Equal(t, 1, (&T{}).Rows())
	})
}

func TestT_Host(t *testing.T) {
	t.Run("host tensor returns Data", func(t *testing.T) {
		x := FromData([]float32{1, 2}, 2)
		assert.Equal(t, []float32{1, 2}, x.Host())
	})
	t.Run("stale host copy is downloaded once", func(t *testing.T) {
		h := &fakeHome{devData: []float32{3, 4}}
		x := &T{Shape: []int{2}, Dev: 1, Home: h, HostStale: true}
		assert.Equal(t, []float32{3, 4}, x.Host())
		assert.False(t, x.HostStale)
		h.devData = []float32{9, 9}
		assert.Equal(t, []float32{3, 4}, x.Host(), "no second download")
	})
	t.Run("stale without an owner panics", func(t *testing.T) {
		x := &T{Shape: []int{1}, HostStale: true}
		assert.Panics(t, func() { x.Host() })
	})
	t.Run("failed download panics", func(t *testing.T) {
		x := &T{Shape: []int{1}, Dev: 1, Home: &fakeHome{fail: true}, HostStale: true}
		assert.PanicsWithValue(t, "tensor: download failed: download broken", func() { x.Host() })
	})
}

func TestT_Touch(t *testing.T) {
	t.Run("host only stays clean", func(t *testing.T) {
		x := New(1)
		x.Touch()
		assert.False(t, x.DevStale)
	})
	t.Run("device copy becomes stale", func(t *testing.T) {
		x := &T{Shape: []int{1}, Data: []float32{0}, Dev: 1}
		x.Touch()
		assert.True(t, x.DevStale)
	})
}

func TestT_Free(t *testing.T) {
	cases := []struct {
		name      string
		transient bool
		dev       any
		want      int
	}{
		{"transient device tensor is released", true, 1, 1},
		{"persistent tensor is kept", false, 1, 0},
		{"transient without a device buffer is a no-op", true, nil, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := &fakeHome{}
			x := &T{Shape: []int{1}, Dev: c.dev, Home: h, Transient: c.transient}
			x.Free()
			assert.Equal(t, c.want, h.released)
		})
	}
	t.Run("host only is a no-op", func(t *testing.T) {
		assert.NotPanics(t, func() { (&T{Transient: true, Dev: 1}).Free() })
	})
}

func TestT_Clone(t *testing.T) {
	t.Run("deep copy of data and ids", func(t *testing.T) {
		x := &T{Shape: []int{2}, Data: []float32{1, 2}, IDs: []int32{3, 4}}
		c := x.Clone()
		require.Equal(t, x.Shape, c.Shape)
		c.Data[0], c.IDs[0], c.Shape[0] = 9, 9, 9
		assert.Equal(t, []float32{1, 2}, x.Data)
		assert.Equal(t, []int32{3, 4}, x.IDs)
		assert.Equal(t, []int{2}, x.Shape)
	})
	t.Run("ids only", func(t *testing.T) {
		c := Ids([]int32{1}).Clone()
		assert.Nil(t, c.Data)
		assert.Equal(t, []int32{1}, c.IDs)
	})
	t.Run("downloads a stale host copy", func(t *testing.T) {
		x := &T{Shape: []int{2}, Dev: 1, Home: &fakeHome{devData: []float32{5, 6}}, HostStale: true}
		c := x.Clone()
		assert.Equal(t, []float32{5, 6}, c.Data)
		assert.Nil(t, c.Dev)
	})
}

func TestT_Zero(t *testing.T) {
	t.Run("device tensor is zeroed on the device", func(t *testing.T) {
		h := &fakeHome{devData: []float32{1}}
		x := &T{Shape: []int{1}, Data: []float32{1}, Dev: 1, Home: h, DevStale: true}
		x.Zero()
		assert.Equal(t, 1, h.zeroed)
		assert.True(t, x.HostStale)
		assert.False(t, x.DevStale)
	})
	t.Run("host data is cleared and a device copy marked stale", func(t *testing.T) {
		x := &T{Shape: []int{2}, Data: []float32{1, 2}, Dev: 1}
		x.Zero()
		assert.Equal(t, []float32{0, 0}, x.Data)
		assert.True(t, x.DevStale)
	})
	t.Run("stale without data allocates zeros", func(t *testing.T) {
		x := &T{Shape: []int{3}, HostStale: true}
		x.Zero()
		assert.Equal(t, []float32{0, 0, 0}, x.Data)
		assert.False(t, x.HostStale)
	})
	t.Run("no data and not stale stays empty", func(t *testing.T) {
		x := Ids([]int32{1})
		x.Zero()
		assert.Nil(t, x.Data)
	})
}

func TestT_AddInPlace(t *testing.T) {
	t.Run("adds elementwise and touches", func(t *testing.T) {
		x := &T{Shape: []int{2}, Data: []float32{1, 2}, Dev: 1}
		x.AddInPlace(FromData([]float32{10, 20}, 2))
		assert.Equal(t, []float32{11, 22}, x.Data)
		assert.True(t, x.DevStale)
	})
	t.Run("panics on a size mismatch", func(t *testing.T) {
		assert.Panics(t, func() { New(2).AddInPlace(New(3)) })
	})
}

func TestT_View(t *testing.T) {
	t.Run("shares data and ids", func(t *testing.T) {
		x := &T{Shape: []int{2, 3}, Data: make([]float32, 6), IDs: []int32{1}}
		v := x.View(3, 2)
		assert.Equal(t, []int{3, 2}, v.Shape)
		v.Data[5] = 4
		assert.Equal(t, float32(4), x.Data[5])
		assert.Equal(t, x.IDs, v.IDs)
	})
	t.Run("panics on a size mismatch", func(t *testing.T) {
		assert.Panics(t, func() { New(2, 3).View(4) })
	})
}
