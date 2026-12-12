package core

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewLazyRawWeight(t *testing.T) {
	t.Run("handles get distinct pseudo addresses above every real pointer", func(t *testing.T) {
		a := NewLazyRawWeight("a", []byte{1, 2, 3})
		b := NewLazyRawWeight("b", []byte{1, 2, 3})
		assert.NotEqual(t, a.Uintptr(), b.Uintptr())
		assert.GreaterOrEqual(t, a.Uintptr(), lazyWeightIDBase)
	})
	t.Run("the name and size come from the arguments", func(t *testing.T) {
		l := NewLazyRawWeight("w", make([]byte, 18))
		assert.Equal(t, "w", l.Name())
		assert.Equal(t, int64(18), l.Size())
	})
}

func TestLazyRawWeight_Uintptr(t *testing.T) {
	l := NewLazyRawWeight("w", []byte{1})
	assert.Equal(t, l.id, l.Uintptr())
}

func TestLazyRawWeight_Size(t *testing.T) {
	assert.Equal(t, int64(5), NewLazyRawWeight("w", make([]byte, 5)).Size())
	assert.Equal(t, int64(0), NewLazyRawWeight("w", nil).Size())
}

func TestLazyRawWeight_Offset(t *testing.T) {
	assert.Nil(t, NewLazyRawWeight("w", []byte{1, 2}).Offset(0, 1))
}

func TestLazyRawWeight_RawPointer(t *testing.T) {
	assert.Equal(t, uintptr(0), NewLazyRawWeight("w", []byte{1}).RawPointer())
}

func TestLazyRawWeight_Name(t *testing.T) {
	assert.Equal(t, "blk.0.attn_q.weight", NewLazyRawWeight("blk.0.attn_q.weight", []byte{1}).Name())
}

func TestLazyRawWeight_UploadTo(t *testing.T) {
	t.Run("copies the raw bytes unchanged", func(t *testing.T) {
		wm, _ := lazyFixture(t)
		drv := wm.getDriver()
		raw := []byte{9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 255, 128}
		dst, err := drv.Alloc(int64(len(raw)))
		require.NoError(t, err)
		defer drv.Free(dst)
		require.NoError(t, NewLazyRawWeight("raw", raw).UploadTo(drv, dst))
		got := make([]byte, len(raw))
		require.NoError(t, drv.MemcpyD2H(got, dst))
		assert.Equal(t, raw, got)
	})
	t.Run("no driver or destination", func(t *testing.T) {
		assert.Error(t, NewLazyRawWeight("raw", []byte{1}).UploadTo(nil, nil))
	})
	t.Run("a destination of the wrong size is an error", func(t *testing.T) {
		wm, _ := lazyFixture(t)
		drv := wm.getDriver()
		dst, err := drv.Alloc(8)
		require.NoError(t, err)
		defer drv.Free(dst)
		assert.ErrorContains(t, NewLazyRawWeight("raw", []byte{1, 2, 3}).UploadTo(drv, dst), "destination holds 8 bytes")
	})
	t.Run("an empty tensor is an error", func(t *testing.T) {
		wm, _ := lazyFixture(t)
		drv := wm.getDriver()
		dst, err := drv.Alloc(0)
		if err != nil || dst == nil {
			t.Skip("driver cannot allocate zero bytes")
		}
		defer drv.Free(dst)
		assert.ErrorContains(t, NewLazyRawWeight("raw", nil).UploadTo(drv, dst), "empty tensor")
	})
}
