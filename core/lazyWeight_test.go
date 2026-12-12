package core

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func lazyFixture(t *testing.T) (*ModelLoader, *shapedTensorProvider) {
	return newLazyLoader(t,
		map[string][]float32{"w": {1, 2, 3, 4, 5, 6}, "b": {7, 8}, "nodims": {1}},
		map[string][]uint64{"w": {2, 3}, "b": {2}})
}

func TestLazyWeight_Uintptr(t *testing.T) {
	wm, _ := lazyFixture(t)
	a, b := wm.lazyWeight("w"), wm.lazyWeight("b")
	require.NotNil(t, a)
	require.NotNil(t, b)
	assert.NotEqual(t, a.Uintptr(), b.Uintptr(), "every lazy weight has its own pseudo address")
	assert.GreaterOrEqual(t, a.Uintptr(), lazyWeightIDBase)
}

func TestLazyWeight_Size(t *testing.T) {
	wm, _ := lazyFixture(t)
	assert.Equal(t, int64(24), wm.lazyWeight("w").Size())
	assert.Equal(t, int64(8), wm.lazyWeight("b").Size())
}

func TestLazyWeight_Offset(t *testing.T) {
	wm, _ := lazyFixture(t)
	assert.Nil(t, wm.lazyWeight("w").Offset(0, 4))
}

func TestLazyWeight_RawPointer(t *testing.T) {
	wm, _ := lazyFixture(t)
	assert.Equal(t, uintptr(0), wm.lazyWeight("w").RawPointer())
}

func TestLazyWeight_Name(t *testing.T) {
	wm, _ := lazyFixture(t)
	assert.Equal(t, "w", wm.lazyWeight("w").Name())
}

func TestLazyWeight_UploadTo(t *testing.T) {
	t.Run("uploads the float32 tensor into the destination", func(t *testing.T) {
		wm, _ := lazyFixture(t)
		drv := wm.getDriver()
		dst, err := drv.Alloc(24)
		require.NoError(t, err)
		defer drv.Free(dst)
		require.NoError(t, wm.lazyWeight("w").UploadTo(drv, dst))
		buf := make([]byte, 24)
		require.NoError(t, drv.MemcpyD2H(buf, dst))
		assert.Equal(t, []float32{1, 2, 3, 4, 5, 6}, BytesToFloat32(buf))
	})
	t.Run("no driver or destination", func(t *testing.T) {
		wm, _ := lazyFixture(t)
		assert.Error(t, wm.lazyWeight("w").UploadTo(nil, nil))
	})
	t.Run("a tensor that changed size is an error", func(t *testing.T) {
		wm, prov := lazyFixture(t)
		l := wm.lazyWeight("b")
		prov.tensors["b"] = []float32{1, 2, 3}
		drv := wm.getDriver()
		dst, err := drv.Alloc(8)
		require.NoError(t, err)
		defer drv.Free(dst)
		assert.ErrorContains(t, l.UploadTo(drv, dst), "expected 8")
	})
	t.Run("a missing tensor is an error", func(t *testing.T) {
		wm, prov := lazyFixture(t)
		l := wm.lazyWeight("b")
		delete(prov.tensors, "b")
		drv := wm.getDriver()
		dst, err := drv.Alloc(8)
		require.NoError(t, err)
		defer drv.Free(dst)
		assert.Error(t, l.UploadTo(drv, dst))
	})
}

func TestModelLoader_providerName(t *testing.T) {
	wm, _ := lazyFixture(t)
	t.Run("a present tensor", func(t *testing.T) {
		n, ok := wm.providerName("w")
		assert.True(t, ok)
		assert.Equal(t, "w", n)
	})
	t.Run("an absent tensor", func(t *testing.T) {
		_, ok := wm.providerName("nope")
		assert.False(t, ok)
	})
	t.Run("no provider", func(t *testing.T) {
		_, ok := (&ModelLoader{}).providerName("w")
		assert.False(t, ok)
	})
}

func TestModelLoader_lazyWeight(t *testing.T) {
	t.Run("is cached and reads no tensor data", func(t *testing.T) {
		wm, prov := lazyFixture(t)
		a := wm.lazyWeight("w")
		assert.Same(t, a, wm.lazyWeight("w"))
		assert.Zero(t, prov.reads)
	})
	t.Run("a tensor without a shape cannot be lazy", func(t *testing.T) {
		wm, _ := lazyFixture(t)
		assert.Nil(t, wm.lazyWeight("nodims"))
	})
	t.Run("an absent tensor", func(t *testing.T) {
		wm, _ := lazyFixture(t)
		assert.Nil(t, wm.lazyWeight("nope"))
	})
	t.Run("a provider that does not report shapes", func(t *testing.T) {
		wm := newLoader(t, map[string][]float32{"w": {1}})
		assert.Nil(t, wm.lazyWeight("w"))
	})
}
