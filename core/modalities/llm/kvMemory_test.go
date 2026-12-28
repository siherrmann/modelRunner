package llm

import (
	"math"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
)

func TestNewKVMemory(t *testing.T) {
	g, _ := newCPUCtx(t)
	t.Run("one memory per place", func(t *testing.T) {
		for offload, want := range map[core.KVOffload]kvMemory{core.KV_OFFLOAD_NONE: deviceKVMemory{}, core.KV_OFFLOAD_RAM: hostKVMemory{}, core.KV_OFFLOAD_DISK: fileKVMemory{dir: os.TempDir()}} {
			got, err := newKVMemory(offload, g.Driver)
			require.NoError(t, err)
			assert.Equal(t, want, got)
		}
	})
	t.Run("a file needs a device that addresses mapped memory", func(t *testing.T) {
		_, err := newKVMemory(core.KV_OFFLOAD_DISK, struct{ backend.GPUDriver }{g.Driver})
		assert.ErrorContains(t, err, "cannot map a file")
		assert.ErrorContains(t, err, "use KV offload ram")
	})
}

func TestDeviceKVMemory_alloc(t *testing.T) {
	g, _ := newCPUCtx(t)
	t.Run("device memory is not cleared", func(t *testing.T) {
		cd := &countingDriver{GPUDriver: g.Driver}
		buf, zeroed, free, err := deviceKVMemory{}.alloc(cd, "test", 64)
		require.NoError(t, err)
		assert.NotNil(t, buf)
		assert.False(t, zeroed)
		free()
		assert.Equal(t, 1, cd.frees)
	})
	t.Run("a failure names the size", func(t *testing.T) {
		_, _, _, err := deviceKVMemory{}.alloc(failingDriver{GPUDriver: g.Driver, failAlloc: true}, "test", 64)
		assert.ErrorContains(t, err, "alloc 64 bytes")
	})
}

func TestHostKVMemory_alloc(t *testing.T) {
	g, _ := newCPUCtx(t)
	t.Run("pinned memory, cleared", func(t *testing.T) {
		d, pinned := pinningDriver(t, g.Driver, nil)
		_, zeroed, free, err := hostKVMemory{}.alloc(d, "test", 64)
		require.NoError(t, err)
		assert.True(t, zeroed)
		free()
		pinned.AssertNumberOfCalls(t, "FreePinned", 1)
	})
	t.Run("a driver whose memory is host memory", func(t *testing.T) {
		buf, _, free, err := hostKVMemory{}.alloc(struct{ backend.GPUDriver }{g.Driver}, "test", 64)
		require.NoError(t, err)
		assert.NotNil(t, buf)
		free()
	})
}

func TestFileKVMemory_alloc(t *testing.T) {
	g, _ := newCPUCtx(t)
	t.Run("a mapped file, zero and gone when freed", func(t *testing.T) {
		dir := t.TempDir()
		buf, zeroed, free, err := fileKVMemory{dir: dir}.alloc(g.Driver, "test", 1<<16)
		require.NoError(t, err)
		assert.True(t, zeroed)
		out := make([]byte, 1<<16)
		require.NoError(t, g.Driver.MemcpyD2H(out, buf))
		assert.Equal(t, make([]byte, 1<<16), out)
		free()
		left, err := os.ReadDir(dir)
		require.NoError(t, err)
		assert.Empty(t, left)
	})
	t.Run("a device that cannot map one is an error", func(t *testing.T) {
		_, _, _, err := fileKVMemory{dir: t.TempDir()}.alloc(struct{ backend.GPUDriver }{g.Driver}, "test", 64)
		assert.Error(t, err)
	})
}

func TestKvBudgetFor(t *testing.T) {
	g, _ := newCPUCtx(t)
	all := pinnableHostBytes(nil)
	t.Run("device memory follows the GPU limit", func(t *testing.T) {
		assert.Equal(t, int64(1<<30), kvBudgetFor(core.KV_OFFLOAD_NONE, g.Driver, 0, 4096, 0))
		assert.Equal(t, int64(123), kvBudgetFor(core.KV_OFFLOAD_NONE, g.Driver, 123, 4096, 0))
	})
	t.Run("a requested context may take half of the device", func(t *testing.T) {
		assert.Equal(t, int64(2<<30), kvBudgetFor(core.KV_OFFLOAD_NONE, g.Driver, 0, 4096, 1<<20))
		assert.Equal(t, int64(123), kvBudgetFor(core.KV_OFFLOAD_NONE, g.Driver, 123, 4096, 1<<20))
		assert.Equal(t, int64(8<<30), kvBudgetFor(core.KV_OFFLOAD_NONE, memDriver{GPUDriver: g.Driver, total: 16 << 30}, 0, 0, 1<<20))
	})
	t.Run("host memory takes a quarter of what may be pinned, or what is asked for up to all of it", func(t *testing.T) {
		assert.Equal(t, all/4, kvBudgetFor(core.KV_OFFLOAD_RAM, g.Driver, 0, 4096, 0))
		assert.Equal(t, all/2, kvBudgetFor(core.KV_OFFLOAD_RAM, g.Driver, 0, 4096, 1<<20))
		assert.Equal(t, int64(123), kvBudgetFor(core.KV_OFFLOAD_RAM, g.Driver, 123, 4096, 0))
		assert.Equal(t, all, kvBudgetFor(core.KV_OFFLOAD_RAM, g.Driver, math.MaxInt64, 4096, 0))
	})
	t.Run("a file ignores the explicit budget", func(t *testing.T) {
		assert.Equal(t, DiskKVBudget(g.Driver, os.TempDir()), kvBudgetFor(core.KV_OFFLOAD_DISK, g.Driver, 123, 0, 0))
	})
}

func TestPinnableHostBytes(t *testing.T) {
	g, _ := newCPUCtx(t)
	ram := totalPhysicalBytes()
	limit := int64(math.MaxInt64)
	if ram > 0 {
		limit = int64(float64(ram) * PINNABLE_RAM_SHARE)
	}
	t.Run("a driver that pins nothing", func(t *testing.T) { assert.Equal(t, limit, pinnableHostBytes(g.Driver)) })
	t.Run("what the process has pinned already is gone", func(t *testing.T) {
		d, pinned := pinningDriver(t, g.Driver, nil)
		pinned.EXPECT().PinnedBytes().Return(1 << 20).Once()
		assert.Equal(t, limit-(1<<20), pinnableHostBytes(d))
		pinned.EXPECT().PinnedBytes().Return(math.MaxInt64).Once()
		assert.Zero(t, pinnableHostBytes(d))
	})
}
