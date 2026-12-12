//go:build windows

package formats

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMmapFile(t *testing.T) {
	data := []byte("hello mmap world 1234567890")

	t.Run("maps the file contents", func(t *testing.T) {
		f := openTempFile(t, data)
		mapped, err := MmapFile(f, int64(len(data)))
		require.NoError(t, err)
		defer MunmapFile(mapped)
		assert.Equal(t, data, mapped)
	})

	t.Run("maps a prefix", func(t *testing.T) {
		f := openTempFile(t, data)
		mapped, err := MmapFile(f, 5)
		require.NoError(t, err)
		defer MunmapFile(mapped)
		assert.Equal(t, data[:5], mapped)
	})

	t.Run("size zero returns nil", func(t *testing.T) {
		f := openTempFile(t, data)
		mapped, err := MmapFile(f, 0)
		require.NoError(t, err)
		assert.Nil(t, mapped)
	})

	t.Run("closed file errors", func(t *testing.T) {
		f := openTempFile(t, data)
		require.NoError(t, f.Close())
		_, err := MmapFile(f, int64(len(data)))
		assert.Error(t, err)
	})
}

func TestMmapFileWithDirectDisk(t *testing.T) {
	data := []byte("hello mmap world 1234567890")

	t.Run("direct disk flag is accepted and keeps the contents", func(t *testing.T) {
		f := openTempFile(t, data)
		mapped, err := MmapFileWithDirectDisk(f, int64(len(data)), true)
		require.NoError(t, err)
		defer MunmapFile(mapped)
		assert.Equal(t, data, mapped)
	})

	t.Run("without the flag", func(t *testing.T) {
		f := openTempFile(t, data)
		mapped, err := MmapFileWithDirectDisk(f, int64(len(data)), false)
		require.NoError(t, err)
		defer MunmapFile(mapped)
		assert.Equal(t, data, mapped)
	})

	t.Run("size zero returns nil", func(t *testing.T) {
		f := openTempFile(t, data)
		mapped, err := MmapFileWithDirectDisk(f, 0, false)
		require.NoError(t, err)
		assert.Nil(t, mapped)
	})

	t.Run("size beyond the end of the file errors", func(t *testing.T) {
		f := openTempFile(t, data)
		_, err := MmapFileWithDirectDisk(f, int64(len(data))+1024*1024, false)
		assert.Error(t, err)
	})

	t.Run("independent of the os.File position", func(t *testing.T) {
		f := openTempFile(t, data)
		_, err := f.Seek(5, 0)
		require.NoError(t, err)
		mapped, err := MmapFileWithDirectDisk(f, int64(len(data)), false)
		require.NoError(t, err)
		defer MunmapFile(mapped)
		assert.Equal(t, data, mapped)
	})
}

func TestMunmapFile(t *testing.T) {
	t.Run("nil and empty are no-ops", func(t *testing.T) {
		assert.NoError(t, MunmapFile(nil))
		assert.NoError(t, MunmapFile([]byte{}))
	})

	t.Run("releases a live mapping", func(t *testing.T) {
		f := openTempFile(t, []byte("0123456789"))
		mapped, err := MmapFile(f, 10)
		require.NoError(t, err)
		assert.NoError(t, MunmapFile(mapped))
	})

	t.Run("a slice that is not a mapping errors", func(t *testing.T) {
		assert.Error(t, MunmapFile(make([]byte, 16)))
	})
}
