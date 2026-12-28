//go:build !windows

package llm

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOpenDirectFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "f.bin")
	t.Run("a missing file cannot be read", func(t *testing.T) {
		_, _, err := openDirectFile(path, false)
		assert.Error(t, err)
	})
	t.Run("writes and reads back whole sectors", func(t *testing.T) {
		buf := alignedBytes(4096)
		buf[0], buf[4095] = 1, 2
		w, _, err := openDirectFile(path, true)
		require.NoError(t, err)
		_, err = w.WriteAt(buf, 0)
		require.NoError(t, err)
		require.NoError(t, w.Close())
		r, _, err := openDirectFile(path, false)
		require.NoError(t, err)
		defer r.Close()
		got := alignedBytes(4096)
		_, err = r.ReadAt(got, 0)
		require.NoError(t, err)
		assert.Equal(t, buf, got)
		st, err := os.Stat(path)
		require.NoError(t, err)
		assert.Equal(t, int64(4096), st.Size())
	})
}

func TestDiskFreeBytes(t *testing.T) {
	t.Run("a directory that exists, and one that does not", func(t *testing.T) {
		n, ok := diskFreeBytes(t.TempDir())
		assert.True(t, ok)
		assert.Positive(t, n)
		_, ok = diskFreeBytes(filepath.Join(t.TempDir(), "absent", "deeper"))
		assert.False(t, ok)
	})
}
