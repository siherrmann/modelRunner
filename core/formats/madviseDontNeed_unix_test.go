//go:build darwin || linux

package formats

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAdviseDontNeed(t *testing.T) {
	t.Run("empty slice is a no-op", func(t *testing.T) {
		assert.NoError(t, AdviseDontNeed(nil))
		assert.NoError(t, AdviseDontNeed([]byte{}))
	})

	t.Run("advises the kernel on a real mmap'd region without error", func(t *testing.T) {
		tmpDir := t.TempDir()
		filePath := filepath.Join(tmpDir, "test_madvise.bin")
		data := make([]byte, os.Getpagesize()*2)
		for i := range data {
			data[i] = byte(i)
		}
		require.NoError(t, os.WriteFile(filePath, data, 0644))

		f, err := os.Open(filePath)
		require.NoError(t, err)
		defer f.Close()

		mapped, err := MmapFile(f, int64(len(data)))
		require.NoError(t, err)
		defer MunmapFile(mapped)

		assert.NoError(t, AdviseDontNeed(mapped))

		assert.Equal(t, data, mapped)
	})
}
