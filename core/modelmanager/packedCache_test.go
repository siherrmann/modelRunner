package modelmanager

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDefaultPackedCacheDir(t *testing.T) {
	t.Run("the folder coder/packed in the user cache dir", func(t *testing.T) {
		base, err := os.UserCacheDir()
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(base, "coder", "packed"), DefaultPackedCacheDir())
	})
	t.Run("a machine without a user cache dir has none", func(t *testing.T) {
		for _, k := range []string{"HOME", "XDG_CACHE_HOME", "LocalAppData"} {
			t.Setenv(k, "")
		}
		assert.Empty(t, DefaultPackedCacheDir())
	})
}
