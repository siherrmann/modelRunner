package store

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestOpenManager(t *testing.T) {
	for _, name := range []string{"registry.json", "principals.json"} {
		t.Run("a damaged "+name+" is not replaced by an empty one", func(t *testing.T) {
			dir := t.TempDir()
			m, err := OpenManager(dir, testCfg())
			require.NoError(t, err)
			contextOf(t, m, "alice")
			require.NoError(t, m.Close())
			p := filepath.Join(dir, name)
			require.NoError(t, os.WriteFile(p, []byte("{cut"), 0o600))
			_, err = OpenManager(dir, testCfg())
			assert.Error(t, err)
			b, err := os.ReadFile(p)
			require.NoError(t, err)
			assert.Equal(t, "{cut", string(b))
		})
	}
}

func TestManager_Root(t *testing.T) {
	t.Run("the directory it was opened with", func(t *testing.T) {
		m, dir := open(t, testCfg())
		assert.Equal(t, dir, m.Root())
	})
}

func TestManager_userScope(t *testing.T) {
	t.Run("an invalid user name", func(t *testing.T) {
		m, _ := open(t, testCfg())
		_, err := m.userScope("../x", true)
		assert.ErrorIs(t, err, models.ErrDenied)
	})
}

func TestManager_principalScope(t *testing.T) {
	t.Run("a bad id", func(t *testing.T) {
		m, _ := open(t, testCfg())
		_, err := m.principalScope("nobody", true)
		assert.ErrorIs(t, err, models.ErrDenied)
	})
	t.Run("a closed manager", func(t *testing.T) {
		m, _ := open(t, testCfg())
		require.NoError(t, m.Close())
		_, err := m.principalScope("user:alice", true)
		assert.ErrorIs(t, err, models.ErrClosed)
	})
	t.Run("the least recently used store is closed and opens again with its blocks", func(t *testing.T) {
		cfg := testCfg()
		cfg.MaxOpenUser = 2
		m, _ := open(t, cfg)
		a := contextOf(t, m, "alice")
		ref, _, err := a.AddTo("", mkBlock(nil, 1, 4, 10), models.SourceMeta{Source: "s"})
		require.NoError(t, err)
		waitClock()
		b := contextOf(t, m, "bob")
		waitClock()
		contextOf(t, m, "carol")
		_, _, err = a.UserScope().Add(mkBlock(nil, 1, 4, 50), models.SourceMeta{Source: "s"})
		assert.ErrorIs(t, err, models.ErrClosed)
		assert.Same(t, b.UserScope(), contextOf(t, m, "bob").UserScope(), "bob was used later")
		_, err = contextOf(t, m, "alice").ReadBlock(ref)
		assert.NoError(t, err)
	})
}
