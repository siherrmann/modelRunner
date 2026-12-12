package llm

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_packedCache(t *testing.T) {
	model := filepath.Join(t.TempDir(), "model.gguf")
	require.NoError(t, os.WriteFile(model, []byte("weights"), 0o644))

	t.Run("an empty directory disables the cache", func(t *testing.T) {
		path, key := packedCache("", model, "q4_k", 3)
		assert.Empty(t, path)
		assert.Empty(t, key)
	})
	t.Run("a missing checkpoint disables the cache", func(t *testing.T) {
		path, key := packedCache(t.TempDir(), filepath.Join(t.TempDir(), "absent.gguf"), "q4_k", 3)
		assert.Empty(t, path)
		assert.Empty(t, key)
	})
	t.Run("a directory that cannot be created disables the cache", func(t *testing.T) {
		blocker := filepath.Join(t.TempDir(), "file")
		require.NoError(t, os.WriteFile(blocker, nil, 0o644))
		path, key := packedCache(filepath.Join(blocker, "sub"), model, "q4_k", 3)
		assert.Empty(t, path)
		assert.Empty(t, key)
	})
	t.Run("the file lives in the directory and is named by a hash", func(t *testing.T) {
		dir := t.TempDir()
		path, key := packedCache(dir, model, "q4_k", 3)
		require.NotEmpty(t, path)
		assert.Equal(t, dir, filepath.Dir(path))
		assert.True(t, strings.HasPrefix(filepath.Base(path), "gpuer-packed-"))
		assert.True(t, strings.HasSuffix(path, ".bin"))
		assert.True(t, strings.HasPrefix(key, "v1|"))
	})
	t.Run("the directory is created on demand", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "a", "b")
		path, _ := packedCache(dir, model, "q4_k", 3)
		require.NotEmpty(t, path)
		st, err := os.Stat(dir)
		require.NoError(t, err)
		assert.True(t, st.IsDir())
	})
	t.Run("the same inputs give the same name and key", func(t *testing.T) {
		dir := t.TempDir()
		p1, k1 := packedCache(dir, model, "q4_k", 3)
		p2, k2 := packedCache(dir, model, "q4_k", 3)
		assert.Equal(t, p1, p2)
		assert.Equal(t, k1, k2)
	})
	t.Run("quantization and residency floor change the file", func(t *testing.T) {
		dir := t.TempDir()
		base, _ := packedCache(dir, model, "q4_k", 3)
		q, _ := packedCache(dir, model, "q8_0", 3)
		n, _ := packedCache(dir, model, "q4_k", 4)
		assert.NotEqual(t, base, q)
		assert.NotEqual(t, base, n)
		assert.NotEqual(t, q, n)
	})
	t.Run("a changed checkpoint changes the file", func(t *testing.T) {
		dir := t.TempDir()
		before, _ := packedCache(dir, model, "q4_k", 3)
		require.NoError(t, os.WriteFile(model, []byte("different weights"), 0o644))
		require.NoError(t, os.Chtimes(model, time.Now(), time.Now().Add(time.Hour)))
		after, _ := packedCache(dir, model, "q4_k", 3)
		assert.NotEqual(t, before, after)
	})
	t.Run("the key names the executable", func(t *testing.T) {
		_, key := packedCache(t.TempDir(), model, "q4_k", 3)
		exe, err := os.Executable()
		require.NoError(t, err)
		assert.Contains(t, key, filepath.Base(exe))
	})
}
