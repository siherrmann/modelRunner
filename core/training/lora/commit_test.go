package lora

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAdapter_Commit(t *testing.T) {
	// tempDir points os.TempDir at a fresh test directory, so the commit's
	// scratch file stays under t.TempDir and its removal can be checked.
	tempDir := func(t *testing.T) string {
		t.Helper()
		dir := t.TempDir()
		t.Setenv("TMPDIR", dir)
		t.Setenv("TMP", dir)
		t.Setenv("TEMP", dir)
		return dir
	}
	t.Run("stores a checkpoint and removes the scratch file", func(t *testing.T) {
		tmp := tempDir(t)
		st, err := adapter.Open(t.TempDir())
		require.NoError(t, err)
		_, ad := trained(t)
		c, err := ad.Commit(st, adapter.Checkpoint{Base: "toy", Note: "first"}, nil)
		require.NoError(t, err)
		assert.Equal(t, "toy", c.Base)
		assert.Equal(t, 2, c.Rank)
		assert.Equal(t, 4.0, c.Alpha)
		f, _, err := st.Open(c.ID)
		require.NoError(t, err)
		assert.Equal(t, "toy", f.Meta["base"], "the base is written into the file")
		left, err := os.ReadDir(tmp)
		require.NoError(t, err)
		assert.Empty(t, left)
	})
	t.Run("keeps the extra metadata", func(t *testing.T) {
		tempDir(t)
		st, err := adapter.Open(t.TempDir())
		require.NoError(t, err)
		_, ad := trained(t)
		c, err := ad.Commit(st, adapter.Checkpoint{Base: "toy"}, Meta{"step": "3"})
		require.NoError(t, err)
		f, _, err := st.Open(c.ID)
		require.NoError(t, err)
		assert.Equal(t, "3", f.Meta["step"])
	})
	t.Run("the store refuses a checkpoint without a base", func(t *testing.T) {
		tempDir(t)
		st, err := adapter.Open(t.TempDir())
		require.NoError(t, err)
		_, ad := trained(t)
		_, err = ad.Commit(st, adapter.Checkpoint{}, nil)
		assert.Error(t, err)
	})
	t.Run("no temporary directory", func(t *testing.T) {
		dir := filepath.Join(tempDir(t), "missing")
		t.Setenv("TMPDIR", dir)
		t.Setenv("TMP", dir)
		t.Setenv("TEMP", dir)
		st, err := adapter.Open(t.TempDir())
		require.NoError(t, err)
		_, ad := trained(t)
		_, err = ad.Commit(st, adapter.Checkpoint{Base: "toy"}, nil)
		assert.Error(t, err)
	})
}
