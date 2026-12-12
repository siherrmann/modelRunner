package safetensors

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newShardedDir writes two shards plus an index file and returns dir and index path.
func newShardedDir(t *testing.T) (string, string) {
	t.Helper()
	dir := t.TempDir()
	writeSafetensorsFile(t, dir, "model-00001-of-00002.safetensors", map[string]synthTensor{
		"tensor_a": {Dtype: "F32", Shape: []uint64{1}, Raw: f32Bytes(42)},
	})
	writeSafetensorsFile(t, dir, "model-00002-of-00002.safetensors", map[string]synthTensor{
		"tensor_b": {Dtype: "F32", Shape: []uint64{1}, Raw: f32Bytes(84)},
	})
	idx := IndexJSON{WeightMap: map[string]string{
		"tensor_a": "model-00001-of-00002.safetensors",
		"tensor_b": "model-00002-of-00002.safetensors",
	}}
	b, err := json.Marshal(idx)
	require.NoError(t, err)
	indexPath := filepath.Join(dir, "model.safetensors.index.json")
	require.NoError(t, os.WriteFile(indexPath, b, 0o644))
	return dir, indexPath
}

func TestParseIndexFile(t *testing.T) {
	t.Run("valid index", func(t *testing.T) {
		dir, indexPath := newShardedDir(t)
		mr, err := ParseIndexFile(indexPath)
		require.NoError(t, err)
		defer mr.Close()
		assert.Equal(t, dir, mr.baseDir)
		assert.Len(t, mr.weightMap, 2)
		assert.Empty(t, mr.readers, "shards are opened lazily")
	})
	t.Run("missing file", func(t *testing.T) {
		_, err := ParseIndexFile(filepath.Join(t.TempDir(), "nonexistent.index.json"))
		assert.ErrorContains(t, err, "failed to read")
	})
	t.Run("invalid json", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "i.json")
		require.NoError(t, os.WriteFile(p, []byte("{nope"), 0o644))
		_, err := ParseIndexFile(p)
		assert.ErrorContains(t, err, "unmarshal")
	})
}

func TestParseDir(t *testing.T) {
	t.Run("uses index file", func(t *testing.T) {
		dir, _ := newShardedDir(t)
		mr, err := ParseDir(dir)
		require.NoError(t, err)
		defer mr.Close()
		assert.True(t, mr.HasTensor("tensor_a"))
		assert.True(t, mr.HasTensor("tensor_b"))
	})
	t.Run("scans single file without index", func(t *testing.T) {
		dir := t.TempDir()
		writeSafetensorsFile(t, dir, "part1.safetensors", map[string]synthTensor{
			"x_weight": {Dtype: "F32", Shape: []uint64{1}, Raw: f32Bytes(100)},
		})
		mr, err := ParseDir(dir)
		require.NoError(t, err)
		defer mr.Close()
		v, err := mr.GetTensorFloat32("x_weight")
		require.NoError(t, err)
		assert.Equal(t, []float32{100}, v)
	})
	t.Run("falls back to scan when index is empty", func(t *testing.T) {
		dir := t.TempDir()
		writeSafetensorsFile(t, dir, "p.safetensors", map[string]synthTensor{"w": f32Zeros(1)})
		require.NoError(t, os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(`{"weight_map":{}}`), 0o644))
		mr, err := ParseDir(dir)
		require.NoError(t, err)
		defer mr.Close()
		assert.True(t, mr.HasTensor("w"))
	})
	t.Run("ignores subdirs and other files", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(dir, "sub.safetensors"), 0o755))
		require.NoError(t, os.WriteFile(filepath.Join(dir, "readme.txt"), []byte("x"), 0o644))
		_, err := ParseDir(dir)
		assert.ErrorContains(t, err, "no safetensors files")
	})
	t.Run("empty dir", func(t *testing.T) {
		_, err := ParseDir(t.TempDir())
		assert.Error(t, err)
	})
	t.Run("missing dir", func(t *testing.T) {
		_, err := ParseDir(filepath.Join(t.TempDir(), "nope"))
		assert.ErrorContains(t, err, "failed to read directory")
	})
	t.Run("corrupt shard", func(t *testing.T) {
		dir := t.TempDir()
		writeSafetensorsFile(t, dir, "a.safetensors", map[string]synthTensor{"w": f32Zeros(1)})
		require.NoError(t, os.WriteFile(filepath.Join(dir, "b.safetensors"), []byte{1, 2, 3, 4, 5, 6, 7, 8, 9}, 0o644))
		_, err := ParseDir(dir)
		assert.ErrorContains(t, err, "b.safetensors")
	})
}

func TestMultiReader_HasTensor(t *testing.T) {
	_, indexPath := newShardedDir(t)
	mr, err := ParseIndexFile(indexPath)
	require.NoError(t, err)
	defer mr.Close()
	t.Run("present", func(t *testing.T) { assert.True(t, mr.HasTensor("tensor_a")) })
	t.Run("absent", func(t *testing.T) { assert.False(t, mr.HasTensor("nonexistent")) })
}

func TestMultiReader_TensorNames(t *testing.T) {
	_, indexPath := newShardedDir(t)
	mr, err := ParseIndexFile(indexPath)
	require.NoError(t, err)
	defer mr.Close()
	assert.ElementsMatch(t, []string{"tensor_a", "tensor_b"}, mr.TensorNames())
}

func TestMultiReader_getReaderForFile(t *testing.T) {
	dir, indexPath := newShardedDir(t)
	mr, err := ParseIndexFile(indexPath)
	require.NoError(t, err)
	defer mr.Close()

	t.Run("opens lazily and caches", func(t *testing.T) {
		r1, err := mr.getReaderForFile("model-00001-of-00002.safetensors")
		require.NoError(t, err)
		r2, err := mr.getReaderForFile("model-00001-of-00002.safetensors")
		require.NoError(t, err)
		assert.Same(t, r1, r2)
		assert.Equal(t, filepath.Join(dir, "model-00001-of-00002.safetensors"), r1.FilePath())
	})
	t.Run("missing shard", func(t *testing.T) {
		_, err := mr.getReaderForFile("absent.safetensors")
		assert.ErrorContains(t, err, "failed to parse shard")
	})
	t.Run("rejects path traversal and absolute names", func(t *testing.T) {
		abs := filepath.Join(dir, "model-00001-of-00002.safetensors")
		for _, name := range []string{"../model-00001-of-00002.safetensors", "a/../../x.safetensors", abs, ""} {
			_, err := mr.getReaderForFile(name)
			assert.ErrorContains(t, err, "invalid shard file name", name)
		}
	})
}

func TestMultiReader_GetTensorInfo(t *testing.T) {
	_, indexPath := newShardedDir(t)
	mr, err := ParseIndexFile(indexPath)
	require.NoError(t, err)
	defer mr.Close()

	t.Run("present", func(t *testing.T) {
		info, ok := mr.GetTensorInfo("tensor_b")
		require.True(t, ok)
		assert.Equal(t, "tensor_b", info.Name)
	})
	t.Run("not in index", func(t *testing.T) {
		_, ok := mr.GetTensorInfo("nonexistent")
		assert.False(t, ok)
	})
	t.Run("shard file missing", func(t *testing.T) {
		broken := &MultiReader{baseDir: t.TempDir(), weightMap: map[string]string{"w": "gone.safetensors"}, readers: map[string]*Reader{}}
		_, ok := broken.GetTensorInfo("w")
		assert.False(t, ok)
	})
}

func TestMultiReader_GetTensorFloat32(t *testing.T) {
	_, indexPath := newShardedDir(t)
	mr, err := ParseIndexFile(indexPath)
	require.NoError(t, err)
	defer mr.Close()

	t.Run("across shards", func(t *testing.T) {
		a, err := mr.GetTensorFloat32("tensor_a")
		require.NoError(t, err)
		assert.Equal(t, []float32{42}, a)
		b, err := mr.GetTensorFloat32("tensor_b")
		require.NoError(t, err)
		assert.Equal(t, []float32{84}, b)
	})
	t.Run("not in index", func(t *testing.T) {
		_, err := mr.GetTensorFloat32("nonexistent")
		assert.ErrorContains(t, err, "not found")
	})
	t.Run("shard file missing", func(t *testing.T) {
		broken := &MultiReader{baseDir: t.TempDir(), weightMap: map[string]string{"w": "gone.safetensors"}, readers: map[string]*Reader{}}
		_, err := broken.GetTensorFloat32("w")
		assert.ErrorContains(t, err, "failed to get shard")
	})
	t.Run("tensor listed but absent in shard", func(t *testing.T) {
		dir := t.TempDir()
		writeSafetensorsFile(t, dir, "s.safetensors", map[string]synthTensor{"other": f32Zeros(1)})
		m := &MultiReader{baseDir: dir, weightMap: map[string]string{"w": "s.safetensors"}, readers: map[string]*Reader{}}
		defer m.Close()
		_, err := m.GetTensorFloat32("w")
		assert.Error(t, err)
	})
}

func TestMultiReader_ReleasePageCache(t *testing.T) {
	_, indexPath := newShardedDir(t)
	mr, err := ParseIndexFile(indexPath)
	require.NoError(t, err)
	defer mr.Close()

	t.Run("no open shards", func(t *testing.T) {
		assert.NoError(t, mr.ReleasePageCache())
	})
	t.Run("with open shards", func(t *testing.T) {
		_, err := mr.GetTensorFloat32("tensor_a")
		require.NoError(t, err)
		assert.NoError(t, mr.ReleasePageCache())
	})
}

func TestMultiReader_Close(t *testing.T) {
	t.Run("closes open shards and resets", func(t *testing.T) {
		_, indexPath := newShardedDir(t)
		mr, err := ParseIndexFile(indexPath)
		require.NoError(t, err)
		_, err = mr.GetTensorFloat32("tensor_a")
		require.NoError(t, err)
		require.NotEmpty(t, mr.readers)
		assert.NoError(t, mr.Close())
		assert.Empty(t, mr.readers)
	})
	t.Run("no shards", func(t *testing.T) {
		mr := &MultiReader{readers: map[string]*Reader{}}
		assert.NoError(t, mr.Close())
	})
	t.Run("reopens after close", func(t *testing.T) {
		_, indexPath := newShardedDir(t)
		mr, err := ParseIndexFile(indexPath)
		require.NoError(t, err)
		require.NoError(t, mr.Close())
		v, err := mr.GetTensorFloat32("tensor_b")
		require.NoError(t, err)
		assert.Equal(t, []float32{84}, v)
		assert.NoError(t, mr.Close())
	})
}
