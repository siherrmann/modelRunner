package gguf

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// writeSplit writes a model of two files and returns their paths.
func writeSplit(t *testing.T, tensors uint64, second string) (first, other string) {
	t.Helper()
	dir := t.TempDir()
	first, other = filepath.Join(dir, "m-00001-of-00002.gguf"), filepath.Join(dir, "m-00002-of-00002.gguf")
	require.NoError(t, os.WriteFile(first, createSyntheticGGUF(t, map[string]any{"general.architecture": "llama", "split.no": uint16(0), "split.count": uint16(2), "split.tensors.count": tensors},
		[]syntheticTensor{{Name: "a", Dims: []uint64{2}, Data: f32Bytes(1, 2)}}), 0o644))
	require.NoError(t, os.WriteFile(other, createSyntheticGGUF(t, map[string]any{"split.no": uint16(1), "split.count": uint16(2)},
		[]syntheticTensor{{Name: second, Dims: []uint64{2}, Data: f32Bytes(3, 4)}}), 0o644))
	return first, other
}

func TestReader_openParts(t *testing.T) {
	t.Run("the first file shows the tensors of all", func(t *testing.T) {
		first, _ := writeSplit(t, 2, "b")
		r, err := ParseFile(first)
		require.NoError(t, err)
		require.Len(t, r.tensorList, 2)
		for name, want := range map[string][]byte{"a": f32Bytes(1, 2), "b": f32Bytes(3, 4)} {
			assert.Equal(t, want, r.Tensors()[name].Data)
			got := make([]byte, 4)
			ok, err := r.ReadTensorAt(name, 4, got)
			require.NoError(t, err)
			assert.True(t, ok)
			assert.Equal(t, want[4:], got)
		}
		_, inFile := r.TensorFileOffset("a")
		assert.True(t, inFile)
		_, inFile = r.TensorFileOffset("b")
		assert.False(t, inFile, "an offset in another file")
		require.NoError(t, r.ReleasePageCache())
		require.NoError(t, r.Close())
	})
	t.Run("opened at a later file", func(t *testing.T) {
		_, other := writeSplit(t, 2, "b")
		_, err := ParseFile(other)
		assert.ErrorContains(t, err, "part 2 of a split model")
	})
	t.Run("a missing file", func(t *testing.T) {
		first, other := writeSplit(t, 2, "b")
		require.NoError(t, os.Remove(other))
		_, err := ParseFile(first)
		assert.ErrorContains(t, err, "part 2 of 2")
	})
	t.Run("a renamed file", func(t *testing.T) {
		first, _ := writeSplit(t, 2, "b")
		renamed := filepath.Join(filepath.Dir(first), "m.gguf")
		require.NoError(t, os.Rename(first, renamed))
		_, err := ParseFile(renamed)
		assert.ErrorContains(t, err, "not named")
	})
	t.Run("a tensor in both files", func(t *testing.T) {
		first, _ := writeSplit(t, 2, "a")
		_, err := ParseFile(first)
		assert.ErrorContains(t, err, `repeats tensor "a"`)
	})
	t.Run("a wrong number of tensors", func(t *testing.T) {
		first, _ := writeSplit(t, 3, "b")
		_, err := ParseFile(first)
		assert.ErrorContains(t, err, "hold 2 tensors, not 3")
	})
}

func TestReader_JoinDraft(t *testing.T) {
	write := func(meta map[string]any, tensors ...string) string {
		path := filepath.Join(t.TempDir(), "x.gguf")
		all := map[string]any{"general.architecture": "nemochonk", "nemochonk.embedding_length": uint32(8), "nemochonk.vocab_size": uint32(4)}
		for k, v := range meta {
			all[k] = v
		}
		var ts []syntheticTensor
		for i, name := range tensors {
			ts = append(ts, syntheticTensor{Name: name, Dims: []uint64{1}, Data: f32Bytes(float32(i))})
		}
		require.NoError(t, os.WriteFile(path, createSyntheticGGUF(t, all, ts), 0o644))
		return path
	}
	blocks := func(n, draft int) map[string]any {
		return map[string]any{"nemochonk.block_count": uint32(n), "nemochonk.nextn_predict_layers": uint32(draft)}
	}
	open := func(t *testing.T) *Reader {
		r, err := ParseFile(write(map[string]any{"nemochonk.block_count": uint32(2)}, "blk.0.a", "blk.1.a", "output.weight"))
		require.NoError(t, err)
		t.Cleanup(func() { _ = r.Close() })
		return r
	}
	t.Run("the blocks behind the model and their number", func(t *testing.T) {
		r := open(t)
		require.NoError(t, r.JoinDraft(write(blocks(3, 1), "output.weight", "blk.2.a")))
		assert.Len(t, r.tensorList, 4)
		assert.Equal(t, f32Bytes(1), r.Tensors()["blk.2.a"].Data)
		assert.Equal(t, f32Bytes(2), r.Tensors()["output.weight"].Data, "the model's own")
		cfg := NewGGUFExtractor(r).GetModelConfig()
		assert.Equal(t, [2]uint32{3, 1}, [2]uint32{cfg.BlockCount, cfg.DraftLayers})
		assert.Equal(t, 2, cfg.Trunk())
		assert.Equal(t, []int{0, 1}, cfg.Visits())
	})
	for name, c := range map[string]struct {
		meta map[string]any
		want string
	}{
		"of a model of another length": {blocks(5, 1), "the model has 2 layers"},
		"no draft layers":              {blocks(2, 0), "0 draft layers"},
		"of another architecture":      {map[string]any{"general.architecture": "llama"}, "architecture"},
		"of another width":             {map[string]any{"nemochonk.block_count": uint32(3), "nemochonk.nextn_predict_layers": uint32(1), "nemochonk.embedding_length": uint32(16)}, "embedding_length 16"},
	} {
		t.Run(name, func(t *testing.T) {
			assert.ErrorContains(t, open(t).JoinDraft(write(c.meta, "blk.2.a")), c.want)
		})
	}
	t.Run("no such file", func(t *testing.T) {
		assert.ErrorContains(t, open(t).JoinDraft("missing.gguf"), "draft head")
	})
	t.Run("refuses a tensor the model already has", func(t *testing.T) {
		r, err := ParseFile(write(map[string]any{"nemochonk.block_count": uint32(2)}, "blk.0.a", "blk.2.a"))
		require.NoError(t, err)
		t.Cleanup(func() { _ = r.Close() })
		assert.ErrorContains(t, r.JoinDraft(write(blocks(3, 1), "blk.2.a")), "the model already has blk.2.a")
	})
}
