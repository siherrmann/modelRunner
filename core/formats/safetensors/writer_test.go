package safetensors

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestWriteFile(t *testing.T) {
	t.Run("round trip sorts entries by name", func(t *testing.T) {
		entries := []Entry{
			{Name: "b.tensor", DType: "F32", Shape: []int64{2}, Data: f32Bytes(3, 4)},
			{Name: "a.tensor", DType: "F32", Shape: []int64{2, 2}, Data: f32Bytes(1, 2, 3, 4)},
		}
		outPath := filepath.Join(t.TempDir(), "out.safetensors")
		require.NoError(t, WriteFile(outPath, entries))

		r, err := ParseFile(outPath)
		require.NoError(t, err)
		defer r.Close()

		aInfo, ok := r.GetTensorInfo("a.tensor")
		require.True(t, ok)
		assert.Equal(t, []uint64{2, 2}, aInfo.Dims)
		assert.Equal(t, f32Bytes(1, 2, 3, 4), aInfo.Data)
		assert.Equal(t, uint64(0), aInfo.Offset)

		bInfo, ok := r.GetTensorInfo("b.tensor")
		require.True(t, ok)
		assert.Equal(t, []uint64{2}, bInfo.Dims)
		assert.Equal(t, f32Bytes(3, 4), bInfo.Data)
		assert.Equal(t, uint64(16), bInfo.Offset)

		// input slice must not be reordered
		assert.Equal(t, "b.tensor", entries[0].Name)
	})
	t.Run("empty entries", func(t *testing.T) {
		outPath := filepath.Join(t.TempDir(), "empty.safetensors")
		require.NoError(t, WriteFile(outPath, nil))

		r, err := ParseFile(outPath)
		require.NoError(t, err)
		defer r.Close()
		assert.Empty(t, r.TensorNames())
	})
	t.Run("dtypes preserved", func(t *testing.T) {
		outPath := filepath.Join(t.TempDir(), "dt.safetensors")
		require.NoError(t, WriteFile(outPath, []Entry{
			{Name: "i8", DType: "I8", Shape: []int64{2}, Data: []byte{1, 2}},
			{Name: "bf", DType: "BF16", Shape: []int64{1}, Data: []byte{0x80, 0x3F}},
		}))
		r, err := ParseFile(outPath)
		require.NoError(t, err)
		defer r.Close()
		i8, _ := r.GetTensorInfo("i8")
		bf, _ := r.GetTensorInfo("bf")
		assert.Equal(t, uint32(TYPE_I_8), i8.Type)
		assert.Equal(t, uint32(TYPE_BF_16), bf.Type)
		vals, err := r.GetTensorFloat32("bf")
		require.NoError(t, err)
		assert.Equal(t, []float32{1}, vals)
	})
	t.Run("zero-length tensor", func(t *testing.T) {
		outPath := filepath.Join(t.TempDir(), "z.safetensors")
		require.NoError(t, WriteFile(outPath, []Entry{{Name: "z", DType: "F32", Shape: []int64{0}}}))
		r, err := ParseFile(outPath)
		require.NoError(t, err)
		defer r.Close()
		assert.True(t, r.HasTensor("z"))
	})
	t.Run("unwritable path", func(t *testing.T) {
		err := WriteFile(filepath.Join(t.TempDir(), "missing-dir", "x.safetensors"), nil)
		assert.Error(t, err)
	})
	t.Run("file is created", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "f.safetensors")
		require.NoError(t, WriteFile(p, nil))
		_, err := os.Stat(p)
		assert.NoError(t, err)
	})
}
