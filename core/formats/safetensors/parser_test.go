package safetensors

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newTestReader(t *testing.T) *Reader {
	t.Helper()
	buf := createSyntheticSafetensors(t, map[string]synthTensor{
		"weight_f32": {Dtype: "F32", Shape: []uint64{2, 2}, Raw: f32Bytes(1, 2, 3, 4)},
		"empty":      {Dtype: "F32", Shape: []uint64{0}, Raw: nil},
		"f8":         {Dtype: "F8_E4M3", Shape: []uint64{2}, Raw: []byte{0, 0}},
	})
	r, err := ParseBytes(buf)
	require.NoError(t, err)
	return r
}

func TestReader_FilePath(t *testing.T) {
	t.Run("nil reader", func(t *testing.T) {
		var r *Reader
		assert.Equal(t, "", r.FilePath())
	})
	t.Run("bytes reader has no path", func(t *testing.T) {
		assert.Equal(t, "", newTestReader(t).FilePath())
	})
	t.Run("file reader", func(t *testing.T) {
		p := writeSafetensorsFile(t, t.TempDir(), "m.safetensors", map[string]synthTensor{"a": f32Zeros(1)})
		r, err := ParseFile(p)
		require.NoError(t, err)
		defer r.Close()
		assert.Equal(t, p, r.FilePath())
	})
}

func TestParseFile(t *testing.T) {
	dir := t.TempDir()
	t.Run("valid file", func(t *testing.T) {
		p := writeSafetensorsFile(t, dir, "ok.safetensors", map[string]synthTensor{"t": f32Zeros(4)})
		r, err := ParseFile(p)
		require.NoError(t, err)
		defer r.Close()
		assert.True(t, r.HasTensor("t"))
	})
	t.Run("missing file", func(t *testing.T) {
		_, err := ParseFile(filepath.Join(dir, "nonexistent.safetensors"))
		assert.ErrorContains(t, err, "failed to open")
	})
	t.Run("corrupt file", func(t *testing.T) {
		p := filepath.Join(dir, "bad.safetensors")
		require.NoError(t, os.WriteFile(p, []byte{1, 2, 3, 4, 5, 6, 7, 8, 9}, 0o644))
		_, err := ParseFile(p)
		assert.Error(t, err)
	})
	t.Run("empty file", func(t *testing.T) {
		p := filepath.Join(dir, "empty.safetensors")
		require.NoError(t, os.WriteFile(p, nil, 0o644))
		_, err := ParseFile(p)
		assert.Error(t, err)
	})
}

func TestParseFileWithDirectDisk(t *testing.T) {
	dir := t.TempDir()
	p := writeSafetensorsFile(t, dir, "m.safetensors", map[string]synthTensor{
		"t": {Dtype: "F32", Shape: []uint64{2}, Raw: f32Bytes(5, 6)},
	})
	for _, direct := range []bool{false, true} {
		name := "mmap"
		if direct {
			name = "direct disk"
		}
		t.Run(name, func(t *testing.T) {
			r, err := ParseFileWithDirectDisk(p, direct)
			require.NoError(t, err)
			defer r.Close()
			vals, err := r.GetTensorFloat32("t")
			require.NoError(t, err)
			assert.Equal(t, []float32{5, 6}, vals)
		})
	}
	t.Run("missing file", func(t *testing.T) {
		_, err := ParseFileWithDirectDisk(filepath.Join(dir, "nope"), true)
		assert.Error(t, err)
	})
}

func TestParseBytes(t *testing.T) {
	t.Run("valid with metadata", func(t *testing.T) {
		buf := rawSafetensors([]byte(`{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`), f32Bytes(7))
		r, err := ParseBytes(buf)
		require.NoError(t, err)
		assert.Equal(t, map[string]string{"format": "pt"}, r.Metadata())
		assert.True(t, r.HasTensor("a"))
		info, _ := r.GetTensorInfo("a")
		assert.Equal(t, uint64(4), info.SizeInBytes)
		assert.Equal(t, uint32(TYPE_F_32), info.Type)
	})
	t.Run("too short", func(t *testing.T) {
		_, err := ParseBytes([]byte{1, 2, 3})
		assert.ErrorContains(t, err, "too short")
	})
	t.Run("header size exceeds file", func(t *testing.T) {
		buf := make([]byte, 16)
		binary.LittleEndian.PutUint64(buf, 1000)
		_, err := ParseBytes(buf)
		assert.ErrorContains(t, err, "exceeds")
	})
	t.Run("header size that wraps around", func(t *testing.T) {
		buf := make([]byte, 16)
		binary.LittleEndian.PutUint64(buf, math.MaxUint64-3)
		_, err := ParseBytes(buf)
		assert.ErrorContains(t, err, "exceeds")
	})
	t.Run("invalid json", func(t *testing.T) {
		buf := make([]byte, 16)
		binary.LittleEndian.PutUint64(buf[0:8], 8)
		copy(buf[8:], []byte("not_json"))
		_, err := ParseBytes(buf)
		assert.ErrorContains(t, err, "unmarshal")
	})
	t.Run("empty header object", func(t *testing.T) {
		r, err := ParseBytes(rawSafetensors([]byte(`{}`), nil))
		require.NoError(t, err)
		assert.Empty(t, r.TensorNames())
	})
}

func TestReader_ReleasePageCache(t *testing.T) {
	t.Run("nil reader", func(t *testing.T) {
		var r *Reader
		assert.NoError(t, r.ReleasePageCache())
	})
	t.Run("empty data", func(t *testing.T) {
		assert.NoError(t, (&Reader{}).ReleasePageCache())
	})
	t.Run("in-memory data stays untouched", func(t *testing.T) {
		data := bytes.Repeat([]byte{7}, 1<<20) // large enough to be page aligned
		assert.NoError(t, (&Reader{data: data}).ReleasePageCache())
		assert.Equal(t, bytes.Repeat([]byte{7}, 1<<20), data)
	})
	t.Run("with data", func(t *testing.T) {
		assert.NoError(t, newTestReader(t).ReleasePageCache())
	})
}

func TestReader_Close(t *testing.T) {
	t.Run("bytes reader", func(t *testing.T) {
		assert.NoError(t, newTestReader(t).Close())
	})
	t.Run("file reader and double close", func(t *testing.T) {
		p := writeSafetensorsFile(t, t.TempDir(), "m.safetensors", map[string]synthTensor{"a": f32Zeros(1)})
		r, err := ParseFile(p)
		require.NoError(t, err)
		assert.NoError(t, r.Close())
		assert.Nil(t, r.file)
		assert.NoError(t, r.Close())
	})
}

func TestReader_parseHeaders(t *testing.T) {
	parse := func(header string, payload []byte) error {
		_, err := ParseBytes(rawSafetensors([]byte(header), payload))
		return err
	}
	t.Run("data_offsets wrong length", func(t *testing.T) {
		err := parse(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0]}}`, f32Bytes(1))
		assert.ErrorContains(t, err, "invalid data_offsets")
	})
	t.Run("offsets out of bounds", func(t *testing.T) {
		err := parse(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,400]}}`, f32Bytes(1))
		assert.ErrorContains(t, err, "out of bounds")
	})
	t.Run("offsets that wrap around", func(t *testing.T) {
		err := parse(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[18446744073709551612,18446744073709551615]}}`, f32Bytes(1))
		assert.ErrorContains(t, err, "out of bounds")
	})
	t.Run("shape that does not fit the data", func(t *testing.T) {
		err := parse(`{"a":{"dtype":"F32","shape":[1000000,1000000],"data_offsets":[0,4]}}`, f32Bytes(1))
		assert.ErrorContains(t, err, "does not fit")
	})
	t.Run("shape that overflows", func(t *testing.T) {
		err := parse(`{"a":{"dtype":"F32","shape":[2147483647,2147483647,2147483647],"data_offsets":[0,4]}}`, f32Bytes(1))
		assert.ErrorContains(t, err, "too many elements")
	})
	t.Run("start greater than end", func(t *testing.T) {
		err := parse(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}`, f32Bytes(1, 2))
		assert.ErrorContains(t, err, "out of bounds")
	})
	t.Run("unparsable tensor entry is skipped", func(t *testing.T) {
		r, err := ParseBytes(rawSafetensors([]byte(`{"a":"junk","b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`), f32Bytes(1)))
		require.NoError(t, err)
		assert.False(t, r.HasTensor("a"))
		assert.True(t, r.HasTensor("b"))
	})
	t.Run("invalid metadata ignored", func(t *testing.T) {
		r, err := ParseBytes(rawSafetensors([]byte(`{"__metadata__":[1,2]}`), nil))
		require.NoError(t, err)
		assert.Empty(t, r.Metadata())
	})
	t.Run("tensor list and offsets", func(t *testing.T) {
		r := newTestReader(t)
		assert.Len(t, r.tensorList, 3)
		assert.Equal(t, r.dataOffset, 8+r.headerSize)
	})
}

func TestMapDtypeToTypeID(t *testing.T) {
	cases := map[string]uint32{
		"F32": TYPE_F_32, "F16": TYPE_F_16, "BF16": TYPE_BF_16, "I8": TYPE_I_8,
		"I16": TYPE_I_16, "I32": TYPE_I_32, "I64": TYPE_I_64, "F64": TYPE_F_64,
		"U8": TYPE_U_8, "U16": TYPE_U_16, "U32": TYPE_U_32, "U64": TYPE_U_64,
		"BOOL": TYPE_BOOL, "F8_E4M3": TYPE_F_8_E_4_M_3, "F8_E5M2": TYPE_F_8_E_5_M_2,
		"UNKNOWN": TYPE_F_32, "": TYPE_F_32,
	}
	for dtype, want := range cases {
		t.Run("dtype "+dtype, func(t *testing.T) {
			assert.Equal(t, want, MapDtypeToTypeID(dtype))
		})
	}
}

func TestReader_HasTensor(t *testing.T) {
	r := newTestReader(t)
	t.Run("present", func(t *testing.T) { assert.True(t, r.HasTensor("weight_f32")) })
	t.Run("absent", func(t *testing.T) { assert.False(t, r.HasTensor("nonexistent")) })
}

func TestReader_TensorNames(t *testing.T) {
	t.Run("nil reader", func(t *testing.T) {
		var r *Reader
		assert.Nil(t, r.TensorNames())
	})
	t.Run("nil map", func(t *testing.T) {
		assert.Nil(t, (&Reader{}).TensorNames())
	})
	t.Run("names", func(t *testing.T) {
		assert.ElementsMatch(t, []string{"weight_f32", "empty", "f8"}, newTestReader(t).TensorNames())
	})
}

func TestReader_Tensors(t *testing.T) {
	r := newTestReader(t)
	assert.Len(t, r.Tensors(), 3)
	assert.Contains(t, r.Tensors(), "weight_f32")
}

func TestReader_Metadata(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		assert.Empty(t, newTestReader(t).Metadata())
	})
	t.Run("populated", func(t *testing.T) {
		r, err := ParseBytes(rawSafetensors([]byte(`{"__metadata__":{"k":"v"}}`), nil))
		require.NoError(t, err)
		assert.Equal(t, "v", r.Metadata()["k"])
	})
}

func TestReader_GetTensorInfo(t *testing.T) {
	r := newTestReader(t)
	t.Run("present", func(t *testing.T) {
		info, ok := r.GetTensorInfo("weight_f32")
		require.True(t, ok)
		assert.Equal(t, "weight_f32", info.Name)
		assert.Equal(t, []uint64{2, 2}, info.Dims)
		assert.Equal(t, uint64(16), info.SizeInBytes)
	})
	t.Run("absent", func(t *testing.T) {
		_, ok := r.GetTensorInfo("nope")
		assert.False(t, ok)
	})
}

func TestReader_GetTensorFloat32(t *testing.T) {
	r2, err2 := ParseBytes(createSyntheticSafetensors(t, map[string]synthTensor{
		"e4":    {Dtype: "F8_E4M3", Shape: []uint64{2}, Raw: []byte{0x38, 0xC0}},
		"e5":    {Dtype: "F8_E5M2", Shape: []uint64{2}, Raw: []byte{0x3C, 0xC0}},
		"e4bad": {Dtype: "F8_E4M3", Shape: []uint64{3}, Raw: []byte{0x38}},
	}))
	require.NoError(t, err2)
	bf := make([]byte, 4)
	binary.LittleEndian.PutUint16(bf[0:], Float32ToBF16(1.5))
	binary.LittleEndian.PutUint16(bf[2:], Float32ToBF16(-2))
	r, err := ParseBytes(createSyntheticSafetensors(t, map[string]synthTensor{
		"f32":  {Dtype: "F32", Shape: []uint64{2, 2}, Raw: f32Bytes(1, 2, 3, 4)},
		"bf16": {Dtype: "BF16", Shape: []uint64{2}, Raw: bf},
		"i8":   {Dtype: "I8", Shape: []uint64{2}, Raw: []byte{3, 0xFF}},
		"zero": {Dtype: "F32", Shape: []uint64{0}, Raw: nil},
		"f8":   {Dtype: "F8_E4M3", Shape: []uint64{2}, Raw: []byte{0, 0}},
		"bad":  {Dtype: "F32", Shape: []uint64{3}, Raw: f32Bytes(1)},
	}))
	require.NoError(t, err)

	t.Run("f32", func(t *testing.T) {
		v, err := r.GetTensorFloat32("f32")
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3, 4}, v)
	})
	t.Run("bf16", func(t *testing.T) {
		v, err := r.GetTensorFloat32("bf16")
		require.NoError(t, err)
		assert.Equal(t, []float32{1.5, -2}, v)
	})
	t.Run("int8", func(t *testing.T) {
		v, err := r.GetTensorFloat32("i8")
		require.NoError(t, err)
		assert.Len(t, v, 2)
	})
	t.Run("zero elements", func(t *testing.T) {
		v, err := r.GetTensorFloat32("zero")
		require.NoError(t, err)
		assert.Empty(t, v)
	})
	t.Run("not found", func(t *testing.T) {
		_, err := r.GetTensorFloat32("nonexistent")
		assert.ErrorContains(t, err, "not found")
	})
	t.Run("fp8 e4m3 and e5m2", func(t *testing.T) {
		v, err := r.GetTensorFloat32("f8")
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 0}, v)
		v, err = r2.GetTensorFloat32("e4")
		require.NoError(t, err)
		assert.Equal(t, []float32{1, -2}, v)
		v, err = r2.GetTensorFloat32("e5")
		require.NoError(t, err)
		assert.Equal(t, []float32{1, -2}, v)
	})
	t.Run("fp8 size mismatch", func(t *testing.T) {
		_, err := r2.GetTensorFloat32("e4bad")
		assert.ErrorContains(t, err, "size mismatch")
	})
	t.Run("size mismatch", func(t *testing.T) {
		_, err := r.GetTensorFloat32("bad")
		assert.Error(t, err)
	})
}

func Test_unsafeSliceToBytes(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		assert.Nil(t, unsafeSliceToBytes(nil))
	})
	t.Run("aliases memory", func(t *testing.T) {
		s := []float32{1, 2}
		b := unsafeSliceToBytes(s)
		require.Len(t, b, 8)
		assert.Equal(t, f32Bytes(1, 2), b)
		b[0], b[1], b[2], b[3] = 0, 0, 0, 0
		assert.Equal(t, float32(0), s[0])
	})
}

func TestBF16ToFloat32(t *testing.T) {
	assert.Equal(t, float32(1), BF16ToFloat32(0x3F80))
	assert.Equal(t, float32(-2), BF16ToFloat32(0xC000))
	assert.Equal(t, float32(0), BF16ToFloat32(0))
	assert.True(t, math.IsInf(float64(BF16ToFloat32(0x7F80)), 1))
}

func TestFloat32ToBF16(t *testing.T) {
	assert.Equal(t, uint16(0x3F80), Float32ToBF16(1))
	assert.Equal(t, uint16(0xC000), Float32ToBF16(-2))
	assert.Equal(t, float32(1), BF16ToFloat32(Float32ToBF16(1)))
}

func TestF8E4M3ToFloat32(t *testing.T) {
	t.Run("zero", func(t *testing.T) { assert.Equal(t, float32(0), F8E4M3ToFloat32(0x00)) })
	t.Run("negative zero", func(t *testing.T) { assert.True(t, math.Signbit(float64(F8E4M3ToFloat32(0x80)))) })
	t.Run("one", func(t *testing.T) { assert.Equal(t, float32(1), F8E4M3ToFloat32(0x38)) })
	t.Run("negative one", func(t *testing.T) { assert.Equal(t, float32(-1), F8E4M3ToFloat32(0xB8)) })
	t.Run("two", func(t *testing.T) { assert.Equal(t, float32(2), F8E4M3ToFloat32(0x40)) })
	t.Run("subnormals continue the smallest normal", func(t *testing.T) {
		assert.Equal(t, float32(math.Ldexp(1, -9)), F8E4M3ToFloat32(0x01))
		assert.Equal(t, float32(-7*math.Ldexp(1, -9)), F8E4M3ToFloat32(0x87))
		assert.Equal(t, float32(math.Ldexp(1, -6)), F8E4M3ToFloat32(0x08), "the smallest normal is one step above 0x07")
	})
	t.Run("nan", func(t *testing.T) {
		assert.True(t, math.IsNaN(float64(F8E4M3ToFloat32(0x7F))))
		assert.True(t, math.IsNaN(float64(F8E4M3ToFloat32(0xFF))))
	})
}

func TestF8E5M2ToFloat32(t *testing.T) {
	t.Run("zero", func(t *testing.T) { assert.Equal(t, float32(0), F8E5M2ToFloat32(0x00)) })
	t.Run("negative zero", func(t *testing.T) { assert.True(t, math.Signbit(float64(F8E5M2ToFloat32(0x80)))) })
	t.Run("one", func(t *testing.T) { assert.Equal(t, float32(1), F8E5M2ToFloat32(0x3C)) })
	t.Run("negative two", func(t *testing.T) { assert.Equal(t, float32(-2), F8E5M2ToFloat32(0xC0)) })
	t.Run("subnormals continue the smallest normal", func(t *testing.T) {
		assert.Equal(t, float32(math.Ldexp(1, -16)), F8E5M2ToFloat32(0x01))
		assert.Equal(t, float32(-3*math.Ldexp(1, -16)), F8E5M2ToFloat32(0x83))
		assert.Equal(t, float32(math.Ldexp(1, -14)), F8E5M2ToFloat32(0x04))
	})
	t.Run("infinity", func(t *testing.T) {
		assert.True(t, math.IsInf(float64(F8E5M2ToFloat32(0x7C)), 1))
		assert.True(t, math.IsInf(float64(F8E5M2ToFloat32(0xFC)), -1))
	})
	t.Run("nan", func(t *testing.T) { assert.True(t, math.IsNaN(float64(F8E5M2ToFloat32(0x7D)))) })
}
