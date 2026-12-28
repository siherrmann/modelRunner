package gguf

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// rawHeader builds a bare GGUF header with the given counts.
func rawHeader(version uint32, tensorCount, metaCount uint64) *bytes.Buffer {
	b := new(bytes.Buffer)
	_ = binary.Write(b, binary.LittleEndian, uint32(0x46554747))
	_ = binary.Write(b, binary.LittleEndian, version)
	_ = binary.Write(b, binary.LittleEndian, tensorCount)
	_ = binary.Write(b, binary.LittleEndian, metaCount)
	return b
}

func TestBinaryReader_ReadByte(t *testing.T) {
	t.Run("reads and advances", func(t *testing.T) {
		r := &binaryReader{data: []byte{1, 2}, order: binary.LittleEndian}
		b, err := r.ReadByte()
		require.NoError(t, err)
		assert.Equal(t, byte(1), b)
		b, err = r.ReadByte()
		require.NoError(t, err)
		assert.Equal(t, byte(2), b)
		assert.Equal(t, 2, r.offset)
	})
	t.Run("EOF", func(t *testing.T) {
		r := &binaryReader{data: []byte{1}, offset: 1, order: binary.LittleEndian}
		_, err := r.ReadByte()
		assert.ErrorIs(t, err, io.ErrUnexpectedEOF)
	})
}

func TestBinaryReader_ReadBytes(t *testing.T) {
	t.Run("reads slice", func(t *testing.T) {
		r := &binaryReader{data: []byte{1, 2, 3, 4}, offset: 1, order: binary.LittleEndian}
		b, err := r.ReadBytes(2)
		require.NoError(t, err)
		assert.Equal(t, []byte{2, 3}, b)
		assert.Equal(t, 3, r.offset)
	})
	t.Run("zero length", func(t *testing.T) {
		r := &binaryReader{data: []byte{1}, order: binary.LittleEndian}
		b, err := r.ReadBytes(0)
		require.NoError(t, err)
		assert.Empty(t, b)
	})
	t.Run("too many bytes", func(t *testing.T) {
		r := &binaryReader{data: []byte{1, 2}, order: binary.LittleEndian}
		_, err := r.ReadBytes(3)
		assert.ErrorIs(t, err, io.ErrUnexpectedEOF)
		assert.Equal(t, 0, r.offset)
	})
}

func TestBinaryReader_ReadUint16(t *testing.T) {
	t.Run("little endian", func(t *testing.T) {
		r := &binaryReader{data: []byte{0x34, 0x12}, order: binary.LittleEndian}
		v, err := r.ReadUint16()
		require.NoError(t, err)
		assert.Equal(t, uint16(0x1234), v)
	})
	t.Run("big endian", func(t *testing.T) {
		r := &binaryReader{data: []byte{0x12, 0x34}, order: binary.BigEndian}
		v, err := r.ReadUint16()
		require.NoError(t, err)
		assert.Equal(t, uint16(0x1234), v)
	})
	t.Run("EOF", func(t *testing.T) {
		r := &binaryReader{data: []byte{1}, order: binary.LittleEndian}
		_, err := r.ReadUint16()
		assert.ErrorIs(t, err, io.ErrUnexpectedEOF)
	})
}

func TestBinaryReader_ReadUint32(t *testing.T) {
	t.Run("little endian", func(t *testing.T) {
		r := &binaryReader{data: []byte{4, 3, 2, 1}, order: binary.LittleEndian}
		v, err := r.ReadUint32()
		require.NoError(t, err)
		assert.Equal(t, uint32(0x01020304), v)
		assert.Equal(t, 4, r.offset)
	})
	t.Run("big endian", func(t *testing.T) {
		r := &binaryReader{data: []byte{1, 2, 3, 4}, order: binary.BigEndian}
		v, err := r.ReadUint32()
		require.NoError(t, err)
		assert.Equal(t, uint32(0x01020304), v)
	})
	t.Run("EOF", func(t *testing.T) {
		r := &binaryReader{data: []byte{1, 2, 3}, order: binary.LittleEndian}
		_, err := r.ReadUint32()
		assert.ErrorIs(t, err, io.ErrUnexpectedEOF)
	})
}

func TestBinaryReader_ReadUint64(t *testing.T) {
	t.Run("little endian", func(t *testing.T) {
		d := make([]byte, 8)
		binary.LittleEndian.PutUint64(d, 0x0102030405060708)
		r := &binaryReader{data: d, order: binary.LittleEndian}
		v, err := r.ReadUint64()
		require.NoError(t, err)
		assert.Equal(t, uint64(0x0102030405060708), v)
		assert.Equal(t, 8, r.offset)
	})
	t.Run("big endian", func(t *testing.T) {
		d := make([]byte, 8)
		binary.BigEndian.PutUint64(d, 42)
		r := &binaryReader{data: d, order: binary.BigEndian}
		v, err := r.ReadUint64()
		require.NoError(t, err)
		assert.Equal(t, uint64(42), v)
	})
	t.Run("EOF", func(t *testing.T) {
		r := &binaryReader{data: make([]byte, 7), order: binary.LittleEndian}
		_, err := r.ReadUint64()
		assert.ErrorIs(t, err, io.ErrUnexpectedEOF)
	})
}

func TestBinaryReader_ReadFloat32(t *testing.T) {
	t.Run("value", func(t *testing.T) {
		r := &binaryReader{data: f32Bytes(1.5), order: binary.LittleEndian}
		v, err := r.ReadFloat32()
		require.NoError(t, err)
		assert.Equal(t, float32(1.5), v)
	})
	t.Run("EOF", func(t *testing.T) {
		r := &binaryReader{data: []byte{1}, order: binary.LittleEndian}
		_, err := r.ReadFloat32()
		assert.ErrorIs(t, err, io.ErrUnexpectedEOF)
	})
}

func TestBinaryReader_ReadFloat64(t *testing.T) {
	t.Run("value", func(t *testing.T) {
		d := make([]byte, 8)
		binary.LittleEndian.PutUint64(d, math.Float64bits(-2.25))
		r := &binaryReader{data: d, order: binary.LittleEndian}
		v, err := r.ReadFloat64()
		require.NoError(t, err)
		assert.Equal(t, -2.25, v)
	})
	t.Run("EOF", func(t *testing.T) {
		r := &binaryReader{data: []byte{1, 2}, order: binary.LittleEndian}
		_, err := r.ReadFloat64()
		assert.ErrorIs(t, err, io.ErrUnexpectedEOF)
	})
}

func TestBinaryReader_ReadString(t *testing.T) {
	enc := func(s string) []byte {
		b := new(bytes.Buffer)
		writeGGUFString(b, s)
		return b.Bytes()
	}
	t.Run("reads string", func(t *testing.T) {
		r := &binaryReader{data: enc("hello"), order: binary.LittleEndian}
		s, err := r.ReadString(r)
		require.NoError(t, err)
		assert.Equal(t, "hello", s)
	})
	t.Run("empty string", func(t *testing.T) {
		r := &binaryReader{data: enc(""), order: binary.LittleEndian}
		s, err := r.ReadString(r)
		require.NoError(t, err)
		assert.Equal(t, "", s)
	})
	t.Run("reads from the passed reader", func(t *testing.T) {
		other := &binaryReader{data: enc("abc"), order: binary.LittleEndian}
		r := &binaryReader{order: binary.LittleEndian}
		s, err := r.ReadString(other)
		require.NoError(t, err)
		assert.Equal(t, "abc", s)
	})
	t.Run("missing length", func(t *testing.T) {
		r := &binaryReader{data: []byte{1}, order: binary.LittleEndian}
		_, err := r.ReadString(r)
		assert.ErrorIs(t, err, io.ErrUnexpectedEOF)
	})
	t.Run("length too large", func(t *testing.T) {
		d := make([]byte, 8)
		binary.LittleEndian.PutUint64(d, 1024*1024+1)
		r := &binaryReader{data: d, order: binary.LittleEndian}
		_, err := r.ReadString(r)
		assert.ErrorContains(t, err, "too large")
	})
	t.Run("truncated payload", func(t *testing.T) {
		d := enc("hello")[:10]
		r := &binaryReader{data: d, order: binary.LittleEndian}
		_, err := r.ReadString(r)
		assert.ErrorIs(t, err, io.ErrUnexpectedEOF)
	})
}

func TestParseFile(t *testing.T) {
	t.Run("valid file", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "model.gguf")
		require.NoError(t, os.WriteFile(p, sampleGGUF(t), 0644))
		r, err := ParseFile(p)
		require.NoError(t, err)
		assert.True(t, r.HasTensor("token_embd.weight"))
		assert.NoError(t, r.Close())
	})
	t.Run("missing file", func(t *testing.T) {
		_, err := ParseFile(filepath.Join(t.TempDir(), "nope.gguf"))
		assert.ErrorContains(t, err, "failed to open file")
	})
	t.Run("garbage content", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "bad.gguf")
		require.NoError(t, os.WriteFile(p, make([]byte, 64), 0644))
		_, err := ParseFile(p)
		assert.ErrorContains(t, err, "invalid magic")
	})
}

func TestParseFileWithDirectDisk(t *testing.T) {
	t.Run("direct disk enabled", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "model.gguf")
		require.NoError(t, os.WriteFile(p, sampleGGUF(t), 0644))
		r, err := ParseFileWithDirectDisk(p, true)
		require.NoError(t, err)
		vals, err := r.GetTensorFloat32("token_embd.weight")
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3, 4}, vals)
		assert.NoError(t, r.Close())
	})
	t.Run("direct disk disabled", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "model.gguf")
		require.NoError(t, os.WriteFile(p, sampleGGUF(t), 0644))
		r, err := ParseFileWithDirectDisk(p, false)
		require.NoError(t, err)
		assert.NoError(t, r.Close())
	})
	t.Run("empty file", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "empty.gguf")
		require.NoError(t, os.WriteFile(p, nil, 0644))
		_, err := ParseFileWithDirectDisk(p, false)
		assert.ErrorContains(t, err, "file too short")
	})
	t.Run("missing file", func(t *testing.T) {
		_, err := ParseFileWithDirectDisk(filepath.Join(t.TempDir(), "nope"), false)
		assert.Error(t, err)
	})
}

func TestParseBytes(t *testing.T) {
	t.Run("valid", func(t *testing.T) {
		r, err := ParseBytes(sampleGGUF(t))
		require.NoError(t, err)
		assert.Len(t, r.Tensors(), 6)
		assert.Len(t, r.tensorList, 6)
		assert.Equal(t, uint32(3), r.version)
	})
	t.Run("too short", func(t *testing.T) {
		_, err := ParseBytes([]byte{0x47, 0x47, 0x55, 0x46})
		assert.ErrorContains(t, err, "file too short")
	})
	t.Run("nil input", func(t *testing.T) {
		_, err := ParseBytes(nil)
		assert.Error(t, err)
	})
	t.Run("bad magic", func(t *testing.T) {
		_, err := ParseBytes(make([]byte, 32))
		assert.ErrorContains(t, err, "invalid magic")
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
	t.Run("mapped file", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "model.gguf")
		require.NoError(t, os.WriteFile(p, sampleGGUF(t), 0644))
		r, err := ParseFile(p)
		require.NoError(t, err)
		defer r.Close()
		assert.NoError(t, r.ReleasePageCache())
	})
}

func TestReader_Close(t *testing.T) {
	t.Run("bytes reader", func(t *testing.T) {
		r, err := ParseBytes(sampleGGUF(t))
		require.NoError(t, err)
		assert.NoError(t, r.Close())
		assert.NotNil(t, r.data, "in-memory data is not owned by the reader")
	})
	t.Run("file reader releases resources", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "model.gguf")
		require.NoError(t, os.WriteFile(p, sampleGGUF(t), 0644))
		r, err := ParseFile(p)
		require.NoError(t, err)
		require.NoError(t, r.Close())
		assert.Nil(t, r.data)
		assert.Nil(t, r.file)
	})
	t.Run("double close", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "model.gguf")
		require.NoError(t, os.WriteFile(p, sampleGGUF(t), 0644))
		r, err := ParseFile(p)
		require.NoError(t, err)
		require.NoError(t, r.Close())
		assert.NoError(t, r.Close())
	})
	t.Run("already closed file handle", func(t *testing.T) {
		f, err := os.Open(os.Args[0])
		require.NoError(t, err)
		require.NoError(t, f.Close())
		r := &Reader{file: f}
		assert.ErrorContains(t, r.Close(), "errors closing reader")
	})
}

func TestReader_parseHeaders(t *testing.T) {
	str := func(b *bytes.Buffer, s string) { writeGGUFString(b, s) }
	u32 := func(b *bytes.Buffer, v uint32) { _ = binary.Write(b, binary.LittleEndian, v) }
	u64 := func(b *bytes.Buffer, v uint64) { _ = binary.Write(b, binary.LittleEndian, v) }

	t.Run("valid sample populates metadata and tensors", func(t *testing.T) {
		r := parseSynthetic(t, map[string]any{"a": uint32(1)}, []syntheticTensor{
			{Name: "t", Dims: []uint64{4}, Type: 0, Data: f32Bytes(1, 2, 3, 4)},
		})
		assert.Equal(t, uint32(3), r.version)
		assert.Equal(t, uint64(1), r.tensorCount)
		assert.Equal(t, uint64(1), r.metadataCount)
		assert.Equal(t, uint64(0), r.dataOffset%32)
		assert.Equal(t, MetadataValue{Type: 4, Value: uint32(1)}, r.metadata["a"])
		assert.Equal(t, f32Bytes(1, 2, 3, 4), r.tensors["t"].Data)
		assert.Equal(t, uint64(16), r.tensors["t"].SizeInBytes)
	})
	t.Run("shapes filled up to four dimensions lose the ones at the end", func(t *testing.T) {
		data := f32Bytes(1, 2, 3, 4)
		r := parseSynthetic(t, nil, []syntheticTensor{
			{Name: "matrix", Dims: []uint64{2, 2, 1, 1}, Data: data},
			{Name: "ones", Dims: []uint64{1, 1, 1, 1}, Data: data[:4]},
			{Name: "inner", Dims: []uint64{2, 1, 1, 2}, Data: data},
			{Name: "three", Dims: []uint64{2, 2, 1}, Data: data},
		})
		assert.Equal(t, []uint64{2, 2}, r.tensors["matrix"].Dims)
		assert.Equal(t, []uint64{1}, r.tensors["ones"].Dims)
		assert.Equal(t, []uint64{2, 1, 1, 2}, r.tensors["inner"].Dims)
		assert.Equal(t, []uint64{2, 2, 1}, r.tensors["three"].Dims)
	})
	t.Run("empty file with zero counts", func(t *testing.T) {
		r := &Reader{data: rawHeader(3, 0, 0).Bytes(), metadata: map[string]MetadataValue{}, tensors: map[string]TensorInfo{}}
		require.NoError(t, r.parseHeaders())
		assert.Empty(t, r.tensors)
		assert.Equal(t, uint64(32), r.dataOffset)
	})
	t.Run("version 2 accepted", func(t *testing.T) {
		r := &Reader{data: rawHeader(2, 0, 0).Bytes(), metadata: map[string]MetadataValue{}, tensors: map[string]TensorInfo{}}
		require.NoError(t, r.parseHeaders())
		assert.Equal(t, uint32(2), r.version)
	})
	t.Run("big endian file", func(t *testing.T) {
		b := new(bytes.Buffer)
		_ = binary.Write(b, binary.BigEndian, uint32(0x46554747))
		_ = binary.Write(b, binary.BigEndian, uint32(3))
		_ = binary.Write(b, binary.BigEndian, uint64(0))
		_ = binary.Write(b, binary.BigEndian, uint64(1))
		_ = binary.Write(b, binary.BigEndian, uint64(1))
		b.WriteString("k")
		_ = binary.Write(b, binary.BigEndian, uint32(4))
		_ = binary.Write(b, binary.BigEndian, uint32(77))
		r := &Reader{data: b.Bytes(), metadata: map[string]MetadataValue{}, tensors: map[string]TensorInfo{}}
		require.NoError(t, r.parseHeaders())
		v, ok := r.GetMetadataUint32("k")
		assert.True(t, ok)
		assert.Equal(t, uint32(77), v)
	})
	t.Run("alignment that is no power of two", func(t *testing.T) {
		for _, a := range []uint64{0, 24} {
			_, err := ParseBytes(createSyntheticGGUF(t, map[string]any{"general.alignment": a}, nil))
			assert.ErrorContains(t, err, "power of two")
		}
	})
	t.Run("dimensions whose product wraps around", func(t *testing.T) {
		_, err := ParseBytes(createSyntheticGGUF(t, nil, []syntheticTensor{{Name: "t", Dims: []uint64{1 << 30, 1 << 30, 1 << 4}, Type: 0}}))
		assert.ErrorContains(t, err, "too many elements")
	})
	t.Run("custom alignment", func(t *testing.T) {
		r := parseSynthetic(t, map[string]any{"general.alignment": uint64(64)}, nil)
		assert.Equal(t, uint64(0), r.dataOffset%64)
	})

	errCases := []struct {
		name string
		data func() []byte
		want string
	}{
		{"too short", func() []byte { return make([]byte, 10) }, "file too short"},
		{"bad magic", func() []byte { return make([]byte, 40) }, "invalid magic"},
		{"unsupported version", func() []byte { return rawHeader(1, 0, 0).Bytes() }, "unsupported GGUF version"},
		{"metadata key missing", func() []byte { return rawHeader(3, 0, 1).Bytes() }, "metadata key"},
		{"metadata type missing", func() []byte {
			b := rawHeader(3, 0, 1)
			str(b, "k")
			return b.Bytes()
		}, "value type"},
		{"unknown metadata type", func() []byte {
			b := rawHeader(3, 0, 1)
			str(b, "k")
			u32(b, 99)
			return b.Bytes()
		}, "unknown metadata type"},
		{"tensor name missing", func() []byte { return rawHeader(3, 1, 0).Bytes() }, "tensor name"},
		{"tensor dims count missing", func() []byte {
			b := rawHeader(3, 1, 0)
			str(b, "t")
			return b.Bytes()
		}, "dims count"},
		{"tensor dim missing", func() []byte {
			b := rawHeader(3, 1, 0)
			str(b, "t")
			u32(b, 2)
			u64(b, 4)
			return b.Bytes()
		}, "dimension 1"},
		{"tensor type missing", func() []byte {
			b := rawHeader(3, 1, 0)
			str(b, "t")
			u32(b, 0)
			return b.Bytes()
		}, "tensor type"},
		{"tensor offset missing", func() []byte {
			b := rawHeader(3, 1, 0)
			str(b, "t")
			u32(b, 0)
			u32(b, 0)
			return b.Bytes()
		}, "tensor offset"},
		{"unknown tensor type", func() []byte {
			return createSyntheticGGUF(t, nil, []syntheticTensor{{Name: "t", Dims: []uint64{4}, Type: 99, Data: make([]byte, 16)}})
		}, "compute tensor size"},
		{"tensor data out of bounds", func() []byte {
			d := createSyntheticGGUF(t, nil, []syntheticTensor{{Name: "t", Dims: []uint64{4}, Type: 0, Data: make([]byte, 16)}})
			return d[:len(d)-4]
		}, "out of bounds"},
	}
	for _, tc := range errCases {
		t.Run("error: "+tc.name, func(t *testing.T) {
			r := &Reader{data: tc.data(), metadata: map[string]MetadataValue{}, tensors: map[string]TensorInfo{}}
			assert.ErrorContains(t, r.parseHeaders(), tc.want)
		})
	}

	t.Run("absurd tensor count returns error instead of panicking", func(t *testing.T) {
		r := &Reader{data: rawHeader(3, 1<<62, 0).Bytes(), metadata: map[string]MetadataValue{}, tensors: map[string]TensorInfo{}}
		assert.NotPanics(t, func() { assert.Error(t, r.parseHeaders()) })
	})
	t.Run("absurd tensor count in a large file returns error", func(t *testing.T) {
		b := rawHeader(3, 1<<40, 0)
		b.Write(make([]byte, 1<<20))
		r := &Reader{data: b.Bytes(), metadata: map[string]MetadataValue{}, tensors: map[string]TensorInfo{}}
		assert.NotPanics(t, func() { assert.Error(t, r.parseHeaders()) })
	})
	t.Run("absurd dimension count returns error", func(t *testing.T) {
		b := rawHeader(3, 1, 0)
		str(b, "t")
		u32(b, 0xFFFFFFFF)
		r := &Reader{data: b.Bytes(), metadata: map[string]MetadataValue{}, tensors: map[string]TensorInfo{}}
		assert.ErrorContains(t, r.parseHeaders(), "too many dimensions")
	})
}

func Test_parseMetadataValue(t *testing.T) {
	le := func(parts ...any) *binaryReader {
		b := new(bytes.Buffer)
		for _, p := range parts {
			_ = binary.Write(b, binary.LittleEndian, p)
		}
		return &binaryReader{data: b.Bytes(), order: binary.LittleEndian}
	}
	t.Run("scalar types", func(t *testing.T) {
		cases := []struct {
			name string
			typ  uint32
			in   []any
			want any
		}{
			{"uint8", 0, []any{uint8(200)}, uint8(200)},
			{"int8", 1, []any{int8(-5)}, int8(-5)},
			{"uint16", 2, []any{uint16(60000)}, uint16(60000)},
			{"int16", 3, []any{int16(-300)}, int16(-300)},
			{"uint32", 4, []any{uint32(1 << 31)}, uint32(1 << 31)},
			{"int32", 5, []any{int32(-70000)}, int32(-70000)},
			{"float32", 6, []any{float32(2.5)}, float32(2.5)},
			{"bool true", 7, []any{uint8(1)}, true},
			{"bool false", 7, []any{uint8(0)}, false},
			{"uint64", 10, []any{uint64(1 << 40)}, uint64(1 << 40)},
			{"int64", 11, []any{int64(-1 << 40)}, int64(-1 << 40)},
			{"float64", 12, []any{float64(6.5)}, float64(6.5)},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				got, err := parseMetadataValue(le(tc.in...), tc.typ)
				require.NoError(t, err)
				assert.Equal(t, tc.want, got)
			})
		}
	})
	t.Run("string", func(t *testing.T) {
		b := new(bytes.Buffer)
		writeGGUFString(b, "hi")
		got, err := parseMetadataValue(&binaryReader{data: b.Bytes(), order: binary.LittleEndian}, 8)
		require.NoError(t, err)
		assert.Equal(t, "hi", got)
	})
	t.Run("array of uint32", func(t *testing.T) {
		got, err := parseMetadataValue(le(uint32(4), uint64(2), uint32(7), uint32(9)), 9)
		require.NoError(t, err)
		assert.Equal(t, []any{uint32(7), uint32(9)}, got)
	})
	t.Run("nested array", func(t *testing.T) {
		got, err := parseMetadataValue(le(uint32(9), uint64(1), uint32(0), uint64(1), uint8(5)), 9)
		require.NoError(t, err)
		assert.Equal(t, []any{[]any{uint8(5)}}, got)
	})
	t.Run("empty array", func(t *testing.T) {
		got, err := parseMetadataValue(le(uint32(4), uint64(0)), 9)
		require.NoError(t, err)
		assert.Empty(t, got)
	})
	t.Run("errors", func(t *testing.T) {
		empty := func() *binaryReader { return &binaryReader{order: binary.LittleEndian} }
		for _, typ := range []uint32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12} {
			_, err := parseMetadataValue(empty(), typ)
			assert.ErrorIs(t, err, io.ErrUnexpectedEOF, "type %d", typ)
		}
		_, err := parseMetadataValue(empty(), 77)
		assert.ErrorContains(t, err, "unknown metadata type")
		_, err = parseMetadataValue(le(uint32(4)), 9)
		assert.ErrorIs(t, err, io.ErrUnexpectedEOF)
		_, err = parseMetadataValue(le(uint32(4), uint64(2000000)), 9)
		assert.ErrorContains(t, err, "array length too large")
		_, err = parseMetadataValue(le(uint32(4), uint64(2), uint32(1)), 9)
		assert.ErrorContains(t, err, "failed to parse array element at 1")
	})
}

func Test_tensorSizeInBytes(t *testing.T) {
	ok := []struct {
		name  string
		typ   uint32
		elems uint64
		want  uint64
	}{
		{"F32", 0, 32, 128}, {"F16", 1, 32, 64}, {"Q4_0", 2, 64, 36}, {"Q4_1", 3, 32, 20},
		{"Q5_0", 6, 32, 22}, {"Q5_1", 7, 32, 24}, {"Q8_0", 8, 32, 34}, {"Q8_1", 9, 32, 36},
		{"Q2_K", 10, 256, 84}, {"Q3_K", 11, 256, 110}, {"Q4_K", 12, 512, 288}, {"Q5_K", 13, 256, 176},
		{"Q6_K", 14, 256, 210}, {"PQ2_0", 142, 128, 34}, {"IQ4_NL", 20, 32, 18}, {"IQ4_XS", 23, 256, 136},
		{"type 24", 24, 32, 32}, {"type 25", 25, 32, 64}, {"type 26", 26, 32, 128},
		{"type 27", 27, 32, 256}, {"type 28", 28, 32, 256}, {"BF16", 30, 32, 64},
		{"P5_1", 64, 256, 80}, {"U27_1", 66, 128, 80}, {"T3_2", 67, 1024, 216}, {"U81_1", 68, 128, 108},
		{"F32 zero elements", 0, 0, 0},
	}
	for _, tc := range ok {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tensorSizeInBytes(tc.elems, tc.typ)
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		})
	}
	for _, typ := range []uint32{2, 3, 6, 7, 8, 9, 20, 10, 11, 12, 13, 14, 23, 142, 64, 66, 67, 68} {
		t.Run("misaligned element count", func(t *testing.T) {
			_, err := tensorSizeInBytes(15, typ)
			assert.ErrorContains(t, err, "multiple of", "type %d", typ)
		})
	}
	t.Run("unknown type", func(t *testing.T) {
		_, err := tensorSizeInBytes(32, 999)
		assert.ErrorContains(t, err, "unknown/unsupported")
	})
	t.Run("MXFP4 stores 32 elements in 17 bytes", func(t *testing.T) {
		got, err := tensorSizeInBytes(64, 39)
		require.NoError(t, err)
		assert.Equal(t, uint64(34), got)
		_, err = tensorSizeInBytes(33, 39)
		assert.ErrorContains(t, err, "multiple of 32")
	})
}

func TestReader_GetMetadataString(t *testing.T) {
	r := &Reader{metadata: map[string]MetadataValue{"s": {Type: 8, Value: "x"}, "n": {Type: 4, Value: uint32(1)}}}
	t.Run("present", func(t *testing.T) {
		v, ok := r.GetMetadataString("s")
		assert.True(t, ok)
		assert.Equal(t, "x", v)
	})
	t.Run("missing", func(t *testing.T) {
		_, ok := r.GetMetadataString("zz")
		assert.False(t, ok)
	})
	t.Run("wrong type", func(t *testing.T) {
		v, ok := r.GetMetadataString("n")
		assert.False(t, ok)
		assert.Empty(t, v)
	})
}

func TestReader_GetMetadataUint64(t *testing.T) {
	r := &Reader{metadata: map[string]MetadataValue{
		"u64": {Value: uint64(1 << 40)}, "u32": {Value: uint32(5)}, "u16": {Value: uint16(6)},
		"u8": {Value: uint8(7)}, "i64": {Value: int64(8)}, "i32": {Value: int32(9)},
		"i16": {Value: int16(10)}, "i8": {Value: int8(11)}, "str": {Value: "no"}, "f": {Value: float32(1)},
	}}
	want := map[string]uint64{"u64": 1 << 40, "u32": 5, "u16": 6, "u8": 7, "i64": 8, "i32": 9, "i16": 10, "i8": 11}
	for k, w := range want {
		t.Run("type "+k, func(t *testing.T) {
			v, ok := r.GetMetadataUint64(k)
			assert.True(t, ok)
			assert.Equal(t, w, v)
		})
	}
	t.Run("missing", func(t *testing.T) {
		_, ok := r.GetMetadataUint64("zz")
		assert.False(t, ok)
	})
	t.Run("unsupported types", func(t *testing.T) {
		for _, k := range []string{"str", "f"} {
			_, ok := r.GetMetadataUint64(k)
			assert.False(t, ok, k)
		}
	})
}

func TestReader_GetMetadataUint32(t *testing.T) {
	r := &Reader{metadata: map[string]MetadataValue{"a": {Value: uint32(4096)}, "b": {Value: int64(12)}, "s": {Value: "x"}}}
	t.Run("uint32", func(t *testing.T) {
		v, ok := r.GetMetadataUint32("a")
		assert.True(t, ok)
		assert.Equal(t, uint32(4096), v)
	})
	t.Run("int64 converted", func(t *testing.T) {
		v, ok := r.GetMetadataUint32("b")
		assert.True(t, ok)
		assert.Equal(t, uint32(12), v)
	})
	t.Run("missing and wrong type", func(t *testing.T) {
		_, ok := r.GetMetadataUint32("zz")
		assert.False(t, ok)
		_, ok = r.GetMetadataUint32("s")
		assert.False(t, ok)
	})
}

func TestReader_GetMetadataFloat32(t *testing.T) {
	r := &Reader{metadata: map[string]MetadataValue{
		"f32": {Value: float32(1.5)}, "f64": {Value: float64(2.5)}, "u32": {Value: uint32(3)},
		"u64": {Value: uint64(4)}, "i32": {Value: int32(5)}, "i64": {Value: int64(6)}, "int": {Value: 7},
		"s": {Value: "x"},
	}}
	want := map[string]float32{"f32": 1.5, "f64": 2.5, "u32": 3, "u64": 4, "i32": 5, "i64": 6, "int": 7}
	for k, w := range want {
		t.Run("type "+k, func(t *testing.T) {
			v, ok := r.GetMetadataFloat32(k)
			assert.True(t, ok)
			assert.Equal(t, w, v)
		})
	}
	t.Run("missing", func(t *testing.T) {
		_, ok := r.GetMetadataFloat32("zz")
		assert.False(t, ok)
	})
	t.Run("string rejected", func(t *testing.T) {
		_, ok := r.GetMetadataFloat32("s")
		assert.False(t, ok)
	})
}

func TestReader_GetMetadataBool(t *testing.T) {
	r := &Reader{metadata: map[string]MetadataValue{"t": {Value: true}, "f": {Value: false}, "s": {Value: "x"}}}
	t.Run("true", func(t *testing.T) {
		v, ok := r.GetMetadataBool("t")
		assert.True(t, ok)
		assert.True(t, v)
	})
	t.Run("false", func(t *testing.T) {
		v, ok := r.GetMetadataBool("f")
		assert.True(t, ok)
		assert.False(t, v)
	})
	t.Run("missing", func(t *testing.T) {
		_, ok := r.GetMetadataBool("zz")
		assert.False(t, ok)
	})
	t.Run("wrong type", func(t *testing.T) {
		_, ok := r.GetMetadataBool("s")
		assert.False(t, ok)
	})
}

func TestReader_GetMetadataStringSlice(t *testing.T) {
	r := &Reader{metadata: map[string]MetadataValue{
		"native": {Value: []string{"a", "b"}}, "any": {Value: []any{"x", "y"}},
		"mixed": {Value: []any{"x", 1}}, "n": {Value: uint32(1)},
	}}
	t.Run("native slice", func(t *testing.T) {
		v, ok := r.GetMetadataStringSlice("native")
		assert.True(t, ok)
		assert.Equal(t, []string{"a", "b"}, v)
	})
	t.Run("any slice", func(t *testing.T) {
		v, ok := r.GetMetadataStringSlice("any")
		assert.True(t, ok)
		assert.Equal(t, []string{"x", "y"}, v)
	})
	t.Run("non-string elements become empty", func(t *testing.T) {
		v, ok := r.GetMetadataStringSlice("mixed")
		assert.True(t, ok)
		assert.Equal(t, []string{"x", ""}, v)
	})
	t.Run("missing and wrong type", func(t *testing.T) {
		_, ok := r.GetMetadataStringSlice("zz")
		assert.False(t, ok)
		_, ok = r.GetMetadataStringSlice("n")
		assert.False(t, ok)
	})
	t.Run("parsed from file", func(t *testing.T) {
		rr, err := ParseBytes(sampleGGUF(t))
		require.NoError(t, err)
		v, ok := rr.GetMetadataStringSlice("tokenizer.ggml.tokens")
		assert.True(t, ok)
		assert.Equal(t, []string{"<unk>", "<s>", "</s>"}, v)
	})
}

func TestReader_GetMetadataFloat32Slice(t *testing.T) {
	r := &Reader{metadata: map[string]MetadataValue{
		"native": {Value: []float32{1, 2}}, "any": {Value: []any{float32(1), float64(2), "x"}}, "n": {Value: uint32(1)},
	}}
	t.Run("native slice", func(t *testing.T) {
		v, ok := r.GetMetadataFloat32Slice("native")
		assert.True(t, ok)
		assert.Equal(t, []float32{1, 2}, v)
	})
	t.Run("any slice converts floats", func(t *testing.T) {
		v, ok := r.GetMetadataFloat32Slice("any")
		assert.True(t, ok)
		assert.Equal(t, []float32{1, 2, 0}, v)
	})
	t.Run("missing and wrong type", func(t *testing.T) {
		_, ok := r.GetMetadataFloat32Slice("zz")
		assert.False(t, ok)
		_, ok = r.GetMetadataFloat32Slice("n")
		assert.False(t, ok)
	})
	t.Run("parsed from file", func(t *testing.T) {
		rr, err := ParseBytes(sampleGGUF(t))
		require.NoError(t, err)
		v, ok := rr.GetMetadataFloat32Slice("llama.rope.dimension_sections")
		assert.True(t, ok)
		assert.Equal(t, []float32{1, 2}, v)
	})
}

func TestReader_GetMetadataUint32Slice(t *testing.T) {
	mixed := []any{uint32(1), uint64(2), uint16(3), uint8(4), int32(5), int64(6), int16(7), int8(8), 9}
	r := &Reader{metadata: map[string]MetadataValue{
		"native": {Value: []uint32{1, 2}},
		"any":    {Value: mixed},
		"bad":    {Value: []any{uint32(1), "x"}},
		"n":      {Value: uint32(1)},
	}}
	t.Run("native slice", func(t *testing.T) {
		v, ok := r.GetMetadataUint32Slice("native")
		assert.True(t, ok)
		assert.Equal(t, []uint32{1, 2}, v)
	})
	t.Run("any slice with mixed integer widths", func(t *testing.T) {
		v, ok := r.GetMetadataUint32Slice("any")
		assert.True(t, ok)
		assert.Equal(t, []uint32{1, 2, 3, 4, 5, 6, 7, 8, 9}, v)
	})
	t.Run("non-integer element fails", func(t *testing.T) {
		v, ok := r.GetMetadataUint32Slice("bad")
		assert.False(t, ok)
		assert.Nil(t, v)
	})
	t.Run("missing and wrong type", func(t *testing.T) {
		_, ok := r.GetMetadataUint32Slice("zz")
		assert.False(t, ok)
		_, ok = r.GetMetadataUint32Slice("n")
		assert.False(t, ok)
	})
	t.Run("parsed from file", func(t *testing.T) {
		rr := parseSynthetic(t, map[string]any{"k": []uint32{5, 6, 7}}, nil)
		v, ok := rr.GetMetadataUint32Slice("k")
		assert.True(t, ok)
		assert.Equal(t, []uint32{5, 6, 7}, v)
	})
}

func TestReader_Metadata(t *testing.T) {
	t.Run("returns parsed metadata", func(t *testing.T) {
		r, err := ParseBytes(sampleGGUF(t))
		require.NoError(t, err)
		m := r.Metadata()
		assert.Len(t, m, 14)
		assert.Equal(t, MetadataValue{Type: 8, Value: "llama"}, m["general.architecture"])
	})
	t.Run("empty reader", func(t *testing.T) {
		assert.Empty(t, (&Reader{}).Metadata())
	})
}

func TestReader_Tensors(t *testing.T) {
	t.Run("returns parsed tensors", func(t *testing.T) {
		r, err := ParseBytes(sampleGGUF(t))
		require.NoError(t, err)
		ts := r.Tensors()
		require.Len(t, ts, 6)
		assert.Equal(t, []uint64{256}, ts["blk.0.ffn_up.weight"].Dims)
		assert.Equal(t, uint32(14), ts["blk.0.ffn_up.weight"].Type)
	})
	t.Run("empty reader", func(t *testing.T) {
		assert.Empty(t, (&Reader{}).Tensors())
	})
}

func TestReader_HasTensor(t *testing.T) {
	r, err := ParseBytes(sampleGGUF(t))
	require.NoError(t, err)
	t.Run("present", func(t *testing.T) { assert.True(t, r.HasTensor("token_embd.weight")) })
	t.Run("absent", func(t *testing.T) { assert.False(t, r.HasTensor("nope")) })
	t.Run("nil reader", func(t *testing.T) {
		var n *Reader
		assert.False(t, n.HasTensor("x"))
	})
	t.Run("nil map", func(t *testing.T) { assert.False(t, (&Reader{}).HasTensor("x")) })
}

func TestReader_TensorNames(t *testing.T) {
	t.Run("lists all names", func(t *testing.T) {
		r, err := ParseBytes(sampleGGUF(t))
		require.NoError(t, err)
		names := r.TensorNames()
		sort.Strings(names)
		assert.Equal(t, []string{"blk.0.attn_k.weight", "blk.0.attn_q.weight", "blk.0.attn_v.weight",
			"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "token_embd.weight"}, names)
	})
	t.Run("nil reader", func(t *testing.T) {
		var n *Reader
		assert.Nil(t, n.TensorNames())
	})
	t.Run("nil map", func(t *testing.T) { assert.Nil(t, (&Reader{}).TensorNames()) })
}

func TestReader_GetTensorFloat32(t *testing.T) {
	r, err := ParseBytes(sampleGGUF(t))
	require.NoError(t, err)

	t.Run("F32", func(t *testing.T) {
		v, err := r.GetTensorFloat32("token_embd.weight")
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3, 4}, v)
	})
	t.Run("F16", func(t *testing.T) {
		v, err := r.GetTensorFloat32("blk.0.attn_q.weight")
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3, 4}, v)
	})
	t.Run("quantized formats have the right element count", func(t *testing.T) {
		cases := map[string]int{
			"blk.0.attn_k.weight": 32, "blk.0.attn_v.weight": 32,
			"blk.0.ffn_gate.weight": 256, "blk.0.ffn_up.weight": 256,
		}
		for name, n := range cases {
			v, err := r.GetTensorFloat32(name)
			require.NoError(t, err, name)
			assert.Len(t, v, n, name)
			for _, f := range v {
				require.False(t, math.IsNaN(float64(f)), name)
			}
		}
	})
	t.Run("Q8_0 with zero quants is all zeros", func(t *testing.T) {
		v, err := r.GetTensorFloat32("blk.0.attn_v.weight")
		require.NoError(t, err)
		assert.Equal(t, make([]float32, 32), v)
	})
	t.Run("multi dimensional tensor", func(t *testing.T) {
		rr := parseSynthetic(t, nil, []syntheticTensor{
			{Name: "m", Dims: []uint64{2, 3}, Type: 0, Data: f32Bytes(1, 2, 3, 4, 5, 6)},
		})
		v, err := rr.GetTensorFloat32("m")
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3, 4, 5, 6}, v)
	})
	t.Run("missing tensor", func(t *testing.T) {
		_, err := r.GetTensorFloat32("nope")
		assert.ErrorContains(t, err, "not found")
	})
	t.Run("nil reader", func(t *testing.T) {
		var n *Reader
		_, err := n.GetTensorFloat32("x")
		assert.ErrorContains(t, err, "uninitialized")
	})
	t.Run("nil tensor map", func(t *testing.T) {
		_, err := (&Reader{}).GetTensorFloat32("x")
		assert.ErrorContains(t, err, "uninitialized")
	})
	t.Run("unsupported tensor type", func(t *testing.T) {
		rr := &Reader{tensors: map[string]TensorInfo{"x": {Name: "x", Dims: []uint64{4}, Type: 99, Data: make([]byte, 16)}}}
		_, err := rr.GetTensorFloat32("x")
		assert.Error(t, err)
	})
	t.Run("truncated F32 data", func(t *testing.T) {
		rr := &Reader{tensors: map[string]TensorInfo{"x": {Name: "x", Dims: []uint64{4}, Type: 0, Data: make([]byte, 4)}}}
		_, err := rr.GetTensorFloat32("x")
		assert.Error(t, err)
	})
}

func Test_unsafeSliceToBytes(t *testing.T) {
	t.Run("length is four times element count", func(t *testing.T) {
		assert.Len(t, unsafeSliceToBytes(make([]float32, 5)), 20)
	})
	t.Run("empty slice", func(t *testing.T) {
		assert.Empty(t, unsafeSliceToBytes(nil))
	})
	t.Run("aliases the float memory", func(t *testing.T) {
		f := []float32{0}
		b := unsafeSliceToBytes(f)
		copy(b, f32Bytes(2.5))
		assert.Equal(t, float32(2.5), f[0])
	})
	t.Run("byte content matches little endian floats", func(t *testing.T) {
		assert.Equal(t, f32Bytes(1, -2), unsafeSliceToBytes([]float32{1, -2}))
	})
}

func Test_f16ToFloat32(t *testing.T) {
	cases := []struct {
		name string
		in   uint16
		want float32
	}{
		{"zero", 0x0000, 0},
		{"one", 0x3C00, 1},
		{"minus one", 0xBC00, -1},
		{"two", 0x4000, 2},
		{"half", 0x3800, 0.5},
		{"max", 0x7BFF, 65504},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { assert.Equal(t, tc.want, f16ToFloat32(tc.in)) })
	}
	t.Run("subnormal", func(t *testing.T) {
		assert.InDelta(t, 5.96e-8, float64(f16ToFloat32(0x0001)), 1e-9)
	})
	t.Run("infinity", func(t *testing.T) {
		assert.True(t, math.IsInf(float64(f16ToFloat32(0x7C00)), 1))
		assert.True(t, math.IsInf(float64(f16ToFloat32(0xFC00)), -1))
	})
	t.Run("nan", func(t *testing.T) {
		assert.True(t, math.IsNaN(float64(f16ToFloat32(0x7C01))))
	})
}

func TestReader_ReadTensorAt(t *testing.T) {
	p := filepath.Join(t.TempDir(), "model.gguf")
	require.NoError(t, os.WriteFile(p, sampleGGUF(t), 0644))
	r, err := ParseFile(p)
	require.NoError(t, err)
	defer r.Close()

	t.Run("reads the same bytes the mapping holds", func(t *testing.T) {
		want := r.Tensors()["blk.0.attn_k.weight"].Data
		got := make([]byte, 6)
		ok, err := r.ReadTensorAt("blk.0.attn_k.weight", 4, got)
		require.NoError(t, err)
		assert.True(t, ok)
		assert.Equal(t, want[4:10], got)
	})
	t.Run("unknown tensor and out-of-range reads", func(t *testing.T) {
		ok, err := r.ReadTensorAt("nope", 0, make([]byte, 4))
		assert.NoError(t, err)
		assert.False(t, ok)
		ok, err = r.ReadTensorAt("token_embd.weight", 8, make([]byte, 16))
		assert.True(t, ok)
		assert.ErrorContains(t, err, "outside tensor")
	})
	t.Run("a reader without a file reports not-ok", func(t *testing.T) {
		rb, err := ParseBytes(sampleGGUF(t))
		require.NoError(t, err)
		ok, err := rb.ReadTensorAt("token_embd.weight", 0, make([]byte, 4))
		assert.NoError(t, err)
		assert.False(t, ok)
	})
}

func TestReader_GetMetadataBoolSlice(t *testing.T) {
	r := &Reader{metadata: map[string]MetadataValue{
		"a": {Type: 9, Value: []any{true, false, true}},
		"b": {Type: 9, Value: []any{true, uint32(1)}},
		"c": {Type: 4, Value: uint32(1)},
	}}
	v, ok := r.GetMetadataBoolSlice("a")
	assert.True(t, ok)
	assert.Equal(t, []bool{true, false, true}, v)
	_, ok = r.GetMetadataBoolSlice("b")
	assert.False(t, ok, "mixed element types are not a bool array")
	_, ok = r.GetMetadataBoolSlice("c")
	assert.False(t, ok)
	_, ok = r.GetMetadataBoolSlice("missing")
	assert.False(t, ok)
}

func TestReader_TensorFileOffset(t *testing.T) {
	p := filepath.Join(t.TempDir(), "model.gguf")
	require.NoError(t, os.WriteFile(p, sampleGGUF(t), 0644))
	r, err := ParseFile(p)
	require.NoError(t, err)
	defer r.Close()

	t.Run("file offsets are increasing and point at the data", func(t *testing.T) {
		off, ok := r.TensorFileOffset("token_embd.weight")
		require.True(t, ok)
		raw, err := os.ReadFile(p)
		require.NoError(t, err)
		assert.Equal(t, r.Tensors()["token_embd.weight"].Data, raw[off:off+16])
		_, ok = r.TensorFileOffset("nope")
		assert.False(t, ok)
	})
}

func TestReader_Path(t *testing.T) {
	p := filepath.Join(t.TempDir(), "model.gguf")
	require.NoError(t, os.WriteFile(p, sampleGGUF(t), 0644))
	t.Run("the file the reader was parsed from", func(t *testing.T) {
		r, err := ParseFile(p)
		require.NoError(t, err)
		defer r.Close()
		assert.Equal(t, p, r.Path())
	})
	t.Run("empty without a file or reader", func(t *testing.T) {
		rb, err := ParseBytes(sampleGGUF(t))
		require.NoError(t, err)
		assert.Empty(t, rb.Path())
		var none *Reader
		assert.Empty(t, none.Path())
	})
}

func TestOpenFile(t *testing.T) {
	dir := t.TempDir()
	good := filepath.Join(dir, "model.gguf")
	require.NoError(t, os.WriteFile(good, sampleGGUF(t), 0644))
	broken := filepath.Join(dir, "broken.gguf")
	require.NoError(t, os.WriteFile(broken, []byte("not a gguf file at all, just text"), 0644))

	for _, direct := range []bool{false, true} {
		t.Run(fmt.Sprintf("parses the headers, direct disk %v", direct), func(t *testing.T) {
			r, err := openFile(good, direct)
			require.NoError(t, err)
			defer r.Close()
			assert.True(t, r.HasTensor("token_embd.weight"))
		})
	}
	t.Run("missing file", func(t *testing.T) {
		_, err := openFile(filepath.Join(dir, "none"), false)
		assert.ErrorContains(t, err, "open")
	})
	t.Run("invalid header", func(t *testing.T) {
		_, err := openFile(broken, false)
		assert.Error(t, err)
		assert.NoError(t, os.Remove(broken), "the file is closed again")
	})
}

func FuzzParseBytes(f *testing.F) {
	valid := createSyntheticGGUF(&testing.T{}, map[string]any{"general.architecture": "llama", "general.alignment": uint32(32)},
		[]syntheticTensor{{Name: "a", Dims: []uint64{2, 2}, Type: 0, Data: f32Bytes(1, 2, 3, 4)}})
	f.Add(valid)
	f.Add(valid[:len(valid)-5])
	// A tensor whose offset plus size wraps around, and an array that says it has a million elements.
	wrapped := bytes.Clone(valid)
	at := bytes.Index(wrapped, []byte("a\x02\x00\x00\x00"))
	binary.LittleEndian.PutUint64(wrapped[at+25:], math.MaxUint64-31)
	f.Add(wrapped)
	array := bytes.NewBuffer(nil)
	for _, v := range []any{uint32(0x46554747), uint32(3), uint64(0), uint64(1), uint64(1), byte('k'), uint32(9), uint32(9), uint64(1000000)} {
		_ = binary.Write(array, binary.LittleEndian, v)
	}
	f.Add(array.Bytes())
	f.Fuzz(func(t *testing.T, data []byte) {
		r, err := ParseBytes(data)
		if err != nil {
			return
		}
		for name, info := range r.Tensors() {
			assert.Equal(t, info.SizeInBytes, uint64(len(info.Data)), name)
		}
		require.NoError(t, r.Close())
	})
}
