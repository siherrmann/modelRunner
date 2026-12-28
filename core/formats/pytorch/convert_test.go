package pytorch

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

func TestConvertBinToSafetensors(t *testing.T) {
	t.Run("tiny fixture", func(t *testing.T) {
		outPath := filepath.Join(t.TempDir(), "out.safetensors")
		err := ConvertBinToSafetensors("testdata/tiny_state_dict.bin", outPath)
		require.NoError(t, err)

		r, err := safetensors.ParseFile(outPath)
		require.NoError(t, err)
		defer r.Close()

		require.True(t, r.HasTensor("a.weight"))
		require.True(t, r.HasTensor("a.bias"))
		require.True(t, r.HasTensor("b.long"))
		require.True(t, r.HasTensor("b.half"))

		t.Run("a.weight", func(t *testing.T) {
			info, ok := r.GetTensorInfo("a.weight")
			require.True(t, ok)
			assert.Equal(t, []uint64{2, 3}, info.Dims)
			require.Len(t, info.Data, 6*4)
			want := []float32{0, 1, 2, 3, 4, 5}
			for i, w := range want {
				assert.Equal(t, w, float32At(info.Data, i))
			}
		})

		t.Run("a.bias", func(t *testing.T) {
			info, ok := r.GetTensorInfo("a.bias")
			require.True(t, ok)
			assert.Equal(t, []uint64{2}, info.Dims)
			assert.Equal(t, float32(1.5), float32At(info.Data, 0))
			assert.Equal(t, float32(-2.5), float32At(info.Data, 1))
		})

		t.Run("b.long", func(t *testing.T) {
			info, ok := r.GetTensorInfo("b.long")
			require.True(t, ok)
			assert.Equal(t, []uint64{3}, info.Dims)
			assert.Equal(t, int64(1), int64At(info.Data, 0))
			assert.Equal(t, int64(2), int64At(info.Data, 1))
			assert.Equal(t, int64(3), int64At(info.Data, 2))
		})

		t.Run("b.half", func(t *testing.T) {
			info, ok := r.GetTensorInfo("b.half")
			require.True(t, ok)
			assert.Equal(t, []uint64{2}, info.Dims)
			assert.InDelta(t, float32(1.0), float16At(info.Data, 0), 0.001)
			assert.InDelta(t, float32(2.0), float16At(info.Data, 1), 0.001)
		})
	})

	t.Run("non-contiguous fixture", func(t *testing.T) {
		outPath := filepath.Join(t.TempDir(), "out.safetensors")
		err := ConvertBinToSafetensors("testdata/noncontiguous_state_dict.bin", outPath)
		require.NoError(t, err)

		r, err := safetensors.ParseFile(outPath)
		require.NoError(t, err)
		defer r.Close()

		info, ok := r.GetTensorInfo("w")
		require.True(t, ok)
		assert.Equal(t, []uint64{3, 2}, info.Dims)
		require.Len(t, info.Data, 6*4)

		want := []float32{0, 3, 1, 4, 2, 5}
		for i, w := range want {
			assert.Equal(t, w, float32At(info.Data, i))
		}
	})

	t.Run("errors", func(t *testing.T) {
		t.Run("errors when the archive has no data.pkl member", func(t *testing.T) {
			binPath := filepath.Join(t.TempDir(), "empty.zip")
			zf, err := os.Create(binPath)
			require.NoError(t, err)
			zw := zip.NewWriter(zf)
			w, err := zw.CreateHeader(&zip.FileHeader{Name: "archive/byteorder"})
			require.NoError(t, err)
			_, err = w.Write([]byte("little"))
			require.NoError(t, err)
			require.NoError(t, zw.Close())
			require.NoError(t, zf.Close())

			err = ConvertBinToSafetensors(binPath, filepath.Join(t.TempDir(), "out.safetensors"))
			require.Error(t, err)
			assert.Contains(t, err.Error(), "no data.pkl member")
		})

		t.Run("errors when a referenced storage file is missing", func(t *testing.T) {
			binPath := filepath.Join(t.TempDir(), "missing_storage.zip")
			zf, err := os.Create(binPath)
			require.NoError(t, err)
			zw := zip.NewWriter(zf)
			w, err := zw.CreateHeader(&zip.FileHeader{Name: "archive/data.pkl"})
			require.NoError(t, err)
			_, err = w.Write(singleTensorStateDict("w"))
			require.NoError(t, err)
			require.NoError(t, zw.Close())
			require.NoError(t, zf.Close())

			err = ConvertBinToSafetensors(binPath, filepath.Join(t.TempDir(), "out.safetensors"))
			require.Error(t, err)
			assert.Contains(t, err.Error(), "not found in archive")
		})

		t.Run("errors on an unsupported storage dtype", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().mark()
			b.tensorEntry("w", "0", "torch", "ComplexFloatStorage", 4, 0, 2, 2, 2, 1)
			b.setItems().stop()

			binPath := filepath.Join(t.TempDir(), "unsupported_dtype.zip")
			zf, err := os.Create(binPath)
			require.NoError(t, err)
			zw := zip.NewWriter(zf)
			w, err := zw.CreateHeader(&zip.FileHeader{Name: "archive/data.pkl"})
			require.NoError(t, err)
			_, err = w.Write(b.bytes())
			require.NoError(t, err)
			dw, err := zw.CreateHeader(&zip.FileHeader{Name: "archive/data/0"})
			require.NoError(t, err)
			_, err = dw.Write(make([]byte, 16))
			require.NoError(t, err)
			require.NoError(t, zw.Close())
			require.NoError(t, zf.Close())

			err = ConvertBinToSafetensors(binPath, filepath.Join(t.TempDir(), "out.safetensors"))
			require.Error(t, err)
			assert.Contains(t, err.Error(), "unsupported dtype")
		})

		t.Run("errors when binPath doesn't exist", func(t *testing.T) {
			err := ConvertBinToSafetensors(filepath.Join(t.TempDir(), "missing.bin"), filepath.Join(t.TempDir(), "out.safetensors"))
			require.Error(t, err)
		})
	})

	storage := float32Storage(1, 2, 3, 4)
	t.Run("tensors that share a storage", func(t *testing.T) {
		b := &pickleBuilder{}
		b.proto(2).emptyDict().mark()
		b.tensorEntry("w", "0", "torch", "FloatStorage", 4, 0, 2, 2, 2, 1)
		b.tensorEntry("transposed", "0", "torch", "FloatStorage", 4, 0, 2, 2, 1, 2)
		b.setItems().stop()
		out := filepath.Join(t.TempDir(), "out.safetensors")
		require.NoError(t, ConvertBinToSafetensors(writeTestZip(t, []zipMember{{"m/data.pkl", b.bytes()}, {"m/data/0", storage}}), out))
		r, err := safetensors.ParseFile(out)
		require.NoError(t, err)
		defer r.Close()
		for name, want := range map[string][]float32{"w": {1, 2, 3, 4}, "transposed": {1, 3, 2, 4}} {
			info, ok := r.GetTensorInfo(name)
			require.True(t, ok, name)
			for i, v := range want {
				assert.Equal(t, v, float32At(info.Data, i), "%s[%d]", name, i)
			}
		}
	})
	t.Run("damaged archives", func(t *testing.T) {
		pkl := singleTensorStateDict("w")
		deflated := func(plain zipMember, packed string, data []byte) string {
			p := filepath.Join(t.TempDir(), "packed.zip")
			f, err := os.Create(p)
			require.NoError(t, err)
			zw := zip.NewWriter(f)
			w, err := zw.CreateHeader(&zip.FileHeader{Name: plain.name})
			require.NoError(t, err)
			_, err = w.Write(plain.data)
			require.NoError(t, err)
			w, err = zw.Create(packed) // Create compresses
			require.NoError(t, err)
			_, err = w.Write(data)
			require.NoError(t, err)
			require.NoError(t, zw.Close())
			require.NoError(t, f.Close())
			return p
		}
		for name, c := range map[string]struct{ bin, want string }{
			"compressed pickle":               {deflated(zipMember{"m/data/0", storage}, "m/data.pkl", pkl), `read m/data.pkl: zip entry "m/data.pkl" is compressed`},
			"compressed storage":              {deflated(zipMember{"m/data.pkl", pkl}, "m/data/0", storage), `tensor "w": zip entry "m/data/0" is compressed`},
			"cut off pickle":                  {writeTestZip(t, []zipMember{{"m/data.pkl", pkl[:20]}, {"m/data/0", storage}}), "EOF"},
			"storage smaller than the tensor": {writeTestZip(t, []zipMember{{"m/data.pkl", pkl}, {"m/data/0", storage[:12]}}), `tensor "w": `},
		} {
			t.Run(name, func(t *testing.T) {
				out := filepath.Join(t.TempDir(), "out.safetensors")
				assert.ErrorContains(t, ConvertBinToSafetensors(c.bin, out), c.want)
				assert.NoFileExists(t, out)
			})
		}
	})
	t.Run("a target that cannot be written", func(t *testing.T) {
		bin := writeTestZip(t, []zipMember{{"m/data.pkl", singleTensorStateDict("w")}, {"m/data/0", storage}})
		assert.ErrorContains(t, ConvertBinToSafetensors(bin, filepath.Join(t.TempDir(), "no", "such", "dir")), "pytorch convert: write ")
	})
}

func TestIsContiguous(t *testing.T) {
	assert.True(t, isContiguous([]int64{2, 3}, []int64{3, 1}))
	assert.True(t, isContiguous([]int64{}, []int64{}))
	assert.True(t, isContiguous([]int64{1, 5}, []int64{5, 1}))
	assert.False(t, isContiguous([]int64{2, 3}, []int64{1, 2}))
	assert.False(t, isContiguous([]int64{2, 3}, []int64{3}))
}

func TestExtractTensorBytes(t *testing.T) {
	f32 := func(vals ...float32) []byte {
		b := make([]byte, 4*len(vals))
		for i, v := range vals {
			binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
		}
		return b
	}

	t.Run("contiguous slice", func(t *testing.T) {
		storage := f32(0, 1, 2, 3, 4, 5)
		out, err := extractTensorBytes(storage, 4, 0, []int64{2, 3}, []int64{3, 1})
		require.NoError(t, err)
		assert.Equal(t, storage, out)
	})

	t.Run("contiguous slice with a nonzero storage offset", func(t *testing.T) {
		storage := f32(99, 99, 0, 1, 2, 3, 4, 5)
		out, err := extractTensorBytes(storage, 4, 2, []int64{2, 3}, []int64{3, 1})
		require.NoError(t, err)
		assert.Equal(t, f32(0, 1, 2, 3, 4, 5), out)
	})

	t.Run("empty tensor (a zero dimension)", func(t *testing.T) {
		out, err := extractTensorBytes(f32(1, 2, 3), 4, 0, []int64{0, 3}, []int64{3, 1})
		require.NoError(t, err)
		assert.Equal(t, []byte{}, out)
	})

	t.Run("contiguous slice exceeding storage length errors", func(t *testing.T) {
		storage := f32(0, 1, 2)
		_, err := extractTensorBytes(storage, 4, 0, []int64{2, 2}, []int64{2, 1})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "exceeds storage length")
	})

	t.Run("a damaged shape is an error before memory is reserved", func(t *testing.T) {
		storage := f32(0, 1, 2, 3)
		for name, c := range map[string]struct {
			offset        int64
			shape, stride []int64
		}{
			"huge":                    {0, []int64{1 << 40, 2}, []int64{1, 1}},
			"product overflows":       {0, []int64{1 << 32, 1 << 32}, []int64{0, 0}},
			"negative size":           {0, []int64{-2, -2}, []int64{1, 1}},
			"negative stride":         {0, []int64{2}, []int64{-1}},
			"negative offset":         {-1, []int64{2}, []int64{1}},
			"scalar outside":          {4, nil, nil},
			"stride of another shape": {0, []int64{2, 2}, []int64{1}},
		} {
			t.Run(name, func(t *testing.T) {
				_, err := extractTensorBytes(storage, 4, c.offset, c.shape, c.stride)
				assert.Error(t, err)
			})
		}
	})

	t.Run("an expanded tensor repeats its element", func(t *testing.T) {
		out, err := extractTensorBytes(f32(7), 4, 0, []int64{3}, []int64{0})
		require.NoError(t, err)
		assert.Equal(t, f32(7, 7, 7), out)
	})

	t.Run("non-contiguous (transposed) slice", func(t *testing.T) {
		storage := f32(0, 1, 2, 3, 4, 5)
		out, err := extractTensorBytes(storage, 4, 0, []int64{3, 2}, []int64{1, 3})
		require.NoError(t, err)
		assert.Equal(t, f32(0, 3, 1, 4, 2, 5), out)
	})

	t.Run("non-contiguous slice exceeding storage length errors", func(t *testing.T) {
		storage := f32(0, 1, 2)
		_, err := extractTensorBytes(storage, 4, 0, []int64{3, 2}, []int64{1, 3})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "exceeds storage length")
	})
}

func Test_findDataPkl(t *testing.T) {
	open := func(t *testing.T, members []zipMember) *zip.ReadCloser {
		zr, err := zip.OpenReader(writeTestZip(t, members))
		require.NoError(t, err)
		t.Cleanup(func() { _ = zr.Close() })
		return zr
	}
	t.Run("finds nested data.pkl and root prefix", func(t *testing.T) {
		zr := open(t, []zipMember{{"archive/version", []byte("3")}, {"archive/data.pkl", []byte("x")}})
		root, f, err := findDataPkl(&zr.Reader)
		require.NoError(t, err)
		assert.Equal(t, "archive/", root)
		assert.Equal(t, "archive/data.pkl", f.Name)
	})
	t.Run("missing", func(t *testing.T) {
		zr := open(t, []zipMember{{"archive/other", nil}})
		_, f, err := findDataPkl(&zr.Reader)
		assert.ErrorContains(t, err, "no data.pkl member")
		assert.Nil(t, f)
	})
	t.Run("top-level data.pkl without a directory is not matched", func(t *testing.T) {
		zr := open(t, []zipMember{{"data.pkl", nil}})
		_, _, err := findDataPkl(&zr.Reader)
		assert.Error(t, err)
	})
}

func Test_indexZipFiles(t *testing.T) {
	zr, err := zip.OpenReader(writeTestZip(t, []zipMember{
		{"a/data.pkl", nil}, {"a/data/0", []byte("x")}, {"a/data/1", []byte("y")}, {"a/other/2", nil},
	}))
	require.NoError(t, err)
	defer zr.Close()
	t.Run("indexes by basename under prefix", func(t *testing.T) {
		idx := indexZipFiles(&zr.Reader, "a/data/")
		assert.Len(t, idx, 2)
		assert.Contains(t, idx, "0")
		assert.Contains(t, idx, "1")
	})
	t.Run("no match gives empty map", func(t *testing.T) {
		assert.Empty(t, indexZipFiles(&zr.Reader, "zzz/"))
	})
}

func Test_readZipFile(t *testing.T) {
	zr, err := zip.OpenReader(writeTestZip(t, []zipMember{{"a", []byte("hello")}, {"empty", nil}}))
	require.NoError(t, err)
	defer zr.Close()
	t.Run("reads content", func(t *testing.T) {
		b, err := readZipFile(zr.File[0])
		require.NoError(t, err)
		assert.Equal(t, []byte("hello"), b)
	})
	t.Run("compressed member is refused", func(t *testing.T) {
		_, err := readZipFile(&zip.File{FileHeader: zip.FileHeader{Name: "bomb", Method: zip.Deflate}})
		assert.ErrorContains(t, err, "compressed")
	})
	t.Run("empty member", func(t *testing.T) {
		b, err := readZipFile(zr.File[1])
		require.NoError(t, err)
		assert.Empty(t, b)
	})
	t.Run("a size that does not fit into memory is refused", func(t *testing.T) {
		_, err := readZipFile(&zip.File{FileHeader: zip.FileHeader{Name: "huge", UncompressedSize64: math.MaxUint64}})
		assert.ErrorContains(t, err, `zip entry "huge" is too large`)
	})
	t.Run("damaged content fails the checksum", func(t *testing.T) {
		p := writeTestZip(t, []zipMember{{"a", []byte("hello")}})
		raw, err := os.ReadFile(p)
		require.NoError(t, err)
		raw[bytes.Index(raw, []byte("hello"))] = 'j'
		zr, err := zip.NewReader(bytes.NewReader(raw), int64(len(raw)))
		require.NoError(t, err)
		_, err = readZipFile(zr.File[0])
		assert.ErrorIs(t, err, zip.ErrChecksum)
	})
	t.Run("an entry without its local header is refused", func(t *testing.T) {
		raw, err := os.ReadFile(writeTestZip(t, []zipMember{{"a", []byte("hello")}}))
		require.NoError(t, err)
		raw[0] = 'X'
		zr, err := zip.NewReader(bytes.NewReader(raw), int64(len(raw)))
		require.NoError(t, err)
		_, err = readZipFile(zr.File[0])
		assert.ErrorIs(t, err, zip.ErrFormat)
	})
}

// float32Storage lays v out as a storage file does: little-endian fp32.
func float32Storage(v ...float32) []byte {
	var b []byte
	for _, x := range v {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(x))
	}
	return b
}
