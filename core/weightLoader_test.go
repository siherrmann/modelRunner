package core

import (
	"bytes"
	"encoding/binary"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

// rawTensorFile is one tensor of a GGUF file.
type rawTensorFile struct {
	name string
	typ  uint32
	dims []uint64
	data []byte
}

// ggufReader parses a GGUF file with the given tensors.
func ggufReader(t *testing.T, tensors ...rawTensorFile) *gguf.Reader {
	t.Helper()
	var head, body bytes.Buffer
	put := func(v any) { require.NoError(t, binary.Write(&head, binary.LittleEndian, v)) }
	head.WriteString("GGUF")
	put(uint32(3))
	put(uint64(len(tensors)))
	put(uint64(0))
	for _, ts := range tensors {
		put(uint64(len(ts.name)))
		head.WriteString(ts.name)
		put(uint32(len(ts.dims)))
		put(ts.dims)
		put(ts.typ)
		put(uint64(body.Len()))
		body.Write(ts.data)
		body.Write(make([]byte, (32-body.Len()%32)%32))
	}
	head.Write(make([]byte, (32-head.Len()%32)%32))
	r, err := gguf.ParseBytes(append(head.Bytes(), body.Bytes()...))
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	return r
}

// ggufLoader loads a q8_0 matrix, a float32 matrix with a bias and a tensor of a type without a device format, on the CPU platform.
func ggufLoader(t *testing.T) *ModelLoader {
	t.Helper()
	q8 := make([]byte, 2*34)
	for i := range 2 {
		binary.LittleEndian.PutUint16(q8[34*i:], 0x3C00)
		q8[34*i+2] = byte(i + 1)
	}
	r := ggufReader(t,
		rawTensorFile{"q.weight", 8, []uint64{32, 2}, q8},
		rawTensorFile{"f.weight", 0, []uint64{2, 2}, Float32ToBytes([]float32{1, 2, 3, 4})},
		rawTensorFile{"f.bias", 0, []uint64{2}, Float32ToBytes([]float32{5, 6})},
		rawTensorFile{"i.weight", 26, []uint64{2}, make([]byte, 8)},
	)
	base, err := NewBaseModelRunner(gpuer.PLATFORM_CPU, OFFLOAD_RAM, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = base.Close() })
	wm := NewModelLoader(base, r, nil)
	t.Cleanup(wm.Close)
	return wm
}

func TestModelLoader_formatPolicy(t *testing.T) {
	t.Run("the format follows the role", func(t *testing.T) {
		assert.Equal(t, DefaultFormatPolicy, (&ModelLoader{}).formatPolicy())
		own := FormatPolicy{LookupMinBytes: 1}
		assert.Equal(t, own, (&ModelLoader{Policy: own}).formatPolicy())
	})
}

func TestModelLoader_GetFormattedWeight(t *testing.T) {
	wm := ggufLoader(t)

	t.Run("a projection keeps the format of the file", func(t *testing.T) {
		p, qt := wm.GetFormattedWeight("q.weight", ClassMatMul)
		assert.Equal(t, backend.QUANT_Q_8_0, qt)
		raw, got := UnwrapWeight(p)
		assert.Equal(t, backend.QUANT_Q_8_0, got)
		assert.Equal(t, int64(2*34), raw.Size())
		again, _ := wm.GetFormattedWeight("q.weight", ClassMatMul)
		assert.Equal(t, raw.Uintptr(), again.Uintptr(), "uploaded once")
	})
	t.Run("a table comes back as the plain buffer", func(t *testing.T) {
		p, qt := wm.GetFormattedWeight("f.weight", ClassLookup)
		assert.Equal(t, backend.QUANT_FP_32, qt)
		_, wrapped := p.(FormattedWeight)
		assert.False(t, wrapped)
	})
	t.Run("a small tensor is float32", func(t *testing.T) {
		p, qt := wm.GetFormattedWeight("f.bias", ClassSmall)
		assert.Equal(t, backend.QUANT_FP_32, qt)
		assert.Equal(t, int64(8), p.Size())
	})
	t.Run("no loader", func(t *testing.T) {
		p, _ := (*ModelLoader)(nil).GetFormattedWeight("x", ClassMatMul)
		assert.Nil(t, p)
	})
	t.Run("closing the loader frees them", func(t *testing.T) {
		d := &freeCounter{GPUDriver: wm.Base.Gpuer.Driver}
		wm.Base.Gpuer.Driver = d
		defer func() { wm.Base.Gpuer.Driver = d.GPUDriver }()
		wm.Close()
		assert.Equal(t, 3, d.freed)
		assert.Empty(t, wm.formatted)
	})
}

// freeCounter counts the buffers handed back to the driver.
type freeCounter struct {
	backend.GPUDriver
	freed int
}

func (d *freeCounter) Free(p backend.DevicePtr) error {
	d.freed++
	return d.GPUDriver.Free(p)
}

func TestModelLoader_GetOptionalFormattedWeight(t *testing.T) {
	t.Run("a missing weight is nil", func(t *testing.T) {
		wm := ggufLoader(t)
		assert.NotNil(t, wm.GetOptionalFormattedWeight("q.weight", ClassMatMul))
		assert.Nil(t, wm.GetOptionalFormattedWeight("missing.weight", ClassMatMul))
		assert.Nil(t, (*ModelLoader)(nil).GetOptionalFormattedWeight("q.weight", ClassMatMul))
	})
}

func TestModelLoader_ResolveOptionalMatMul(t *testing.T) {
	t.Run("weight with and without bias", func(t *testing.T) {
		wm := ggufLoader(t)
		w, bias := wm.ResolveOptionalMatMul("f")
		assert.IsType(t, FormattedWeight{}, w)
		require.NotNil(t, bias)
		assert.Equal(t, int64(8), bias.Size())
		w, bias = wm.ResolveOptionalMatMul("q")
		assert.NotNil(t, w)
		assert.Nil(t, bias)
	})
}

func TestModelLoader_rawTensor(t *testing.T) {
	t.Run("only stored tensors with a device format", func(t *testing.T) {
		wm := ggufLoader(t)
		info, src, ok := wm.rawTensor("q.weight")
		require.True(t, ok)
		assert.Equal(t, backend.QUANT_Q_8_0, src)
		assert.Equal(t, []uint64{32, 2}, info.Dims)
		assert.Len(t, info.Data, 2*34)
		for _, name := range []string{"missing", "i.weight"} {
			_, _, ok = wm.rawTensor(name)
			assert.False(t, ok, name)
		}
		_, _, ok = (&ModelLoader{}).rawTensor("q.weight")
		assert.False(t, ok, "no reader")
	})
}

// rowMajorProvider hands out its tensor raw, outermost dimension first.
type rowMajorProvider struct {
	memoryTensorProvider
	info formats.TensorInfo
}

func (p *rowMajorProvider) GetTensorInfo(name string) (formats.TensorInfo, bool) {
	return p.info, name == p.info.Name
}

// eitherProvider says itself in which order the shape is listed.
type eitherProvider struct{ rowMajorProvider }

func (p *eitherProvider) GetRawTensor(name string) (formats.TensorInfo, bool, bool) {
	return p.info, false, name == p.info.Name
}

func TestRawTensor(t *testing.T) {
	info := formats.TensorInfo{Name: "w", Type: 1, Dims: []uint64{2, 3}, Data: make([]byte, 12)}
	rows := rowMajorProvider{info: info}
	file := ggufReader(t, rawTensorFile{"w", 0, []uint64{2, 1}, make([]byte, 8)})
	cases := []struct {
		name     string
		provider TensorFloat32Provider
		bytes    int
		rowMajor bool
	}{
		{"safetensors", &rows, 12, true},
		{"a reader that knows the order", &eitherProvider{rows}, 12, false},
		{"gguf", file, 8, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data, _, shape, rowMajor, ok := RawTensor(tc.provider, "w")
			require.True(t, ok)
			assert.Len(t, data, tc.bytes)
			assert.Len(t, shape, 2)
			assert.Equal(t, tc.rowMajor, rowMajor)
			_, _, _, _, ok = RawTensor(tc.provider, "missing")
			assert.False(t, ok)
		})
	}
	t.Run("no raw access", func(t *testing.T) {
		_, _, _, _, ok := RawTensor(&memoryTensorProvider{}, "w")
		assert.False(t, ok)
		_, _, _, _, ok = RawTensor((*gguf.Reader)(nil), "w")
		assert.False(t, ok)
	})
}

func TestUploadMatMulWeight(t *testing.T) {
	t.Run("uploads as stored or leaves it to the caller", func(t *testing.T) {
		g := testGpuer(t)
		p := &rowMajorProvider{info: formats.TensorInfo{Name: "w", Type: 8, Dims: []uint64{2, 32}, Data: make([]byte, 68)}}
		w, err := UploadMatMulWeight(g, p, "w")
		require.NoError(t, err)
		_, qt := UnwrapWeight(w)
		assert.Equal(t, backend.QUANT_Q_8_0, qt)
		FreeWeight(g.Driver, w)

		w, err = UploadMatMulWeight(g, p, "missing")
		assert.NoError(t, err)
		assert.Nil(t, w, "the caller keeps its own upload")
		p.info.Type = 26
		w, err = UploadMatMulWeight(g, p, "w")
		assert.NoError(t, err)
		assert.Nil(t, w)
		p.info.Type, p.info.Data = 8, make([]byte, 5)
		_, err = UploadMatMulWeight(g, p, "w")
		assert.ErrorContains(t, err, "\"w\"")
	})
}

func TestFreeWeight(t *testing.T) {
	t.Run("frees once and ignores nil", func(t *testing.T) {
		d, _ := newCPUDriver(t)
		c := &freeCounter{GPUDriver: d}
		p, err := d.Alloc(4)
		require.NoError(t, err)
		FreeWeight(c, FormattedWeight{DevicePtr: p})
		FreeWeight(c, nil)
		FreeWeight(nil, p)
		assert.Equal(t, 1, c.freed)
	})
}

func TestUploadMatMulBytes(t *testing.T) {
	t.Run("uploads valid data only", func(t *testing.T) {
		g := testGpuer(t)
		w, err := UploadMatMulBytes(g, make([]byte, 68), 8, []uint64{32, 2}, false)
		require.NoError(t, err)
		p, qt := UnwrapWeight(w)
		assert.Equal(t, backend.QUANT_Q_8_0, qt)
		assert.Equal(t, int64(68), p.Size())
		FreeWeight(g.Driver, w)
		_, err = UploadMatMulBytes(g, make([]byte, 8), 26, []uint64{2}, false)
		assert.ErrorContains(t, err, "no device format")
		_, err = UploadMatMulBytes(g, make([]byte, 5), 8, []uint64{2, 32}, true)
		assert.Error(t, err, "short data")
	})
}

func TestSliceThirds(t *testing.T) {
	data := []byte{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	t.Run("GGUF order: rows last", func(t *testing.T) {
		parts, shape, ok := SliceThirds(data, []uint64{4, 3}, false)
		require.True(t, ok)
		assert.Equal(t, []uint64{4, 1}, shape)
		assert.Equal(t, []byte{4, 5, 6, 7}, parts[1])
	})
	t.Run("row-major order: rows first", func(t *testing.T) {
		parts, shape, ok := SliceThirds(data, []uint64{3, 4}, true)
		require.True(t, ok)
		assert.Equal(t, []uint64{1, 4}, shape)
		assert.Equal(t, []byte{8, 9, 10, 11}, parts[2])
	})
	t.Run("rows not divisible by three", func(t *testing.T) {
		_, _, ok := SliceThirds(data, []uint64{4, 4}, false)
		assert.False(t, ok)
	})
	t.Run("bytes that do not divide", func(t *testing.T) {
		_, _, ok := SliceThirds(data[:10], []uint64{4, 3}, false)
		assert.False(t, ok)
	})
}
