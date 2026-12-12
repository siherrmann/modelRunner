package core

import (
	"encoding/binary"
	"math"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
)

func testGpuer(t *testing.T) *gpuer.Gpuer {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	return g
}

func readBack(t *testing.T, g *gpuer.Gpuer, p backend.DevicePtr, n int64) []byte {
	t.Helper()
	out := make([]byte, n)
	require.NoError(t, g.Driver.MemcpyD2H(out, p))
	return out
}

func bf16Of(v float32) uint16 { return uint16(math.Float32bits(v) >> 16) }

func TestUploadFormatted(t *testing.T) {
	g := testGpuer(t)
	const rows, cols = 12, 64
	vals := make([]float32, rows*cols)
	for i := range vals {
		vals[i] = float32(math.Sin(float64(i)*0.173)) * float32(1+i%5)
	}
	bf := make([]byte, len(vals)*2)
	ref := make([]float32, len(vals)) // what the bf16 file holds
	for i, v := range vals {
		binary.LittleEndian.PutUint16(bf[2*i:], bf16Of(v))
		ref[i] = math.Float32frombits(uint32(bf16Of(v)) << 16)
	}

	t.Run("same type is a byte copy", func(t *testing.T) {
		p, err := UploadFormatted(g, bf, backend.QUANT_BF_16, int64(len(vals)), cols, backend.QUANT_BF_16)
		require.NoError(t, err)
		assert.Equal(t, bf, readBack(t, g, p, int64(len(bf))))
	})
	t.Run("bf16 to float32 is exact", func(t *testing.T) {
		p, err := UploadFormatted(g, bf, backend.QUANT_BF_16, int64(len(vals)), cols, backend.QUANT_FP_32)
		require.NoError(t, err)
		got := readBack(t, g, p, int64(len(vals))*4)
		for i := range vals {
			require.Equal(t, ref[i], math.Float32frombits(binary.LittleEndian.Uint32(got[4*i:])), "value %d", i)
		}
	})
	t.Run("bf16 to fp16 keeps the value to fp16 precision", func(t *testing.T) {
		p, err := UploadFormatted(g, bf, backend.QUANT_BF_16, int64(len(vals)), cols, backend.QUANT_FP_16)
		require.NoError(t, err)
		require.Equal(t, int64(len(vals))*2, p.Size())
		got := readBack(t, g, p, p.Size())
		dp, err := g.Driver.Alloc(int64(len(vals)) * 4)
		require.NoError(t, err)
		stream, err := g.Driver.CreateStream()
		require.NoError(t, err)
		defer g.Driver.DestroyStream(stream)
		rec := backend.NewRec(g.Engine, backend.DriverContext{Driver: g.Driver, Stream: stream})
		rec.Call("Dequantize", rec.Ext(p), rec.Ext(dp), len(vals), backend.QUANT_FP_16)
		require.NoError(t, rec.RunOnce(nil))
		back := readBack(t, g, dp, int64(len(vals))*4)
		_ = got
		for i := range vals {
			v := math.Float32frombits(binary.LittleEndian.Uint32(back[4*i:]))
			require.InDelta(t, ref[i], v, math.Abs(float64(ref[i]))*1e-3+1e-6, "value %d", i)
		}
	})
	t.Run("bf16 to q8_0 stays within half a quantisation step", func(t *testing.T) {
		p, err := UploadFormatted(g, bf, backend.QUANT_BF_16, int64(len(vals)), cols, backend.QUANT_Q_8_0)
		require.NoError(t, err)
		require.Equal(t, FormatBytes(backend.QUANT_Q_8_0, int64(len(vals)), cols), p.Size())
		q := readBack(t, g, p, p.Size())
		for b := 0; b < len(vals)/32; b++ {
			blk := q[b*34 : (b+1)*34]
			d := fp16Bits(binary.LittleEndian.Uint16(blk))
			for j := 0; j < 32; j++ {
				v := float32(int8(blk[2+j])) * d
				require.InDelta(t, ref[b*32+j], v, float64(d)*(0.5+127.0/2048)+1e-6, "block %d elem %d", b, j)
			}
		}
	})
	t.Run("a chunked upload equals a single-chunk upload", func(t *testing.T) {
		whole, err := UploadFormatted(g, bf, backend.QUANT_BF_16, int64(len(vals)), cols, backend.QUANT_Q_8_0)
		require.NoError(t, err)
		saved := uploadChunkElems
		uploadChunkElems = 256
		defer func() { uploadChunkElems = saved }()
		chunked, err := UploadFormatted(g, bf, backend.QUANT_BF_16, int64(len(vals)), cols, backend.QUANT_Q_8_0)
		require.NoError(t, err)
		assert.Equal(t, readBack(t, g, whole, whole.Size()), readBack(t, g, chunked, chunked.Size()))
	})
	t.Run("unsupported conversions are refused", func(t *testing.T) {
		_, err := UploadFormatted(g, bf, backend.QUANT_BF_16, int64(len(vals)), 50, backend.QUANT_Q_8_0)
		assert.Error(t, err, "rows that are not whole blocks")
		_, err = UploadFormatted(g, bf, backend.QUANT_BF_16, int64(len(vals)), cols, backend.QUANT_Q_4_K)
		assert.Error(t, err)
		_, err = UploadFormatted(g, bf[:10], backend.QUANT_BF_16, int64(len(vals)), cols, backend.QUANT_FP_32)
		assert.Error(t, err, "short data")
	})
}

func fp16Bits(h uint16) float32 {
	sign := float32(1)
	if h&0x8000 != 0 {
		sign = -1
	}
	e := int(h>>10) & 0x1F
	m := float32(h & 0x3FF)
	switch e {
	case 0:
		return sign * m * float32(math.Pow(2, -24))
	case 31:
		return float32(math.Inf(int(sign)))
	}
	return sign * (1 + m/1024) * float32(math.Pow(2, float64(e-15)))
}

func TestFormatAndUpload(t *testing.T) {
	g := testGpuer(t)
	const cols = 64
	vals := make([]byte, 2*cols*4)
	for i := 0; i < cols*4; i++ {
		binary.LittleEndian.PutUint16(vals[2*i:], bf16Of(float32(i)*0.01))
	}
	pol := DefaultFormatPolicy
	pol.LookupMinBytes = 1 // quantise even this tiny table
	if CapsOf(g.Engine).QuantizeQ8_0 {
		p, f, err := FormatAndUpload(g, vals, backend.QUANT_BF_16, cols*4, cols, ClassLookup, pol)
		require.NoError(t, err)
		assert.Equal(t, backend.QUANT_Q_8_0, f.Type)
		assert.Equal(t, FormatBytes(backend.QUANT_Q_8_0, cols*4, cols), p.Size())
	}
	p, f, err := FormatAndUpload(g, vals, backend.QUANT_BF_16, cols*4, cols, ClassSmall, pol)
	require.NoError(t, err)
	assert.Equal(t, backend.QUANT_FP_32, f.Type)
	assert.Equal(t, int64(cols*4*4), p.Size())
}

// TestQuantizerGPUMatchesCPU compares the Q8_0 bytes of the GPU kernel with the CPU kernel (the reference) for all three source types.
// Needs the real backend: CODER_E2E=1.
func TestQuantizerGPUMatchesCPU(t *testing.T) {
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real backend: set CODER_E2E=1")
	}
	if gpuer.DetectPlatform() == gpuer.PLATFORM_CPU {
		t.Skip("no GPU on this machine")
	}
	gg, err := gpuer.New(gpuer.PLATFORM_AUTO)
	require.NoError(t, err)
	cg, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	const n = 32 * 4096
	f32 := make([]byte, n*4)
	f16 := make([]byte, n*2)
	bf := make([]byte, n*2)
	for i := 0; i < n; i++ {
		v := float32(math.Sin(float64(i)*0.0371)) * float32(1+i%11) * float32(math.Exp(float64(i%97)/40-1))
		binary.LittleEndian.PutUint32(f32[4*i:], math.Float32bits(v))
		binary.LittleEndian.PutUint16(f16[2*i:], f16Of(v))
		binary.LittleEndian.PutUint16(bf[2*i:], bf16Of(v))
	}
	for _, tc := range []struct {
		name string
		src  backend.QuantType
		data []byte
	}{{"f32", backend.QUANT_FP_32, f32}, {"f16", backend.QUANT_FP_16, f16}, {"bf16", backend.QUANT_BF_16, bf}} {
		t.Run(tc.name, func(t *testing.T) {
			pg, err := UploadFormatted(gg, tc.data, tc.src, n, 4096, backend.QUANT_Q_8_0)
			require.NoError(t, err)
			pc, err := UploadFormatted(cg, tc.data, tc.src, n, 4096, backend.QUANT_Q_8_0)
			require.NoError(t, err)
			a, b := readBack(t, gg, pg, pg.Size()), readBack(t, cg, pc, pc.Size())
			diff := 0
			for i := range a {
				if a[i] != b[i] {
					diff++
				}
			}
			assert.Zero(t, diff, "differing bytes of %d", len(a))
		})
	}
}

func f16Of(v float32) uint16 {
	// round-to-nearest-even binary16 of a finite value in range
	b := math.Float32bits(v)
	sign := uint16(b>>16) & 0x8000
	e := int32(b>>23)&0xFF - 127 + 15
	m := b & 0x7FFFFF
	switch {
	case e >= 31:
		return sign | 0x7C00
	case e <= 0:
		if e < -10 {
			return sign
		}
		m |= 0x800000
		s := uint32(14 - e)
		r := m >> s
		rem := m & (1<<s - 1)
		if rem > 1<<(s-1) || (rem == 1<<(s-1) && r&1 == 1) {
			r++
		}
		return sign | uint16(r)
	}
	r := m >> 13
	rem := m & 0x1FFF
	h := uint32(e)<<10 | r
	if rem > 0x1000 || (rem == 0x1000 && r&1 == 1) {
		h++
	}
	return sign | uint16(h)
}
