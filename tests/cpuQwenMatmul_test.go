package tests

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	cpumath "github.com/siherrmann/gpuer/platform/cpu/math"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

// TODO: add comment
func TestCPUQwenMatmul(t *testing.T) {
	requireE2E(t)
	path := cachedModelPath(t, QWEN_HYBRID_MODEL)
	r, err := gguf.ParseFile(path)
	require.NoError(t, err)
	defer r.Close()

	drv := cpu.NewDriver()
	require.NoError(t, drv.Init())
	eng := cpumath.NewMathEngine(drv)
	ctx := backend.DriverContext{Driver: drv}

	type wt struct {
		name    string
		k, n    int
		qt      backend.QuantType
		bytes   []byte
		ptr     backend.DevicePtr
		typeTag uint32
	}
	var ws []wt
	typeCount := map[uint32]int{}
	var skipped []string
	for _, ti := range r.Tensors() {
		if len(ti.Dims) != 2 || strings.Contains(ti.Name, "token_embd") {
			continue
		}
		var qt backend.QuantType
		switch ti.Type {
		case 2:
			qt = backend.QUANT_Q_4_0
		case 8:
			qt = backend.QUANT_Q_8_0
		case 12:
			qt = backend.QUANT_Q_4_K
		case 13:
			qt = backend.QUANT_Q_5_K
		case 14:
			qt = backend.QUANT_Q_6_K
		default:
			skipped = append(skipped, fmt.Sprintf("%s(type %d)", ti.Name, ti.Type))
			continue
		}
		typeCount[ti.Type]++
		ws = append(ws, wt{name: ti.Name, k: int(ti.Dims[0]), n: int(ti.Dims[1]), qt: qt,
			bytes: ti.Data, ptr: cpu.WrapBytes(ti.Data), typeTag: ti.Type})
	}
	require.NotEmpty(t, ws)
	sort.Slice(ws, func(i, j int) bool { return ws[i].name < ws[j].name })
	var totalBytes int64
	for _, w := range ws {
		totalBytes += int64(len(w.bytes))
	}
	t.Logf("weight matrices: %d, %.2f GB, by ggml type: %v; skipped (types without a CPU kernel, e.g. Q4_1 which the loader requantizes to Q8_0): %d",
		len(ws), float64(totalBytes)/1e9, typeCount, len(skipped))
	if len(skipped) > 0 && len(skipped) < 12 {
		t.Logf("  skipped: %v", skipped)
	}

	maxK, maxN := 0, 0
	for _, w := range ws {
		if w.k > maxK {
			maxK = w.k
		}
		if w.n > maxN {
			maxN = w.n
		}
	}
	rng := rand.New(rand.NewSource(1))
	const maxM = 64
	act := make([]float32, maxM*maxK)
	for i := range act {
		act[i] = rng.Float32()*2 - 1
	}
	aPtr := wrapF32(act)
	out := make([]float32, maxM*maxN)
	cPtr := wrapF32(out)

	sweep := func(m int) time.Duration {
		start := time.Now()
		for _, w := range ws {
			require.NoError(t, eng.QuantizedMatMul(ctx, aPtr, w.ptr, cPtr, m, w.n, w.k, false, true, w.qt))
		}
		return time.Since(start)
	}

	t.Logf("warm-up (first touch of the mapped file)...")
	warm := sweep(1)
	t.Logf("  warm-up sweep: %v", warm.Round(time.Millisecond))

	best := func(m, reps int) time.Duration {
		b := time.Duration(math.MaxInt64)
		for i := 0; i < reps; i++ {
			if d := sweep(m); d < b {
				b = d
			}
		}
		return b
	}
	dec := best(1, 5)
	t.Logf("DECODE  full-model matmul sweep, M=1 : %8.1f ms  => %.2f tok/s (matmul-bound ceiling)  weight stream %.1f GB/s",
		float64(dec.Microseconds())/1000, 1/dec.Seconds(), float64(totalBytes)/dec.Seconds()/1e9)
	for _, m := range []int{8, 32, 64} {
		d := best(m, 2)
		t.Logf("PREFILL full-model matmul sweep, M=%-2d: %8.1f ms  => %.1f tok/s  (%.0f GFLOP/s effective)",
			m, float64(d.Microseconds())/1000, float64(m)/d.Seconds(),
			2*float64(m)*float64(totalBytes)/0.5625/d.Seconds()/1e9)

	}

	seen := map[string]bool{}
	for _, w := range ws {
		key := fmt.Sprintf("%d/%dx%d", w.typeTag, w.n, w.k)
		if seen[key] {
			continue
		}
		seen[key] = true
		const batch = 40
		bestT := time.Duration(math.MaxInt64)
		for rep := 0; rep < 3; rep++ {
			s := time.Now()
			for i := 0; i < batch; i++ {
				require.NoError(t, eng.QuantizedMatMul(ctx, aPtr, w.ptr, cPtr, 1, w.n, w.k, false, true, w.qt))
			}
			if d := time.Since(s) / batch; d < bestT {
				bestT = d
			}
		}
		t.Logf("  class ggml=%d N=%-6d K=%-5d %6.1f MB  cache-warm M=1: %7.3f ms (%.1f GB/s)   e.g. %s",
			w.typeTag, w.n, w.k, float64(len(w.bytes))/1e6, float64(bestT.Nanoseconds())/1e6,
			float64(len(w.bytes))/bestT.Seconds()/1e9, w.name)
	}

	var legacyBytes int64
	var legacyTime time.Duration
	big := append([]wt(nil), ws...)
	sort.Slice(big, func(i, j int) bool { return len(big[i].bytes) > len(big[j].bytes) })
	done := 0
	for _, w := range big {
		if (w.qt != backend.QUANT_Q_4_0 && w.qt != backend.QUANT_Q_8_0) || len(w.bytes) > 400<<20 {
			continue
		}
		s := time.Now()
		legacyQuantMatVec(act[:w.k], w.bytes, out[:w.n], w.n, w.k, w.qt)
		legacyTime += time.Since(s)
		legacyBytes += int64(len(w.bytes))
		if done++; done == 3 {
			break
		}
	}
	if legacyBytes > 0 {
		perGB := legacyTime.Seconds() / (float64(legacyBytes) / 1e9)
		t.Logf("LEGACY  (dequantize-all + scalar loop): %.2f s/GB measured on %d tensors => ~%.1f s/token extrapolated to %.1f GB (%.3f tok/s)",
			perGB, done, perGB*float64(totalBytes)/1e9, float64(totalBytes)/1e9, 1/(perGB*float64(totalBytes)/1e9))
	}

	var worst float64
	checked := 0
	for _, w := range ws {
		if w.qt != backend.QUANT_Q_4_0 && w.qt != backend.QUANT_Q_8_0 {
			continue
		}
		if checked >= 6 {
			break
		}
		checked++
		rows := 48
		if rows > w.n {
			rows = w.n
		}
		require.NoError(t, eng.QuantizedMatMul(ctx, aPtr, w.ptr, cPtr, 1, w.n, w.k, false, true, w.qt))
		var errNum, errDen float64
		row := make([]float32, w.k)
		rb := len(w.bytes) / w.n
		for j := 0; j < rows; j++ {
			refDequantRow(w.bytes[j*rb:(j+1)*rb], row, w.k, w.qt)
			var s float64
			for p := 0; p < w.k; p++ {
				s += float64(act[p]) * float64(row[p])
			}
			d := float64(out[j]) - s
			errNum += d * d
			errDen += s * s
		}
		rel := math.Sqrt(errNum / errDen)
		if rel > worst {
			worst = rel
		}
		t.Logf("  accuracy %-32s rel RMS error vs float reference: %.4f%%", w.name, rel*100)
	}
	require.Less(t, worst, 0.02, "int8-activation path drifted more than 2%% from the float reference")

	for _, w := range ws {
		if w.qt != backend.QUANT_Q_6_K {
			continue
		}
		require.NoError(t, eng.QuantizedMatMul(ctx, aPtr, w.ptr, cPtr, 1, w.n, w.k, false, true, w.qt))
		const rows = 48
		rb := len(w.bytes) / w.n
		deq := make([]float32, rows*w.k)
		require.NoError(t, eng.Dequantize(ctx, cpu.WrapBytes(w.bytes[:rows*rb]), wrapF32(deq), rows*w.k, backend.QUANT_Q_6_K))
		var errNum, errDen float64
		for j := 0; j < rows; j++ {
			var s float64
			for p := 0; p < w.k; p++ {
				s += float64(act[p]) * float64(deq[j*w.k+p])
			}
			d := float64(out[j]) - s
			errNum += d * d
			errDen += s * s
		}
		rel := math.Sqrt(errNum / errDen)
		t.Logf("  accuracy %-32s rel RMS error vs float reference: %.4f%%", w.name+" (Q6_K)", rel*100)
		require.Less(t, rel, 0.02)
	}
}

func wrapF32(s []float32) *cpu.DevicePtr {
	return cpu.WrapBytes(unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4))
}

func half(b []byte) float32 {
	h := uint16(b[0]) | uint16(b[1])<<8
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1F
	mant := uint32(h & 0x3FF)
	switch {
	case exp == 0 && mant == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		return float32(math.Copysign(float64(mant)/1024*math.Pow(2, -14), float64(int32(sign>>31)*-2+1)))
	case exp == 0x1F:
		return math.Float32frombits(sign | 0x7F800000 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
}

// TODO: add comment
func refDequantRow(row []byte, out []float32, k int, qt backend.QuantType) {
	switch qt {
	case backend.QUANT_Q_4_0:
		for b := 0; b < k/32; b++ {
			blk := row[b*18:]
			d := half(blk)
			for i := 0; i < 16; i++ {
				out[b*32+i] = float32(int(blk[2+i]&0x0F)-8) * d
				out[b*32+i+16] = float32(int(blk[2+i]>>4)-8) * d
			}
		}
	case backend.QUANT_Q_8_0:
		for b := 0; b < k/32; b++ {
			blk := row[b*34:]
			d := half(blk)
			for i := 0; i < 32; i++ {
				out[b*32+i] = float32(int8(blk[2+i])) * d
			}
		}
	}
}

// TODO: add comment
func legacyQuantMatVec(a []float32, w []byte, out []float32, n, k int, qt backend.QuantType) {
	deq := make([]float32, n*k)
	rb := len(w) / n
	for j := 0; j < n; j++ {
		refDequantRow(w[j*rb:(j+1)*rb], deq[j*k:(j+1)*k], k, qt)
	}
	for j := 0; j < n; j++ {
		var s float32
		for p := 0; p < k; p++ {
			s += a[p] * deq[j*k+p]
		}
		out[j] = s
	}
}
