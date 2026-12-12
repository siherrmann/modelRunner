package prog

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

func TestNew(t *testing.T) {
	t.Run("engine from the weight manager", func(t *testing.T) {
		b, _ := cpuBuilder(t)
		require.NoError(t, b.Err())
		assert.NotNil(t, b.Rec())
		assert.NotNil(t, b.eng)
	})
	t.Run("engine from the model loader", func(t *testing.T) {
		d, eng := cpuEngine(t)
		g := &gpuer.Gpuer{Driver: d, Engine: eng}
		b := New(core.GPUContext{Driver: d, Weights: &core.ModelLoader{Base: &core.BaseModelRunner{Gpuer: g}}})
		require.NoError(t, b.Err())
		assert.NotNil(t, b.Rec())
	})
	t.Run("no engine fails the recording", func(t *testing.T) {
		b := New(core.GPUContext{})
		assert.ErrorContains(t, b.Err(), "no MathEngine")
		assert.Nil(t, b.Rec())
	})
}

func TestBuilder_Err(t *testing.T) {
	t.Run("fresh builder has no error", func(t *testing.T) {
		b, _ := cpuBuilder(t)
		assert.NoError(t, b.Err())
	})
	t.Run("recorder error surfaces", func(t *testing.T) {
		b, _ := cpuBuilder(t)
		b.Call("NoSuchMethod")
		assert.ErrorContains(t, b.Err(), "NoSuchMethod")
	})
	t.Run("own error wins over the recorder", func(t *testing.T) {
		b, _ := cpuBuilder(t)
		b.fail(errors.New("first"))
		b.Call("NoSuchMethod")
		assert.EqualError(t, b.Err(), "first")
	})
	t.Run("no recorder and no error", func(t *testing.T) {
		assert.NoError(t, (&Builder{}).Err())
	})
}

func TestBuilder_Rec(t *testing.T) {
	t.Run("returns the recorder", func(t *testing.T) {
		b, _ := cpuBuilder(t)
		assert.Same(t, b.rec, b.Rec())
	})
}

func TestBuilder_Len(t *testing.T) {
	t.Run("counts recorded ops", func(t *testing.T) {
		b, d := cpuBuilder(t)
		x := upload(t, d, make([]float32, 4))
		assert.Equal(t, 0, b.Len())
		b.Scale(x, x, 4, 2)
		b.ReLU(x, x, 4)
		assert.Equal(t, 2, b.Len())
	})
	t.Run("no recorder is zero", func(t *testing.T) {
		assert.Equal(t, 0, New(core.GPUContext{}).Len())
	})
}

func TestBuilder_Slot(t *testing.T) {
	t.Run("same pointer and size is the same slot", func(t *testing.T) {
		b, d := cpuBuilder(t)
		x := upload(t, d, make([]float32, 8))
		s := b.Slot(x)
		assert.NotZero(t, s)
		assert.Equal(t, s, b.Slot(x))
		assert.NotEqual(t, s, b.Slot(x.Offset(0, 16)))
	})
	t.Run("symbolic plan memory maps to its own slot", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		in := p.Input(16)
		assert.Equal(t, in.(*Sym).root, p.Slot(in))
	})
	t.Run("no recorder is slot zero", func(t *testing.T) {
		d, _ := cpuEngine(t)
		x, err := d.Alloc(16)
		require.NoError(t, err)
		defer d.Free(x)
		assert.Zero(t, New(core.GPUContext{}).Slot(x))
	})
}

func TestBuilder_Call(t *testing.T) {
	t.Run("pointers, nil pointers and pointer slices are converted", func(t *testing.T) {
		b, d := cpuBuilder(t)
		bufs := devBufs(t, d, 3, 8)
		b.Call("LayerNorm", bufs[0], bufs[1], backend.DevicePtr(nil), bufs[2], 2, 4, float32(1e-5))
		b.Call("DispatchKernel", "k", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{bufs[0], bufs[1]}, []any{})
		require.NoError(t, b.Err())
		assert.Equal(t, 2, b.Len())
	})
	t.Run("records a working op", func(t *testing.T) {
		got := runUnary(t, []float32{1, -2, 3, -4}, 4, func(b *Builder, in, out backend.DevicePtr) {
			b.Call("Scale", in, out, 4, float32(2))
		})
		assert.Equal(t, []float32{2, -4, 6, -8}, got)
	})
	t.Run("no recorder records nothing", func(t *testing.T) {
		b := New(core.GPUContext{})
		b.Call("Scale")
		assert.Equal(t, 0, b.Len())
	})
}

func TestBuilder_Do(t *testing.T) {
	t.Run("closure runs on replay with the driver context", func(t *testing.T) {
		b, d := cpuBuilder(t)
		x := upload(t, d, []float32{1})
		calls := 0
		b.Do("count", []backend.DevicePtr{x, nil}, func(ctx backend.DriverContext) error {
			calls++
			assert.NotNil(t, ctx.Driver)
			return nil
		})
		assert.Equal(t, 1, b.Len())
		require.NoError(t, b.RunOnce())
		assert.Equal(t, 1, calls)
	})
	t.Run("no recorder records nothing", func(t *testing.T) {
		b := New(core.GPUContext{})
		b.Do("x", nil, func(backend.DriverContext) error { return nil })
		assert.Equal(t, 0, b.Len())
	})
}

func TestBuilder_Copy(t *testing.T) {
	t.Run("copies bytes on replay", func(t *testing.T) {
		got := runUnary(t, []float32{1, 2, 3}, 3, func(b *Builder, in, out backend.DevicePtr) {
			b.Copy(in, out, 12)
		})
		assert.Equal(t, []float32{1, 2, 3}, got)
	})
	t.Run("copies between symbolic and real memory", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		src := upload(t, d, []float32{1, 2, 3, 4})
		mid := p.Input(16)
		dst := upload(t, d, make([]float32, 4))
		p.Copy(src, mid, 16)
		p.Copy(mid, dst, 16)
		require.NoError(t, p.RunOnce())
		assert.Equal(t, []float32{1, 2, 3, 4}, download(t, d, dst, 4))
	})
	t.Run("is one kernel call, so a compiled program replays it", func(t *testing.T) {
		b, d := cpuBuilder(t)
		b.Copy(upload(t, d, []float32{1}), upload(t, d, []float32{0}), 4)
		p, err := b.Build()
		require.NoError(t, err)
		defer p.Release()
		assert.Equal(t, 1, p.Ops())
	})
	t.Run("a size that is not whole float32 values fails the recording", func(t *testing.T) {
		b, d := cpuBuilder(t)
		b.Copy(upload(t, d, []float32{1}), upload(t, d, []float32{0}), 3)
		assert.Error(t, b.Err())
	})
	t.Run("no recorder records nothing", func(t *testing.T) {
		p := NewPlan(nil, backend.DriverContext{})
		p.Copy(nil, nil, 4)
		assert.Equal(t, 0, p.Len())
	})
}

func TestBuilder_Build(t *testing.T) {
	t.Run("compiles a replayable program", func(t *testing.T) {
		b, d := cpuBuilder(t)
		x := upload(t, d, []float32{1, 2})
		b.Scale(x, x, 2, 3)
		p, err := b.Build()
		require.NoError(t, err)
		defer p.Release()
		assert.Equal(t, 1, p.Ops())
		require.NoError(t, Launch(p, "scale"))
		require.NoError(t, Launch(p, "scale"))
		require.NoError(t, d.SynchronizeDevice())
		assert.Equal(t, []float32{9, 18}, download(t, d, x, 2))
	})
	t.Run("recording error fails", func(t *testing.T) {
		b, _ := cpuBuilder(t)
		b.Call("NoSuchMethod")
		_, err := b.Build()
		assert.Error(t, err)
	})
}

func TestBuilder_RunOnce(t *testing.T) {
	t.Run("replays once", func(t *testing.T) {
		got := runUnary(t, []float32{-1, 1}, 2, func(b *Builder, in, out backend.DevicePtr) { b.ReLU(in, out, 2) })
		assert.Equal(t, []float32{0, 1}, got)
	})
	t.Run("recording error fails", func(t *testing.T) {
		assert.ErrorContains(t, New(core.GPUContext{}).RunOnce(), "no MathEngine")
	})
}

func TestLaunch(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		b, d := cpuBuilder(t)
		x := upload(t, d, []float32{1})
		b.Scale(x, x, 1, 2)
		p, err := b.Build()
		require.NoError(t, err)
		defer p.Release()
		assert.NoError(t, Launch(p, "what"))
	})
	t.Run("failing op is wrapped with what", func(t *testing.T) {
		b, d := cpuBuilder(t)
		x := upload(t, d, []float32{1})
		b.Dispatch("no-such-kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{x}, nil)
		p, err := b.Build()
		require.NoError(t, err)
		defer p.Release()
		err = Launch(p, "step")
		assert.ErrorContains(t, err, "step: ")
		assert.ErrorIs(t, err, backend.ErrBatchUnsupported)
	})
}

func TestBuilder_MatMul(t *testing.T) {
	// A weight in the device format of the weight-format rule multiplies to the same result as the float32 weight it was made
	// from (to the precision of the format), for few rows (fused GEMV) and many rows (the m > 16 path).
	t.Run("formatted weight matches the float32 weight", func(t *testing.T) {
		d, eng := cpuEngine(t)
		g := &gpuer.Gpuer{Driver: d, Engine: eng}

		const k, n = 64, 24
		wv := make([]float32, n*k)
		bf := make([]byte, 2*n*k)
		for i := range wv {
			v := float32(math.Sin(float64(i)*0.31)) * 0.5
			u := uint16(math.Float32bits(v) >> 16)
			binary.LittleEndian.PutUint16(bf[2*i:], u)
			wv[i] = math.Float32frombits(uint32(u) << 16)
		}
		for _, dst := range []backend.QuantType{backend.QUANT_Q_8_0, backend.QUANT_FP_16} {
			ptr, err := core.UploadFormatted(g, bf, backend.QUANT_BF_16, n*k, k, dst)
			require.NoError(t, err)
			w := core.FormattedWeight{DevicePtr: ptr, Format: dst}
			for _, m := range []int{3, 40} {
				x := make([]float32, m*k)
				for i := range x {
					x[i] = float32(math.Cos(float64(i) * 0.17))
				}
				p := NewPlan(eng, backend.DriverContext{Driver: d})
				in, out := p.Input(int64(m*k*4)), p.Input(int64(m*n*4))
				p.MatMul(in, w, out, m, n, k, false, true)
				c, err := p.Build()
				require.NoError(t, err)
				require.NoError(t, d.MemcpyH2D(c.Ptr(in), f32b(x)))
				require.NoError(t, c.Run())
				raw := make([]byte, m*n*4)
				require.NoError(t, d.MemcpyD2H(raw, c.Ptr(out)))
				got := core.BytesToFloat32(raw)
				for r := 0; r < m; r++ {
					for j := 0; j < n; j++ {
						var want float64
						for q := 0; q < k; q++ {
							want += float64(x[r*k+q]) * float64(wv[j*k+q])
						}
						require.InDelta(t, want, float64(got[r*n+j]), 0.05, "%v m=%d row %d col %d", dst, m, r, j)
					}
				}
				c.Release()
			}
		}
	})

	// q8Weight returns a Q8_0 weight [n, k] uploaded through the weight-format rule and its float32 values.
	q8Weight := func(t *testing.T, n, k int) (core.FormattedWeight, []float32) {
		d, eng := cpuEngine(t)
		g := &gpuer.Gpuer{Driver: d, Engine: eng}
		wv := make([]float32, n*k)
		bf := make([]byte, 2*n*k)
		for i := range wv {
			v := float32(math.Sin(float64(i)*0.23)) * 0.5
			u := uint16(math.Float32bits(v) >> 16)
			binary.LittleEndian.PutUint16(bf[2*i:], u)
			wv[i] = math.Float32frombits(uint32(u) << 16)
		}
		ptr, err := core.UploadFormatted(g, bf, backend.QUANT_BF_16, int64(n*k), int64(k), backend.QUANT_Q_8_0)
		require.NoError(t, err)
		t.Cleanup(func() { _ = d.Free(ptr) })
		return core.FormattedWeight{DevicePtr: ptr, Format: backend.QUANT_Q_8_0}, wv
	}

	// longMatMul runs m=20 rows against a Q8_0 weight on an engine with an fp16 GEMM, the dequantise-to-fp16 path, with temp
	// supplying the scratch when set, and checks the product.
	longMatMul := func(t *testing.T, temp func(d backend.GPUDriver) *TempBuffers) {
		const m, n, k = 20, 8, 32
		d, eng := cpuEngine(t)
		w, wv := q8Weight(t, n, k)
		p := NewPlan(halfEngine{eng}, backend.DriverContext{Driver: d})
		if temp != nil {
			p.Temp = temp(d)
		}
		in, out := p.Input(m*k*4), p.Input(m*n*4)
		p.MatMul(in, w, out, m, n, k, false, true)
		assert.Equal(t, 3, p.Len())
		c, err := p.Build()
		require.NoError(t, err)
		defer c.Release()
		x := make([]float32, m*k)
		for i := range x {
			x[i] = float32(math.Cos(float64(i) * 0.11))
		}
		require.NoError(t, d.MemcpyH2D(c.Ptr(in), f32b(x)))
		require.NoError(t, c.Run())
		got := download(t, d, c.Ptr(out), m*n)
		for r := 0; r < m; r++ {
			for j := 0; j < n; j++ {
				var want float64
				for q := 0; q < k; q++ {
					want += float64(x[r*k+q]) * float64(wv[j*k+q])
				}
				require.InDelta(t, want, float64(got[r*n+j]), 0.05, "row %d col %d", r, j)
			}
		}
	}
	t.Run("long sequence on an fp16 GEMM expands into arena scratch", func(t *testing.T) {
		longMatMul(t, nil)
	})
	t.Run("long sequence on an fp16 GEMM expands into temp buffers", func(t *testing.T) {
		var gets, puts int
		longMatMul(t, func(d backend.GPUDriver) *TempBuffers {
			return &TempBuffers{
				Get: func(bytes int64) (backend.DevicePtr, error) {
					gets++
					p, err := d.Alloc(bytes)
					if err == nil {
						t.Cleanup(func() { _ = d.Free(p) })
					}
					return p, err
				},
				Put: func(backend.DevicePtr) { puts++ },
			}
		})
		assert.Equal(t, 2, gets)
		assert.Equal(t, 2, puts)
	})
	t.Run("temp buffer failure fails the recording", func(t *testing.T) {
		d, eng := cpuEngine(t)
		w, _ := q8Weight(t, 8, 32)
		p := NewPlan(halfEngine{eng}, backend.DriverContext{Driver: d})
		p.Temp = &TempBuffers{
			Get: func(int64) (backend.DevicePtr, error) { return nil, errors.New("full") },
			Put: func(backend.DevicePtr) {},
		}
		in, out := p.Input(20*32*4), p.Input(20*8*4)
		p.MatMul(in, w, out, 20, 8, 32, false, true)
		assert.ErrorContains(t, p.Err(), "MatMul scratch")
	})
	t.Run("float32 weight multiplies plainly in any orientation", func(t *testing.T) {
		b, d := cpuBuilder(t)
		a := upload(t, d, []float32{1, 2, 3, 4})
		w := upload(t, d, []float32{1, 0, 0, 1})
		out := upload(t, d, make([]float32, 4))
		b.MatMul(a, w, out, 2, 2, 2, false, false)
		require.NoError(t, b.RunOnce())
		assert.Equal(t, []float32{1, 2, 3, 4}, download(t, d, out, 4))
	})
	t.Run("nil weight records nothing", func(t *testing.T) {
		b, d := cpuBuilder(t)
		a := upload(t, d, []float32{1})
		b.MatMul(a, nil, a, 1, 1, 1, false, true)
		assert.Equal(t, 0, b.Len())
	})
	t.Run("formatted weight in another orientation fails", func(t *testing.T) {
		for _, tr := range [][2]bool{{true, true}, {false, false}} {
			b, d := cpuBuilder(t)
			a := upload(t, d, make([]float32, 4))
			b.MatMul(a, core.FormattedWeight{DevicePtr: a, Format: backend.QUANT_FP_16}, a, 1, 2, 2, tr[0], tr[1])
			assert.ErrorContains(t, b.Err(), "only multiplied as A x W^T")
			assert.Equal(t, 0, b.Len())
		}
	})
}

func TestBuilder_fail(t *testing.T) {
	t.Run("keeps the first error", func(t *testing.T) {
		b := &Builder{}
		b.fail(errors.New("a"))
		b.fail(errors.New("b"))
		assert.EqualError(t, b.err, "a")
	})
}

func TestBuilder_LayerNorm(t *testing.T) {
	t.Run("records", func(t *testing.T) {
		assertRecords(t, 1, func(b *Builder, x []backend.DevicePtr) { b.LayerNorm(x[0], x[1], x[2], x[3], 2, 4, 1e-5) })
	})
	t.Run("nil weight records nothing", func(t *testing.T) {
		assertRecords(t, 0, func(b *Builder, x []backend.DevicePtr) { b.LayerNorm(nil, x[1], x[2], x[3], 2, 4, 1e-5) })
	})
	t.Run("normalises a row", func(t *testing.T) {
		b, d := cpuBuilder(t)
		in := upload(t, d, []float32{1, 3})
		w := upload(t, d, []float32{1, 1})
		bias := upload(t, d, []float32{0, 0})
		out := upload(t, d, make([]float32, 2))
		b.LayerNorm(w, bias, in, out, 1, 2, 0)
		require.NoError(t, b.RunOnce())
		got := download(t, d, out, 2)
		assert.InDelta(t, -1, got[0], 1e-4)
		assert.InDelta(t, 1, got[1], 1e-4)
	})
}

func TestBuilder_Scale(t *testing.T) {
	t.Run("multiplies by the factor", func(t *testing.T) {
		got := runUnary(t, []float32{1, 2}, 2, func(b *Builder, in, out backend.DevicePtr) { b.Scale(in, out, 2, 0.5) })
		assert.Equal(t, []float32{0.5, 1}, got)
	})
}

func TestBuilder_BiasAdd(t *testing.T) {
	t.Run("adds the bias to every row", func(t *testing.T) {
		b, d := cpuBuilder(t)
		in := upload(t, d, []float32{1, 2, 3, 4})
		bias := upload(t, d, []float32{10, 20})
		b.BiasAdd(in, bias, in, 2, 2)
		require.NoError(t, b.RunOnce())
		assert.Equal(t, []float32{11, 22, 13, 24}, download(t, d, in, 4))
	})
	t.Run("nil bias records nothing", func(t *testing.T) {
		assertRecords(t, 0, func(b *Builder, x []backend.DevicePtr) { b.BiasAdd(x[0], nil, x[1], 2, 2) })
	})
}

func TestBuilder_BiasAddNCHW(t *testing.T) {
	t.Run("records", func(t *testing.T) {
		assertRecords(t, 1, func(b *Builder, x []backend.DevicePtr) { b.BiasAddNCHW(x[0], x[1], x[2], 1, 2, 4) })
	})
	t.Run("nil bias records nothing", func(t *testing.T) {
		assertRecords(t, 0, func(b *Builder, x []backend.DevicePtr) { b.BiasAddNCHW(x[0], nil, x[2], 1, 2, 4) })
	})
}

func TestBuilder_Add(t *testing.T) {
	t.Run("adds element-wise", func(t *testing.T) {
		b, d := cpuBuilder(t)
		x, y := upload(t, d, []float32{1, 2}), upload(t, d, []float32{3, 4})
		out := upload(t, d, make([]float32, 2))
		b.Add(x, y, out, 2)
		require.NoError(t, b.RunOnce())
		assert.Equal(t, []float32{4, 6}, download(t, d, out, 2))
	})
}

func TestBuilder_Mul(t *testing.T) {
	t.Run("multiplies element-wise", func(t *testing.T) {
		b, d := cpuBuilder(t)
		x, y := upload(t, d, []float32{1, 2}), upload(t, d, []float32{3, 4})
		out := upload(t, d, make([]float32, 2))
		b.Mul(x, y, out, 2)
		require.NoError(t, b.RunOnce())
		assert.Equal(t, []float32{3, 8}, download(t, d, out, 2))
	})
}

func TestBuilder_ResidualAdd(t *testing.T) {
	t.Run("accumulates", func(t *testing.T) {
		b, d := cpuBuilder(t)
		acc, r := upload(t, d, []float32{1, 2}), upload(t, d, []float32{3, 4})
		b.ResidualAdd(acc, r, 2)
		require.NoError(t, b.RunOnce())
		assert.Equal(t, []float32{4, 6}, download(t, d, acc, 2))
	})
}

func TestBuilder_AddAndScale(t *testing.T) {
	t.Run("adds then scales", func(t *testing.T) {
		b, d := cpuBuilder(t)
		x, y := upload(t, d, []float32{1, 2}), upload(t, d, []float32{3, 4})
		out := upload(t, d, make([]float32, 2))
		b.AddAndScale(x, y, out, 2, 2)
		require.NoError(t, b.RunOnce())
		assert.Equal(t, []float32{8, 12}, download(t, d, out, 2))
	})
}

func TestBuilder_SiLU(t *testing.T) {
	t.Run("zero stays zero", func(t *testing.T) {
		got := runUnary(t, []float32{0, 1}, 2, func(b *Builder, in, out backend.DevicePtr) { b.SiLU(in, out, 2) })
		assert.InDelta(t, 0, got[0], 1e-6)
		assert.InDelta(t, 1/(1+math.Exp(-1)), got[1], 1e-4)
	})
}

func TestBuilder_GELUTanh(t *testing.T) {
	t.Run("zero stays zero", func(t *testing.T) {
		got := runUnary(t, []float32{0, 3}, 2, func(b *Builder, in, out backend.DevicePtr) { b.GELUTanh(in, out, 2) })
		assert.InDelta(t, 0, got[0], 1e-6)
		assert.InDelta(t, 3, got[1], 0.01)
	})
}

func TestBuilder_ReLU(t *testing.T) {
	t.Run("clips negatives", func(t *testing.T) {
		got := runUnary(t, []float32{-1, 2}, 2, func(b *Builder, in, out backend.DevicePtr) { b.ReLU(in, out, 2) })
		assert.Equal(t, []float32{0, 2}, got)
	})
}

func TestBuilder_Sigmoid(t *testing.T) {
	t.Run("zero is a half", func(t *testing.T) {
		got := runUnary(t, []float32{0}, 1, func(b *Builder, in, out backend.DevicePtr) { b.Sigmoid(in, out, 1) })
		assert.InDelta(t, 0.5, got[0], 1e-6)
	})
}

func TestBuilder_ELU(t *testing.T) {
	t.Run("positives pass, negatives saturate", func(t *testing.T) {
		got := runUnary(t, []float32{2, -100}, 2, func(b *Builder, in, out backend.DevicePtr) { b.ELU(in, out, 2, 1) })
		assert.InDelta(t, 2, got[0], 1e-6)
		assert.InDelta(t, -1, got[1], 1e-4)
	})
}

func TestBuilder_Softmax(t *testing.T) {
	t.Run("equal inputs share the mass", func(t *testing.T) {
		got := runUnary(t, []float32{1, 1}, 2, func(b *Builder, in, out backend.DevicePtr) { b.Softmax(in, out, 1, 2, 1) })
		assert.InDelta(t, 0.5, got[0], 1e-6)
		assert.InDelta(t, 0.5, got[1], 1e-6)
	})
}

func TestBuilder_Slice(t *testing.T) {
	t.Run("copies a column range of every row", func(t *testing.T) {
		got := runUnary(t, []float32{1, 2, 3, 4, 5, 6}, 2, func(b *Builder, in, out backend.DevicePtr) { b.Slice(in, out, 2, 3, 1, 1) })
		assert.Equal(t, []float32{2, 5}, got)
	})
}

func TestBuilder_Concat(t *testing.T) {
	t.Run("joins along the inner dimension", func(t *testing.T) {
		b, d := cpuBuilder(t)
		x, y := upload(t, d, []float32{1, 2}), upload(t, d, []float32{3, 4})
		out := upload(t, d, make([]float32, 4))
		b.Concat(x, y, out, 2, 1, 1)
		require.NoError(t, b.RunOnce())
		assert.Equal(t, []float32{1, 3, 2, 4}, download(t, d, out, 4))
	})
}

func TestBuilder_Transpose(t *testing.T) {
	t.Run("swaps the axes", func(t *testing.T) {
		got := runUnary(t, []float32{1, 2, 3, 4, 5, 6}, 6, func(b *Builder, in, out backend.DevicePtr) {
			b.Transpose(in, out, []int{2, 3}, []int{1, 0})
		})
		assert.Equal(t, []float32{1, 4, 2, 5, 3, 6}, got)
	})
}

func TestBuilder_Conv1D(t *testing.T) {
	t.Run("records", func(t *testing.T) {
		assertRecords(t, 1, func(b *Builder, x []backend.DevicePtr) { b.Conv1D(x[0], x[1], x[2], x[3], 1, 1, 4, 1, 1, 1, 1, 4) })
	})
	t.Run("nil weight records nothing", func(t *testing.T) {
		assertRecords(t, 0, func(b *Builder, x []backend.DevicePtr) { b.Conv1D(nil, x[1], x[2], x[3], 1, 1, 4, 1, 1, 1, 1, 4) })
	})
}

func TestBuilder_ConvTranspose1D(t *testing.T) {
	t.Run("records", func(t *testing.T) {
		assertRecords(t, 1, func(b *Builder, x []backend.DevicePtr) {
			b.ConvTranspose1D(x[0], x[1], x[2], x[3], 1, 1, 4, 1, 1, 1, 4)
		})
	})
	t.Run("nil weight records nothing", func(t *testing.T) {
		assertRecords(t, 0, func(b *Builder, x []backend.DevicePtr) { b.ConvTranspose1D(nil, x[1], x[2], x[3], 1, 1, 4, 1, 1, 1, 4) })
	})
}

func TestBuilder_Conv2D(t *testing.T) {
	t.Run("records", func(t *testing.T) {
		assertRecords(t, 1, func(b *Builder, x []backend.DevicePtr) {
			b.Conv2D(x[0], x[1], x[2], x[3], 1, 1, 2, 2, 1, 1, 1, 1, 0, 0)
		})
	})
	t.Run("nil weight records nothing", func(t *testing.T) {
		assertRecords(t, 0, func(b *Builder, x []backend.DevicePtr) { b.Conv2D(nil, x[1], x[2], x[3], 1, 1, 2, 2, 1, 1, 1, 1, 0, 0) })
	})
}

func TestBuilder_DepthwiseConv2D(t *testing.T) {
	t.Run("records", func(t *testing.T) {
		assertRecords(t, 1, func(b *Builder, x []backend.DevicePtr) {
			b.DepthwiseConv2D(x[0], x[1], x[2], x[3], 1, 2, 2, 1, 1, 1, 1, 0, 0, 2, 2)
		})
	})
	t.Run("nil weight records nothing", func(t *testing.T) {
		assertRecords(t, 0, func(b *Builder, x []backend.DevicePtr) {
			b.DepthwiseConv2D(nil, x[1], x[2], x[3], 1, 2, 2, 1, 1, 1, 1, 0, 0, 2, 2)
		})
	})
}

func TestBuilder_Clamp(t *testing.T) {
	t.Run("limits to the range", func(t *testing.T) {
		got := runUnary(t, []float32{-5, 0.5, 5}, 3, func(b *Builder, in, out backend.DevicePtr) { b.Clamp(in, out, 3, -1, 1) })
		assert.Equal(t, []float32{-1, 0.5, 1}, got)
	})
}

func TestBuilder_LogEpsilon(t *testing.T) {
	// The engine contract (backend.MathEngine.LogEpsilon) is an additive floor, log(in + floor).
	t.Run("adds the floor before the log", func(t *testing.T) {
		got := runUnary(t, []float32{0, 1}, 2, func(b *Builder, in, out backend.DevicePtr) { b.LogEpsilon(in, out, 2, 1e-3) })
		assert.InDelta(t, math.Log(1e-3), got[0], 1e-4)
		assert.InDelta(t, math.Log(1.001), got[1], 1e-6)
	})
}

func TestBuilder_RowScale(t *testing.T) {
	t.Run("records", func(t *testing.T) {
		assertRecords(t, 1, func(b *Builder, x []backend.DevicePtr) { b.RowScale(x[0], x[1], x[2], 2, 4) })
	})
	t.Run("nil scale records nothing", func(t *testing.T) {
		assertRecords(t, 0, func(b *Builder, x []backend.DevicePtr) { b.RowScale(x[0], nil, x[2], 2, 4) })
	})
}

func TestBuilder_VarianceNorm(t *testing.T) {
	t.Run("records", func(t *testing.T) {
		assertRecords(t, 1, func(b *Builder, x []backend.DevicePtr) { b.VarianceNorm(x[0], x[1], x[2], 2, 4, 1e-5) })
	})
}

func TestBuilder_SinCosTable(t *testing.T) {
	t.Run("records", func(t *testing.T) {
		assertRecords(t, 1, func(b *Builder, x []backend.DevicePtr) {
			b.SinCosTable(x[0], x[1], x[2], 2, 2, backend.SinCosLayout(0), 10000, 1)
		})
	})
}

func TestBuilder_Dispatch(t *testing.T) {
	t.Run("records", func(t *testing.T) {
		assertRecords(t, 1, func(b *Builder, x []backend.DevicePtr) {
			b.Dispatch("kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, x[:2], []any{int32(1)})
		})
	})
}
