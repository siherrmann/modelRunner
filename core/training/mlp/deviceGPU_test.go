package mlp

import (
	"math"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
)

// mockGPU is a GPU device on gpuer's real CPU driver (real memory) with a mocked math engine,
// so the tests see exactly which kernels are dispatched with which arguments.
func mockGPU(t *testing.T) (*GPU, *mocks.MockMathEngine) {
	t.Helper()
	cpu, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	eng := mocks.NewMockMathEngine(t)
	d, err := NewGPUFrom(gpuer.NewFromDriver(cpu.Driver, eng, nil))
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.Close(); _ = cpu.Close() })
	return d, eng
}

func expectKernel(eng *mocks.MockMathEngine, name string, grid [3]uint32, nbufs int, args []any) {
	eng.EXPECT().DispatchKernel(mock.Anything, name, grid, [3]uint32{256, 1, 1},
		mock.MatchedBy(func(b []backend.DevicePtr) bool { return len(b) == nbufs }), args).Return(nil).Once()
}

func TestGpuTensor_Len(t *testing.T) { assert.Equal(t, 5, (&gpuTensor{n: 5}).Len()) }

func TestNewGPU(t *testing.T) {
	_, err := NewGPU(gpuer.PLATFORM_CPU)
	assert.Error(t, err, "gpuer's CPU backend has no training kernels")
}

func TestNewGPUFrom(t *testing.T) {
	d, _ := mockGPU(t)
	assert.Equal(t, "cpu", d.Name())
}

func TestNewDevice(t *testing.T) {
	t.Run("the CPU reference", func(t *testing.T) {
		d, err := NewDevice(gpuer.PLATFORM_CPU)
		require.NoError(t, err)
		assert.Equal(t, "cpu", d.Name())
	})
	t.Run("a platform that is not there is an error, not a silent fallback", func(t *testing.T) {
		_, err := NewDevice(gpuer.Platform(99)) // no real one: it would open the GPU of the machine
		assert.Error(t, err)
	})
}

func Test_gt(t *testing.T) {
	assert.Panics(t, func() { gt(&cpuTensor{}) })
}

func Test_f32bytes(t *testing.T) {
	assert.Nil(t, f32bytes(nil))
	assert.Len(t, f32bytes([]float32{1, 2}), 8)
}

func Test_grid1(t *testing.T) {
	assert.Equal(t, [3]uint32{1, 1, 1}, grid1(0))
	assert.Equal(t, [3]uint32{2, 1, 1}, grid1(257))
	assert.Equal(t, [3]uint32{65535, 1, 1}, grid1(1<<30))
}

func TestGPU_Name(t *testing.T) {
	d, _ := mockGPU(t)
	assert.Equal(t, "cpu", d.Name())
}

func TestGPU_Alloc(t *testing.T) {
	d, _ := mockGPU(t)
	x, err := d.Alloc(3)
	require.NoError(t, err)
	out := make([]float32, 3)
	require.NoError(t, d.Download(x, out))
	assert.Equal(t, []float32{0, 0, 0}, out, "zeroed")
	_, err = d.Alloc(-1)
	assert.Error(t, err)
}

func TestGPU_Upload(t *testing.T) {
	d, _ := mockGPU(t)
	x, _ := d.Alloc(2)
	assert.Error(t, d.Upload(x, []float32{1, 2, 3}))
	require.NoError(t, d.Upload(x, []float32{4, 5}))
	out := make([]float32, 2)
	require.NoError(t, d.Download(x, out))
	assert.Equal(t, []float32{4, 5}, out)
}

func TestGPU_Download(t *testing.T) {
	d, _ := mockGPU(t)
	x, _ := d.Alloc(1)
	assert.Error(t, d.Download(x, make([]float32, 2)))
}

func TestGPU_MatMul(t *testing.T) {
	d, eng := mockGPU(t)
	a, _ := d.Alloc(6)
	b, _ := d.Alloc(6)
	c, _ := d.Alloc(4)
	eng.EXPECT().MatMulCustom(mock.Anything, gt(a).p, gt(b).p, gt(c).p, 2, 2, 3, false, true).Return(nil).Once()
	require.NoError(t, d.MatMul(a, b, c, 2, 2, 3, false, true))
	assert.Error(t, d.MatMul(a, b, c, 3, 3, 3, false, false), "too small")
}

func TestGPU_dispatch(t *testing.T) {
	d, eng := mockGPU(t)
	eng.EXPECT().DispatchKernel(mock.Anything, "x_kernel", mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(assert.AnError).Once()
	err := d.dispatch("x_kernel", grid1(1), nil)
	assert.ErrorContains(t, err, "x_kernel")
}

func TestGPU_BiasAddRows(t *testing.T) {
	d, eng := mockGPU(t)
	y, _ := d.Alloc(6)
	b, _ := d.Alloc(3)
	expectKernel(eng, "bias_add_rows_kernel", grid1(6), 2, []any{int32(2), int32(3)})
	require.NoError(t, d.BiasAddRows(y, b, 2, 3))
}

func TestGPU_ActFwd(t *testing.T) {
	d, eng := mockGPU(t)
	x, _ := d.Alloc(4)
	expectKernel(eng, "activation_fwd_kernel", grid1(4), 2, []any{int32(4), int32(model.TABULAR_ACT_GELU)})
	require.NoError(t, d.ActFwd(x, x, 4, model.TABULAR_ACT_GELU))
}

func TestGPU_ActBwd(t *testing.T) {
	d, eng := mockGPU(t)
	x, _ := d.Alloc(4)
	expectKernel(eng, "activation_bwd_kernel", grid1(4), 3, []any{int32(4), int32(model.TABULAR_ACT_RELU)})
	require.NoError(t, d.ActBwd(x, x, x, 4, model.TABULAR_ACT_RELU))
}

func TestGPU_ColSum(t *testing.T) {
	d, eng := mockGPU(t)
	dy, _ := d.Alloc(6)
	g, _ := d.Alloc(3)
	expectKernel(eng, "fill_kernel", grid1(3), 1, []any{int32(3), float32(0)})
	expectKernel(eng, "colsum_acc_kernel", [3]uint32{1, 1, 1}, 2, []any{int32(2), int32(3)})
	require.NoError(t, d.ColSum(dy, g, 2, 3))
}

func TestGPU_AdamWStep(t *testing.T) {
	d, eng := mockGPU(t)
	w, _ := d.Alloc(5)
	p := DefaultAdamW()
	bc1 := float32(1 - math.Pow(float64(p.Beta1), 1)) // the float32 hyperparameters, exactly as AdamWStep computes them
	bc2 := float32(1 - math.Pow(float64(p.Beta2), 1))
	expectKernel(eng, "adamw_step_kernel", grid1(5), 4, []any{int32(5), p.LR, p.Beta1, p.Beta2, p.Eps, p.WeightDecay, bc1, bc2})
	require.NoError(t, d.AdamWStep(w, w, w, w, 5, p, 1))
}

func TestGPU_Sync(t *testing.T) {
	d, _ := mockGPU(t)
	assert.NoError(t, d.Sync())
}

func TestGPU_Free(t *testing.T) {
	d, _ := mockGPU(t)
	x, _ := d.Alloc(2)
	d.Free(x)
	assert.Nil(t, gt(x).p)
	assert.NotPanics(t, func() { d.Free(x) })
}

func TestGPU_Close(t *testing.T) {
	cpu, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	defer cpu.Close()
	d, err := NewGPUFrom(cpu)
	require.NoError(t, err)
	assert.NoError(t, d.Close())
}
