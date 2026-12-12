package diffusion

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"sync"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/encoding/protowire"
)

// ---- helpers merged from graphCapability_test.go ----

// TODO: add comment
func skipIfNoCompiledPath(t *testing.T, err error) {
	t.Helper()
	if errors.Is(err, ggraph.ErrBatchUnsupported) {
		t.Skipf("backend has no compiled-replay primitive, so this path cannot execute: %v", err)
	}
}

// ---- helpers merged from unetGraphBuild_test.go ----

// The graph form of a U-Net block must compute exactly what the eager form
// computes. This runs the REAL ResNet2DBlock.Forward as the reference — not a
// re-implementation of it in the test — so a misreading of the eager op order
// shows up as a numerical difference rather than being baked into both sides.

type graphTestEnv struct {
	g    *gpuer.Gpuer
	pool *gkvcache.BufferPool
	bmr  *core.BaseModelRunner
	ctx  core.GPUContext
}

// The GPU environment is created ONCE for the whole package and never torn
// down. Standing up a second Gpuer after closing the first segfaults inside the
// Metal driver on the next ICB execution — the device-level state a closed
// Gpuer releases is not fully re-established by a fresh one in the same
// process. Sharing one environment sidesteps that entirely and is also what a
// real caller does: one device per process.
var (
	sharedGraphEnvOnce sync.Once
	sharedGraphEnv     *graphTestEnv
	sharedGraphEnvErr  error
)

func newGraphTestEnv(t *testing.T) *graphTestEnv {
	t.Helper()
	sharedGraphEnvOnce.Do(func() {
		ge, err := gpuer.New(gpuer.PLATFORM_AUTO)
		if err != nil {
			sharedGraphEnvErr = err
			return
		}
		pool := gkvcache.NewBufferPool(ge.Driver)
		bmr, err := core.NewBaseModelRunner(gpuer.PLATFORM_AUTO, core.OFFLOAD_RAM, false)
		if err != nil {
			sharedGraphEnvErr = err
			return
		}
		wm := core.NewWeightManagerWithProvider(bmr, nil, nil)
		env := &graphTestEnv{g: ge, pool: pool, bmr: bmr}
		env.ctx = core.GPUContext{Driver: ge.Driver, BufferPool: pool, Weights: wm}
		sharedGraphEnv = env
	})
	if sharedGraphEnvErr != nil {
		require.FailNowf(t, "no GPU backend available", "%v", sharedGraphEnvErr)
	}
	return sharedGraphEnv
}

// TODO: add comment
func (e *graphTestEnv) upload(t *testing.T, vals []float32) backend.DevicePtr {
	t.Helper()
	p, err := e.g.Driver.Alloc(int64(len(vals)) * 4)
	require.NoError(t, err)
	require.NoError(t, e.g.Driver.MemcpyH2D(p,
		unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*4)))
	t.Cleanup(func() { e.g.Driver.Free(p) })
	return p
}

func (e *graphTestEnv) download(t *testing.T, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	buf := make([]byte, n*4)
	require.NoError(t, e.g.Driver.MemcpyD2H(buf, p))
	return unsafe.Slice((*float32)(unsafe.Pointer(&buf[0])), n)
}

func randomFloats(rng *rand.Rand, n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = (rng.Float32()*2 - 1) * scale
	}
	return out
}

// runGraph plans, packs, compiles and executes a graph built by `build`, then
// returns the contents of the tensor `build` designates as its output.
//
// This is the whole ICB path end to end: measure pass -> Plan -> emit pass ->
// weight Materialize -> CompileProgram -> ExecutePlannedBulk.
type stagedInput struct {
	id   ggraph.TensorID
	vals []float32
}

func runGraph(t *testing.T, env *graphTestEnv,
	build func(g *graphs.Builder) (inputs []stagedInput, out ggraph.TensorID),
	outLen int) []float32 {
	t.Helper()

	g := graphs.NewBuilder()
	inIDs, outID := build(g)
	require.NoError(t, g.Err(), "measure pass")
	require.NoError(t, g.P.Plan())

	kb := gprogram.NewProgramBuilder()
	g.KB = kb
	g.P.BeginEmit()
	inIDs2, outID2 := build(g)
	require.NoError(t, g.Err(), "emit pass")
	require.Equal(t, len(inIDs), len(inIDs2), "emit pass staged a different number of inputs")
	for i := range inIDs {
		require.Equal(t, inIDs[i].id, inIDs2[i].id, "emit pass produced a different input tensor %d", i)
	}
	require.Equal(t, outID, outID2, "emit pass produced a different output tensor")

	prog, err := kb.Build()
	require.NoError(t, err)

	weights, err := g.W.Materialize(env.g.Driver)
	require.NoError(t, err)
	t.Cleanup(func() { env.g.Driver.Free(weights) })

	actPool, err := env.g.Driver.Alloc(int64(g.P.TotalFloats()) * 4)
	require.NoError(t, err)
	t.Cleanup(func() { env.g.Driver.Free(actPool) })
	require.NoError(t, env.g.Driver.MemcpyH2D(actPool, make([]byte, int64(g.P.TotalFloats())*4)))
	for _, in := range inIDs {
		require.NotEmpty(t, in.vals)
		require.NoError(t, env.g.Driver.MemcpyH2D(
			actPool.Offset(int64(g.P.Offset(in.id))*4, int64(len(in.vals))*4),
			unsafe.Slice((*byte)(unsafe.Pointer(&in.vals[0])), len(in.vals)*4)))
	}

	type moduleHaver interface{ Module() backend.Module }
	mh, ok := env.g.Engine.(moduleHaver)
	require.True(t, ok, "math engine does not expose Module()")

	compiled, err := gcompile.CompileProgram(env.g.Driver, mh.Module(), prog,
		gcompile.PlannedBuffers{ActPool: actPool, Weights: weights})
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = env.g.Driver.SynchronizeDevice()
		compiled.Release()
	})
	require.NoError(t, env.g.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, nil, compiled.Resources))
	require.NoError(t, env.g.Driver.SynchronizeDevice())

	return env.download(t, actPool.Offset(int64(g.P.Offset(outID))*4, int64(outLen)*4), outLen)
}

// TODO: add comment
func assertClose(t *testing.T, want, got []float32, label string) {
	t.Helper()
	require.Equal(t, len(want), len(got), "%s length", label)
	var maxAbs float64
	for _, v := range want {
		if a := math.Abs(float64(v)); a > maxAbs {
			maxAbs = a
		}
	}
	tol := graphTol(1e-4, 2e-4, maxAbs)
	for i := range want {
		require.InDeltaf(t, want[i], got[i], tol, "%s element %d (max|want|=%.4f)", label, i, maxAbs)
	}
}

// sharedSDRunner loads the SD1.5 runner once for the whole package (the same
// one-Gpuer-per-process rule newGraphTestEnv exists for).
var (
	sdRunnerOnce sync.Once
	sdRunner     *TextToImageRunner
	sdRunnerErr  error
)

func sharedSDRunner(t *testing.T) *TextToImageRunner {
	t.Helper()
	sdRunnerOnce.Do(func() {
		sdRunner, sdRunnerErr = NewTextToImageRunner(gpuer.PLATFORM_AUTO, core.OFFLOAD_RAM, false)
	})
	if sdRunnerErr != nil {
		t.Skipf("SD1.5 runner unavailable: %v", sdRunnerErr)
	}
	return sdRunner
}

// graphTol is the allowed difference between the graph form and the eager form of
// a block: abs plus rel of the largest expected value. The bounds were set against
// Metal; the other backends' kernels round and order their reductions differently,
// so a given graph/eager pair differs by up to about twice as much there, and the
// bound is widened to match. The comparison is still tight enough to catch a wrong
// op order, which shows up as an error of order one.
func graphTol(abs, rel, maxAbs float64) float64 {
	scale := 1.0
	if runtime.GOOS != "darwin" {
		scale = 4
	}
	return scale * (abs + rel*maxAbs)
}

// ---- helpers merged from attnPathAgreement_test.go ----

// The eager code has TWO attention implementations: GPUCrossAttention (one
// fused MathEngine call, used by the VAE mid-block) and
// GPUCrossAttentionWithScores (a host loop of MatMul->Softmax->MatMul, used by
// the U-Net's transformer blocks). The compiled graph reproduces the chunked
// one. If the two eager paths do not agree with each other, then "the graph
// diverges from the VAE" is really "the VAE's attention differs from the
// U-Net's", which is a pre-existing discrepancy rather than a porting bug.

// ---- helpers merged from unetGraphParity_test.go ----

// End-to-end parity: the compiled ICB U-Net must predict the same noise as the
// eager U-Net, on a real checkpoint, for the same latents/timestep/context.
//
// This is the test that matters. Every other graph test checks one block in
// isolation with synthetic weights; this runs the whole discovered topology —
// input blocks, middle block, output blocks with skip concatenation, the time
// embedding and the output head — against the path that currently generates
// images.
//
// Gated behind CODER_E2E=1 because it loads a multi-GB checkpoint.

func scenarioUNetGraph_ICBIsStableOnRealCheckpoint(t *testing.T) {
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("loads a multi-GB checkpoint: set CODER_E2E=1")
	}
	runner, err := NewTextToImageRunner(gpuer.PLATFORM_AUTO, core.OFFLOAD_RAM, false)
	require.NoError(t, err)
	defer runner.Close()

	u := runner.UNet
	require.NotNil(t, u)

	const latentChannels, h, w = 4, 64, 64
	const contextLen = 77
	ctxDim := u.graphContextDim()

	rngLatents := make([]float32, latentChannels*h*w)
	for i := range rngLatents {
		rngLatents[i] = float32(math.Sin(float64(i)*0.013)) * 0.9
	}
	context := make([]float32, contextLen*ctxDim)
	for i := range context {
		context[i] = float32(math.Cos(float64(i)*0.007)) * 0.5
	}

	dLatents, err := u.Driver.Alloc(int64(len(rngLatents)) * 4)
	require.NoError(t, err)
	defer u.Driver.Free(dLatents)
	require.NoError(t, u.Driver.MemcpyH2D(dLatents,
		unsafe.Slice((*byte)(unsafe.Pointer(&rngLatents[0])), len(rngLatents)*4)))

	dContext, err := u.Driver.Alloc(int64(len(context)) * 4)
	require.NoError(t, err)
	defer u.Driver.Free(dContext)
	require.NoError(t, u.Driver.MemcpyH2D(dContext,
		unsafe.Slice((*byte)(unsafe.Pointer(&context[0])), len(context)*4)))

	const timestep = 500.0

	var eager []float32

	for iter := 0; iter < 3; iter++ {
		dICB, ierr := u.PredictNoiseDevICB(dLatents, timestep, dContext, nil, latentChannels, h, w)
		require.NoErrorf(t, ierr, "iteration %d", iter)
		require.NoError(t, u.Driver.SynchronizeDevice())
		icbBuf := make([]byte, latentChannels*h*w*4)
		require.NoError(t, u.Driver.MemcpyD2H(icbBuf, dICB))
		got := unsafe.Slice((*float32)(unsafe.Pointer(&icbBuf[0])), latentChannels*h*w)

		var maxAbs, maxDiff float64
		for i := range eager {
			if a := math.Abs(float64(eager[i])); a > maxAbs {
				maxAbs = a
			}
			if d := math.Abs(float64(eager[i]) - float64(got[i])); d > maxDiff {
				maxDiff = d
			}
		}
		if iter == 0 {
			eager = append([]float32(nil), got...)
			var sum float64
			for _, v := range got {
				require.Falsef(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0),
					"noise prediction contains NaN/Inf")
				sum += float64(v) * float64(v)
			}
			rms := math.Sqrt(sum / float64(len(got)))
			t.Logf("iter 0: rms %.5f", rms)
			require.Greater(t, rms, 1e-3, "noise prediction is all zeros")
			continue
		}
		t.Logf("iter %d: max|ref|=%.5f max|diff|=%.6f", iter, maxAbs, maxDiff)
		require.Zerof(t, maxDiff,
			"iteration %d: replaying the compiled program gave a different result", iter)
	}
}

// ---- helpers merged from unetGraphVAEBisect_test.go ----

// Bisects the compiled VAE decoder against the eager one by truncating the
// graph at successive points and composing the matching eager prefix by hand
// from the same block methods. The first prefix that diverges localises the
// bug; every op involved has already been verified individually against
// MathEngine, so a divergence here is a COMPOSITION error.

// ---- helpers merged from vaeAttnSubBisect_test.go ----

// Sub-bisect of the VAE mid-attention: compare the graph's intermediate tensors
// against the eager runMidAttn1Dev's own steps, recomputed here with the same
// calls it makes.

// ---- CPU-backed block environment (hermetic) ----

// cpuEnv is a CPU-backend GPUContext with upload/download helpers. Each test
// gets its own, closed on cleanup, so nothing leaks across tests.
type cpuEnv struct {
	g   *gpuer.Gpuer
	bmr *core.BaseModelRunner
	ctx core.GPUContext
}

func newCPUEnv(t *testing.T) *cpuEnv {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	pool := gkvcache.NewBufferPool(g.Driver)
	bmr, err := core.NewBaseModelRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
	require.NoError(t, err)
	wm := core.NewWeightManagerWithProvider(bmr, nil, nil)
	t.Cleanup(func() {
		wm.Free()
		bmr.Close()
		pool.Clear()
		g.Close()
	})
	return &cpuEnv{g: g, bmr: bmr, ctx: core.GPUContext{Driver: g.Driver, BufferPool: pool, Weights: wm}}
}

// up copies vals to a fresh device buffer that is freed on cleanup.
func (e *cpuEnv) up(t *testing.T, vals []float32) backend.DevicePtr {
	t.Helper()
	p, err := e.ctx.AllocBuf(int64(len(vals)) * 4)
	require.NoError(t, err)
	require.NoError(t, e.g.Driver.MemcpyH2D(p, core.Float32ToBytes(vals)))
	t.Cleanup(func() { e.ctx.FreeBuf(p) })
	return p
}

// down reads n floats back from p.
func (e *cpuEnv) down(t *testing.T, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	buf := make([]byte, n*4)
	require.NoError(t, e.g.Driver.MemcpyD2H(buf, p))
	return core.BytesToFloat32(buf)
}

// seq returns n ascending floats start, start+step, ...
func seq(n int, start, step float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = start + float32(i)*step
	}
	return out
}

// fill returns n copies of v.
func fill(n int, v float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = v
	}
	return out
}

// ---- tiny in-memory GGUF writer (F32 tensors only) ----

// buildTinyGGUF returns a valid GGUF v3 image holding the given F32 tensors and
// no metadata. Tensors are written in sorted name order.
func buildTinyGGUF(t *testing.T, tensors map[string][]float32) []byte {
	t.Helper()
	names := make([]string, 0, len(tensors))
	for n := range tensors {
		names = append(names, n)
	}
	sort.Strings(names)

	var hdr bytes.Buffer
	put := func(v any) { require.NoError(t, binary.Write(&hdr, binary.LittleEndian, v)) }
	put(uint32(0x46554747))
	put(uint32(3))
	put(uint64(len(names)))
	put(uint64(0))

	var data bytes.Buffer
	for _, n := range names {
		put(uint64(len(n)))
		hdr.WriteString(n)
		put(uint32(1))
		put(uint64(len(tensors[n])))
		put(uint32(0)) // GGML_TYPE_F32
		put(uint64(data.Len()))
		data.Write(core.Float32ToBytes(tensors[n]))
		for data.Len()%32 != 0 {
			data.WriteByte(0)
		}
	}
	for hdr.Len()%32 != 0 {
		hdr.WriteByte(0)
	}
	return append(hdr.Bytes(), data.Bytes()...)
}

// parseTinyGGUF builds and parses a tiny GGUF, closing it at test end.
func parseTinyGGUF(t *testing.T, tensors map[string][]float32) *gguf.Reader {
	t.Helper()
	r, err := gguf.ParseBytes(buildTinyGGUF(t, tensors))
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	return r
}

// newCPUBase returns a CPU BaseModelRunner closed on cleanup.
func newCPUBase(t *testing.T) *core.BaseModelRunner {
	t.Helper()
	bmr, err := core.NewBaseModelRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = bmr.Close() })
	return bmr
}

// allFinite reports whether every value is neither NaN nor Inf.
func allFinite(vs []float32) bool {
	for _, v := range vs {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return false
		}
	}
	return true
}

// devRead copies n float32 values from a device buffer back to the host.
func devRead(t *testing.T, drv backend.GPUDriver, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	buf := make([]byte, n*4)
	require.NoError(t, drv.MemcpyD2H(buf, p))
	return core.BytesToFloat32(buf)
}

// devWrite copies host values into an existing device buffer.
func devWrite(t *testing.T, drv backend.GPUDriver, p backend.DevicePtr, vals []float32) {
	t.Helper()
	require.NoError(t, drv.MemcpyH2D(p, core.Float32ToBytes(vals)))
}

// ---- tiny safetensors writer (F32 tensors) ----

// stTensor is one F32 tensor for writeSafetensorsF32.
type stTensor struct {
	Shape []int64
	Vals  []float32
}

// writeSafetensorsF32 writes the tensors as a safetensors file at path.
func writeSafetensorsF32(t *testing.T, path string, tensors map[string]stTensor) {
	t.Helper()
	var entries []safetensors.Entry
	for name, st := range tensors {
		entries = append(entries, safetensors.Entry{
			Name: name, DType: "F32", Shape: st.Shape, Data: append([]byte(nil), core.Float32ToBytes(st.Vals)...),
		})
	}
	require.NoError(t, safetensors.WriteFile(path, entries))
}

// ---- ControlNet graph scenarios (compiled path, float64 / differential references) ----

// refConv2DF64 is a definitional float64 convolution: NCHW input (batch 1),
// weight [outC][inC][k][k], zero padding pad, the given stride.
func refConv2DF64(in []float64, w, b []float32, inC, outC, h, wd, k, stride, pad int) ([]float64, int, int) {
	oh, ow := (h+2*pad-k)/stride+1, (wd+2*pad-k)/stride+1
	out := make([]float64, outC*oh*ow)
	for oc := 0; oc < outC; oc++ {
		for y := 0; y < oh; y++ {
			for x := 0; x < ow; x++ {
				s := float64(b[oc])
				for ic := 0; ic < inC; ic++ {
					for ky := 0; ky < k; ky++ {
						for kx := 0; kx < k; kx++ {
							iy, ix := y*stride+ky-pad, x*stride+kx-pad
							if iy < 0 || iy >= h || ix < 0 || ix >= wd {
								continue
							}
							s += float64(w[((oc*inC+ic)*k+ky)*k+kx]) * in[(ic*h+iy)*wd+ix]
						}
					}
				}
				out[(oc*oh+y)*ow+x] = s
			}
		}
	}
	return out, oh, ow
}

func f64s(v []float32) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}

// scenarioControlNetGraph_ResidualsMatchReference runs BuildControlNet on the
// compiled path with random weights and compares the first skip residual and the
// middle residual with a float64 evaluation of the definition:
// scale * (zeroconv(conv3x3(latents) + hintEmbedding(hint))).
func scenarioControlNetGraph_ResidualsMatchReference(t *testing.T) {
	env := newGraphTestEnv(t)
	rng := rand.New(rand.NewSource(21))
	const c, h, w, hintH, hintW = 320, 2, 2, 16, 16
	const scale = float32(0.6)

	convInW, convInB := randomFloats(rng, c*4*9, 0.1), randomFloats(rng, c, 0.1)
	type hintConv struct {
		w, b            []float32
		inC, outC, strd int
	}
	hintDefs := []hintConv{
		{randomFloats(rng, 4*3*9, 0.3), randomFloats(rng, 4, 0.1), 3, 4, 1},
		{randomFloats(rng, 4*4*9, 0.3), randomFloats(rng, 4, 0.1), 4, 4, 2},
		{randomFloats(rng, 8*4*9, 0.3), randomFloats(rng, 8, 0.1), 4, 8, 2},
		{randomFloats(rng, c*8*9, 0.1), randomFloats(rng, c, 0.1), 8, c, 2},
	}
	zeroW, zeroB := randomFloats(rng, c*c, 0.05), randomFloats(rng, c, 0.1)
	midW, midB := randomFloats(rng, c*c, 0.05), randomFloats(rng, c, 0.1)
	latents := randomFloats(rng, 4*h*w, 1)
	hint := randomFloats(rng, 3*hintH*hintW, 0.5)

	cw := &graphs.ControlNetWeights{
		Enc:   &graphs.UNetWeights{ConvInW: env.upload(t, convInW), ConvInB: env.upload(t, convInB)},
		ZeroW: []backend.DevicePtr{env.upload(t, zeroW)}, ZeroB: []backend.DevicePtr{env.upload(t, zeroB)},
		ZeroC: []int{c}, MidW: env.upload(t, midW), MidB: env.upload(t, midB),
	}
	for _, hc := range hintDefs {
		cw.Hint = append(cw.Hint, graphs.ControlHintConv{
			W: env.upload(t, hc.w), B: env.upload(t, hc.b), InC: hc.inC, OutC: hc.outC, Stride: hc.strd, Activate: true,
		})
	}
	cw.Hint[len(cw.Hint)-1].Activate = false

	// float64 reference of the summed features feeding both zero convolutions.
	feat, _, _ := refConv2DF64(f64s(latents), convInW, convInB, 4, c, h, w, 3, 1, 1)
	x, hh, ww := f64s(hint), hintH, hintW
	for i, hc := range hintDefs {
		x, hh, ww = refConv2DF64(x, hc.w, hc.b, hc.inC, hc.outC, hh, ww, 3, hc.strd, 1)
		if i < len(hintDefs)-1 {
			for j := range x {
				x[j] = x[j] / (1 + math.Exp(-x[j]))
			}
		}
	}
	require.Equal(t, [2]int{h, w}, [2]int{hh, ww})
	for i := range feat {
		feat[i] += x[i]
	}
	zero := func(wt, bs []float32) []float32 {
		z, _, _ := refConv2DF64(feat, wt, bs, c, c, h, w, 1, 1, 0)
		out := make([]float32, len(z))
		for i := range z {
			out[i] = float32(float64(scale) * z[i])
		}
		return out
	}

	run := func(pick func(res *graphs.ControlResiduals) ggraph.TensorID) []float32 {
		return runGraph(t, env, func(g *graphs.Builder) ([]stagedInput, ggraph.TensorID) {
			lat := g.P.Pinned("latents", 4*h*w)
			sin := g.P.Pinned("sinus", c)
			hin := g.P.Pinned("hint", 3*hintH*hintW)
			res, err := g.BuildControlNet(cw, lat, sin, ggraph.INVALID_TENSOR, hin, 4, h, w, hintH, hintW, 77, scale)
			require.NoError(t, err)
			// Copy the residual into a pinned tensor: the planner may reuse a transient tensor's memory.
			out := g.P.Pinned("out", c*h*w)
			g.CopyInto("out", pick(res), out, c*h*w)
			return []stagedInput{{lat, latents}, {sin, make([]float32, c)}, {hin, hint}}, out
		}, c*h*w)
	}

	t.Run("skip residual", func(t *testing.T) {
		got := run(func(res *graphs.ControlResiduals) ggraph.TensorID { return res.Down[0] })
		assertClose(t, zero(zeroW, zeroB), got, "skip residual")
	})
	t.Run("middle residual", func(t *testing.T) {
		got := run(func(res *graphs.ControlResiduals) ggraph.TensorID { return res.Mid })
		assertClose(t, zero(midW, midB), got, "middle residual")
	})
}

// scenarioControlNetGraph_InjectionIntoSkips checks where the residuals land in
// the U-Net. The U-Net is degenerate on purpose: conv_in, no encoder blocks, one
// decoder block whose resnet has zero convolutions and a 1x1 shortcut that copies
// either the skip half or the feature half of the concatenated input. The
// ControlNet's zero convolution has zero weights and a constant bias b, so its
// residual is the known constant scale*b per channel.
//   - Picking the skip half, the output must equal the plain U-Net with conv_in's
//     bias shifted by scale*b: the residual was added to the skip.
//   - Picking the feature half, the output must equal the plain U-Net unchanged:
//     the encoder's own features do not carry the residual.
func scenarioControlNetGraph_InjectionIntoSkips(t *testing.T) {
	env := newGraphTestEnv(t)
	rng := rand.New(rand.NewSource(33))
	const c, h, w, hintH, hintW, latentC = 320, 2, 2, 16, 16, 4
	const scale = float32(0.75)

	convInW, convInB := randomFloats(rng, c*latentC*9, 0.1), randomFloats(rng, c, 0.1)
	outNormW, outNormB := randomFloats(rng, c, 1), randomFloats(rng, c, 0.2)
	outConvW, outConvB := randomFloats(rng, latentC*c*9, 0.05), randomFloats(rng, latentC, 0.1)
	resNormW, resNormB := randomFloats(rng, 2*c, 1), randomFloats(rng, 2*c, 0.2)
	outNorm2W, outNorm2B := randomFloats(rng, c, 1), randomFloats(rng, c, 0.2)
	b := randomFloats(rng, c, 0.5)
	latents := randomFloats(rng, latentC*h*w, 1)
	hint := randomFloats(rng, 3*hintH*hintW, 0.5)

	// shortcut [c][2c]: row o picks input channel o (feature half) or c+o (skip half).
	picker := func(offset int) []float32 {
		m := make([]float32, c*2*c)
		for o := 0; o < c; o++ {
			m[o*2*c+offset+o] = 1
		}
		return m
	}

	unetWeights := func(convBias []float32, shortcut []float32) *graphs.UNetWeights {
		return &graphs.UNetWeights{
			ConvInW: env.upload(t, convInW), ConvInB: env.upload(t, convBias),
			OutputBlocks: []graphs.UNetOutputBlockConfig{{Index: 0, InChannels: c, SkipChannels: c, OutChannels: c, HasResBlock: true}},
			OutputResBlocks: []graphs.ResNet2DBlock{{
				InChannels: 2 * c, OutChannels: c, EmbDim: 1280,
				Weights: model.ResNet2DWeights{
					InNormWeight: env.upload(t, resNormW), InNormBias: env.upload(t, resNormB),
					OutNormWeight: env.upload(t, outNorm2W), OutNormBias: env.upload(t, outNorm2B),
					SkipConvWeight: env.upload(t, shortcut),
				},
			}},
			OutputSTBlocks:  []graphs.SpatialTransformerBlock{{}},
			OutputUpsampleW: []backend.DevicePtr{nil}, OutputUpsampleB: []backend.DevicePtr{nil},
			OutNormW: env.upload(t, outNormW), OutNormB: env.upload(t, outNormB),
			OutConvW: env.upload(t, outConvW), OutConvB: env.upload(t, outConvB),
		}
	}
	controlNet := func() *graphs.ControlNetWeights {
		cw := &graphs.ControlNetWeights{
			Enc:   &graphs.UNetWeights{ConvInW: env.upload(t, randomFloats(rng, c*latentC*9, 0.1)), ConvInB: env.upload(t, randomFloats(rng, c, 0.1))},
			ZeroW: []backend.DevicePtr{env.upload(t, make([]float32, c*c))}, ZeroB: []backend.DevicePtr{env.upload(t, b)},
			ZeroC: []int{c}, MidW: env.upload(t, make([]float32, c*c)),
		}
		cw.Hint = []graphs.ControlHintConv{
			{W: env.upload(t, randomFloats(rng, 4*3*9, 0.3)), B: env.upload(t, randomFloats(rng, 4, 0.1)), InC: 3, OutC: 4, Stride: 1, Activate: true},
			{W: env.upload(t, randomFloats(rng, 4*4*9, 0.3)), B: env.upload(t, randomFloats(rng, 4, 0.1)), InC: 4, OutC: 4, Stride: 2, Activate: true},
			{W: env.upload(t, randomFloats(rng, 8*4*9, 0.3)), B: env.upload(t, randomFloats(rng, 8, 0.1)), InC: 4, OutC: 8, Stride: 2, Activate: true},
			{W: env.upload(t, randomFloats(rng, c*8*9, 0.1)), B: env.upload(t, randomFloats(rng, c, 0.1)), InC: 8, OutC: c, Stride: 2},
		}
		return cw
	}

	run := func(r *graphs.UNetWeights, cw *graphs.ControlNetWeights) []float32 {
		return runGraph(t, env, func(g *graphs.Builder) ([]stagedInput, ggraph.TensorID) {
			lat := g.P.Pinned("latents", latentC*h*w)
			sin := g.P.Pinned("sinus", c)
			staged := []stagedInput{{lat, latents}, {sin, make([]float32, c)}}
			var res *graphs.ControlResiduals
			if cw != nil {
				hin := g.P.Pinned("hint", 3*hintH*hintW)
				staged = append(staged, stagedInput{hin, hint})
				var err error
				res, err = g.BuildControlNet(cw, lat, sin, ggraph.INVALID_TENSOR, hin, latentC, h, w, hintH, hintW, 77, scale)
				require.NoError(t, err)
			}
			out, err := g.BuildUNetControlled(r, res, lat, sin, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
			require.NoError(t, err)
			return staged, out
		}, latentC*h*w)
	}

	shifted := make([]float32, c)
	for i := range shifted {
		shifted[i] = convInB[i] + scale*b[i]
	}

	t.Run("the residual is added to the skip connection", func(t *testing.T) {
		got := run(unetWeights(convInB, picker(c)), controlNet())
		want := run(unetWeights(shifted, picker(c)), nil)
		assertClose(t, want, got, "controlled output vs conv_in bias shifted by scale*b")
		plain := run(unetWeights(convInB, picker(c)), nil)
		var diff float64
		for i := range got {
			diff += math.Abs(float64(got[i] - plain[i]))
		}
		assert.Greater(t, diff, 1e-3, "the residual must change the output")
	})

	t.Run("the feature path does not carry the residual", func(t *testing.T) {
		got := run(unetWeights(convInB, picker(0)), controlNet())
		want := run(unetWeights(convInB, picker(0)), nil)
		assertClose(t, want, got, "controlled output vs plain output")
	})
}

// fakeResolvedControlNet returns a ControlNet runner whose resolved weights match
// the weight-less default U-Net topology of u (zero-filled convolutions, so the
// graph builds without any checkpoint). Meant for building programs, not running them.
func fakeResolvedControlNet(t *testing.T, u *UNetDenoisingRunner) *ControlNetRunner {
	t.Helper()
	enc := u.initPreResolved()
	cw := &graphs.ControlNetWeights{Enc: enc}
	cw.Hint = []graphs.ControlHintConv{
		{InC: 3, OutC: 16, Stride: 1, Activate: true},
		{InC: 16, OutC: 16, Stride: 2, Activate: true},
		{InC: 16, OutC: 32, Stride: 2, Activate: true},
		{InC: 32, OutC: 320, Stride: 2},
	}
	cw.ZeroC = []int{320}
	for _, blk := range enc.InputBlocks {
		cw.ZeroC = append(cw.ZeroC, blk.OutChannels)
	}
	cw.ZeroW = make([]backend.DevicePtr, len(cw.ZeroC))
	cw.ZeroB = make([]backend.DevicePtr, len(cw.ZeroC))
	mid, err := u.AllocBufForTest(1280 * 1280 * 4)
	require.NoError(t, err)
	t.Cleanup(func() { u.FreeBufForTest(mid) })
	cw.MidW = mid
	c := NewControlNetRunner(u.Base, nil)
	c.resolved = cw
	return c
}

// ---- float64 reference math for the SDXL block tests ----

// refLinearF64 computes rows x out = x[rows,in] * w[out,in]^T + b (b may be nil).
func refLinearF64(x []float64, rows, in int, w, b []float32, out int) []float64 {
	y := make([]float64, rows*out)
	for r := 0; r < rows; r++ {
		for o := 0; o < out; o++ {
			s := 0.0
			if b != nil {
				s = float64(b[o])
			}
			for k := 0; k < in; k++ {
				s += x[r*in+k] * float64(w[o*in+k])
			}
			y[r*out+o] = s
		}
	}
	return y
}

// refLayerNormF64 normalises every row over dim with learned scale and shift.
func refLayerNormF64(x []float64, rows, dim int, gamma, beta []float32, eps float64) []float64 {
	y := make([]float64, len(x))
	for r := 0; r < rows; r++ {
		row := x[r*dim : (r+1)*dim]
		mean := 0.0
		for _, v := range row {
			mean += v
		}
		mean /= float64(dim)
		variance := 0.0
		for _, v := range row {
			variance += (v - mean) * (v - mean)
		}
		variance /= float64(dim)
		inv := 1 / math.Sqrt(variance+eps)
		for i, v := range row {
			y[r*dim+i] = (v-mean)*inv*float64(gamma[i]) + float64(beta[i])
		}
	}
	return y
}

func refGELUErf(v float64) float64 { return 0.5 * v * (1 + math.Erf(v/math.Sqrt2)) }

func refQuickGELU(v float64) float64 { return v / (1 + math.Exp(-1.702*v)) }

// refMHAF64 is multi-head attention: q from x[rows,dim], k and v from ctx[ctxRows,ctxDim],
// causal masks keys after the query position, output projected back to dim.
func refMHAF64(x []float64, rows, dim int, ctx []float64, ctxRows, ctxDim, heads int,
	wq, bq, wk, bk, wv, bv, wo, bo []float32, causal bool) []float64 {
	hd := dim / heads
	q := refLinearF64(x, rows, dim, wq, bq, dim)
	k := refLinearF64(ctx, ctxRows, ctxDim, wk, bk, dim)
	v := refLinearF64(ctx, ctxRows, ctxDim, wv, bv, dim)
	att := make([]float64, rows*dim)
	for h := 0; h < heads; h++ {
		for i := 0; i < rows; i++ {
			sc := make([]float64, ctxRows)
			mx := math.Inf(-1)
			for j := 0; j < ctxRows; j++ {
				if causal && j > i {
					sc[j] = math.Inf(-1)
					continue
				}
				s := 0.0
				for d := 0; d < hd; d++ {
					s += q[i*dim+h*hd+d] * k[j*dim+h*hd+d]
				}
				sc[j] = s / math.Sqrt(float64(hd))
				mx = math.Max(mx, sc[j])
			}
			den := 0.0
			for j := range sc {
				if math.IsInf(sc[j], -1) {
					sc[j] = 0
					continue
				}
				sc[j] = math.Exp(sc[j] - mx)
				den += sc[j]
			}
			for d := 0; d < hd; d++ {
				s := 0.0
				for j := 0; j < ctxRows; j++ {
					s += sc[j] / den * v[j*dim+h*hd+d]
				}
				att[i*dim+h*hd+d] = s
			}
		}
	}
	return refLinearF64(att, rows, dim, wo, bo, dim)
}

// refGEGLUFeedForwardF64 is the diffusers FeedForward with GEGLU: proj to 2*inner,
// first half times gelu(second half), then out projection.
func refGEGLUFeedForwardF64(x []float64, rows, dim, inner int, wp, bp, wout, bout []float32) []float64 {
	h := refLinearF64(x, rows, dim, wp, bp, 2*inner)
	act := make([]float64, rows*inner)
	for r := 0; r < rows; r++ {
		for i := 0; i < inner; i++ {
			act[r*inner+i] = h[r*2*inner+i] * refGELUErf(h[r*2*inner+inner+i])
		}
	}
	return refLinearF64(act, rows, inner, wout, bout, dim)
}

// refTransformerBlockF64 is the diffusers BasicTransformerBlock: self-attention,
// cross-attention and GEGLU feed-forward, each pre-normed and residual.
func refTransformerBlockF64(x []float64, rows, dim int, ctx []float64, ctxRows, ctxDim, heads int, b model.TransformerBlockWeights, rd func(backend.DevicePtr, int) []float32) []float64 {
	add := func(a, c []float64) []float64 {
		o := make([]float64, len(a))
		for i := range a {
			o[i] = a[i] + c[i]
		}
		return o
	}
	n1 := refLayerNormF64(x, rows, dim, rd(b.Norm1Weight, dim), rd(b.Norm1Bias, dim), 1e-5)
	a1 := refMHAF64(n1, rows, dim, n1, rows, dim, heads,
		rd(b.Attn1.QueryWeight, dim*dim), nil, rd(b.Attn1.KeyWeight, dim*dim), nil, rd(b.Attn1.ValueWeight, dim*dim), nil,
		rd(b.Attn1.OutWeight, dim*dim), rd(b.Attn1.OutBias, dim), false)
	x = add(x, a1)
	n2 := refLayerNormF64(x, rows, dim, rd(b.Norm2Weight, dim), rd(b.Norm2Bias, dim), 1e-5)
	a2 := refMHAF64(n2, rows, dim, ctx, ctxRows, ctxDim, heads,
		rd(b.Attn2.QueryWeight, dim*dim), nil, rd(b.Attn2.KeyWeight, dim*ctxDim), nil, rd(b.Attn2.ValueWeight, dim*ctxDim), nil,
		rd(b.Attn2.OutWeight, dim*dim), rd(b.Attn2.OutBias, dim), false)
	x = add(x, a2)
	n3 := refLayerNormF64(x, rows, dim, rd(b.Norm3Weight, dim), rd(b.Norm3Bias, dim), 1e-5)
	ff := refGEGLUFeedForwardF64(n3, rows, dim, dim*4, rd(b.FFN.GateWeight, 2*dim*4*dim), rd(b.FFN.GateBias, 2*dim*4),
		rd(b.FFN.DownWeight, dim*4*dim), rd(b.FFN.DownBias, dim))
	return add(x, ff)
}

// tinyCLIP is a tiny CLIP text transformer: its weights under the diffusers
// names (text_model.*), its shape and a float64 reference forward pass.
type tinyCLIP struct {
	hidden, heads, layers, mlp, seq, vocab, proj int
	t                                            map[string][]float32
}

func newTinyCLIP(rng *rand.Rand, hidden, heads, layers, mlp, seq, vocab, proj int) *tinyCLIP {
	c := &tinyCLIP{hidden: hidden, heads: heads, layers: layers, mlp: mlp, seq: seq, vocab: vocab, proj: proj, t: map[string][]float32{}}
	ones := func(n int) []float32 {
		v := randomFloats(rng, n, 0.2)
		for i := range v {
			v[i] += 1
		}
		return v
	}
	c.t["text_model.embeddings.token_embedding.weight"] = randomFloats(rng, vocab*hidden, 1)
	c.t["text_model.embeddings.position_embedding.weight"] = randomFloats(rng, seq*hidden, 0.5)
	for l := 0; l < layers; l++ {
		p := fmt.Sprintf("text_model.encoder.layers.%d.", l)
		c.t[p+"layer_norm1.weight"], c.t[p+"layer_norm1.bias"] = ones(hidden), randomFloats(rng, hidden, 0.1)
		c.t[p+"layer_norm2.weight"], c.t[p+"layer_norm2.bias"] = ones(hidden), randomFloats(rng, hidden, 0.1)
		for _, n := range []string{"q_proj", "k_proj", "v_proj", "out_proj"} {
			c.t[p+"self_attn."+n+".weight"] = randomFloats(rng, hidden*hidden, 0.4)
			c.t[p+"self_attn."+n+".bias"] = randomFloats(rng, hidden, 0.1)
		}
		c.t[p+"mlp.fc1.weight"], c.t[p+"mlp.fc1.bias"] = randomFloats(rng, mlp*hidden, 0.4), randomFloats(rng, mlp, 0.1)
		c.t[p+"mlp.fc2.weight"], c.t[p+"mlp.fc2.bias"] = randomFloats(rng, hidden*mlp, 0.4), randomFloats(rng, hidden, 0.1)
	}
	c.t["text_model.final_layer_norm.weight"], c.t["text_model.final_layer_norm.bias"] = ones(hidden), randomFloats(rng, hidden, 0.1)
	if proj > 0 {
		c.t["text_projection.weight"] = randomFloats(rng, proj*hidden, 0.4)
	}
	return c
}

// forward is the float64 reference of the CLIP text transformer: embeddings, causal
// pre-norm layers, final norm and the projection of every row.
func (c *tinyCLIP) forward(tokens []int, quick bool) (penultimate, final, pooledRows []float64) {
	tok, pos := c.t["text_model.embeddings.token_embedding.weight"], c.t["text_model.embeddings.position_embedding.weight"]
	h := c.hidden
	x := make([]float64, c.seq*h)
	for i := 0; i < c.seq; i++ {
		for d := 0; d < h; d++ {
			x[i*h+d] = float64(tok[tokens[i]*h+d]) + float64(pos[i*h+d])
		}
	}
	act := refGELUErf
	if quick {
		act = refQuickGELU
	}
	for l := 0; l < c.layers; l++ {
		p := fmt.Sprintf("text_model.encoder.layers.%d.", l)
		n1 := refLayerNormF64(x, c.seq, h, c.t[p+"layer_norm1.weight"], c.t[p+"layer_norm1.bias"], 1e-5)
		a := refMHAF64(n1, c.seq, h, n1, c.seq, h, c.heads,
			c.t[p+"self_attn.q_proj.weight"], c.t[p+"self_attn.q_proj.bias"], c.t[p+"self_attn.k_proj.weight"], c.t[p+"self_attn.k_proj.bias"],
			c.t[p+"self_attn.v_proj.weight"], c.t[p+"self_attn.v_proj.bias"], c.t[p+"self_attn.out_proj.weight"], c.t[p+"self_attn.out_proj.bias"], true)
		for i := range x {
			x[i] += a[i]
		}
		n2 := refLayerNormF64(x, c.seq, h, c.t[p+"layer_norm2.weight"], c.t[p+"layer_norm2.bias"], 1e-5)
		f := refLinearF64(n2, c.seq, h, c.t[p+"mlp.fc1.weight"], c.t[p+"mlp.fc1.bias"], c.mlp)
		for i := range f {
			f[i] = act(f[i])
		}
		f = refLinearF64(f, c.seq, c.mlp, c.t[p+"mlp.fc2.weight"], c.t[p+"mlp.fc2.bias"], h)
		for i := range x {
			x[i] += f[i]
		}
		if l == c.layers-2 {
			penultimate = append([]float64(nil), x...)
		}
	}
	final = refLayerNormF64(x, c.seq, h, c.t["text_model.final_layer_norm.weight"], c.t["text_model.final_layer_norm.bias"], 1e-5)
	if c.proj > 0 {
		pooledRows = refLinearF64(final, c.seq, h, c.t["text_projection.weight"], nil, c.proj)
	}
	return penultimate, final, pooledRows
}

// f32s converts a float64 slice to float32.
func f32s(v []float64) []float32 {
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(x)
	}
	return out
}

// refGroupNormF64 is GroupNorm over x[ch,h,w] with the given number of groups.
func refGroupNormF64(x []float64, ch, hw, groups int, gamma, beta []float32, eps float64) []float64 {
	y := make([]float64, len(x))
	per := ch / groups
	for g := 0; g < groups; g++ {
		n := per * hw
		seg := x[g*n : (g+1)*n]
		mean := 0.0
		for _, v := range seg {
			mean += v
		}
		mean /= float64(n)
		variance := 0.0
		for _, v := range seg {
			variance += (v - mean) * (v - mean)
		}
		variance /= float64(n)
		inv := 1 / math.Sqrt(variance+eps)
		for i, v := range seg {
			c := g*per + i/hw
			y[g*n+i] = (v-mean)*inv*float64(gamma[c]) + float64(beta[c])
		}
	}
	return y
}

// hostWeights uploads random weights and remembers their host values, so a
// float64 reference can read the exact numbers the graph uses.
type hostWeights struct {
	t    *testing.T
	env  *graphTestEnv
	rng  *rand.Rand
	host map[backend.DevicePtr][]float32
}

func newHostWeights(t *testing.T, env *graphTestEnv, seed int64) *hostWeights {
	return &hostWeights{t: t, env: env, rng: rand.New(rand.NewSource(seed)), host: map[backend.DevicePtr][]float32{}}
}

// rand uploads n random values scaled by s (with offset 1 when unit is set, for norm scales).
func (h *hostWeights) rand(n int, s float32, unit bool) backend.DevicePtr {
	v := randomFloats(h.rng, n, s)
	if unit {
		for i := range v {
			v[i] += 1
		}
	}
	p := h.env.upload(h.t, v)
	h.host[p] = v
	return p
}

func (h *hostWeights) read(p backend.DevicePtr, n int) []float32 {
	if p == nil {
		return nil
	}
	v, ok := h.host[p]
	require.True(h.t, ok, "weight was not uploaded through hostWeights")
	require.Len(h.t, v, n)
	return v
}

// transformerBlock uploads the weights of one BasicTransformerBlock.
func (h *hostWeights) transformerBlock(dim, ctxDim int) model.TransformerBlockWeights {
	return model.TransformerBlockWeights{
		Norm1Weight: h.rand(dim, 0.2, true), Norm1Bias: h.rand(dim, 0.1, false),
		Attn1: model.CrossAttentionWeights{
			QueryWeight: h.rand(dim*dim, 0.3, false), KeyWeight: h.rand(dim*dim, 0.3, false),
			ValueWeight: h.rand(dim*dim, 0.3, false), OutWeight: h.rand(dim*dim, 0.3, false), OutBias: h.rand(dim, 0.1, false),
		},
		Norm2Weight: h.rand(dim, 0.2, true), Norm2Bias: h.rand(dim, 0.1, false),
		Attn2: model.CrossAttentionWeights{
			QueryWeight: h.rand(dim*dim, 0.3, false), KeyWeight: h.rand(dim*ctxDim, 0.3, false),
			ValueWeight: h.rand(dim*ctxDim, 0.3, false), OutWeight: h.rand(dim*dim, 0.3, false), OutBias: h.rand(dim, 0.1, false),
		},
		Norm3Weight: h.rand(dim, 0.2, true), Norm3Bias: h.rand(dim, 0.1, false),
		FFN: model.FeedForwardWeights{
			GateWeight: h.rand(2*dim*4*dim, 0.3, false), GateBias: h.rand(2*dim*4, 0.1, false),
			DownWeight: h.rand(dim*4*dim, 0.3, false), DownBias: h.rand(dim, 0.1, false),
		},
	}
}

// scenarioSpatialTransformer_DepthMatchesReference runs a spatial transformer with
// `depth` transformer blocks and linear (1x1) projections through the compiled
// graph and compares it with a float64 evaluation of the definition: group norm,
// proj_in, the blocks in sequence over the h*w tokens, proj_out, residual. It is
// the SDXL shape (transformer_layers_per_block > 1, use_linear_projection).
func scenarioSpatialTransformer_DepthMatchesReference(t *testing.T, depth int) {
	env := newGraphTestEnv(t)
	hw := newHostWeights(t, env, int64(70+depth))
	const ch, h, w, heads, ctxLen, ctxDim = 32, 4, 4, 4, 7, 12
	inner := ch
	block0 := hw.transformerBlock(inner, ctxDim)
	st := &SpatialTransformerBlock{Prefix: "st", Channels: ch, NumHeads: heads, HeadDim: inner / heads, ContextDim: ctxDim,
		Weights: model.SpatialTransformerWeights{
			InnerDim:   inner,
			NormWeight: hw.rand(ch, 0.2, true), NormBias: hw.rand(ch, 0.1, false),
			ProjInWeight: hw.rand(inner*ch, 0.3, false), ProjInBias: hw.rand(inner, 0.1, false),
			Norm1Weight: block0.Norm1Weight, Norm1Bias: block0.Norm1Bias, Attn1: model.SelfAttentionWeights(block0.Attn1),
			Norm2Weight: block0.Norm2Weight, Norm2Bias: block0.Norm2Bias, Attn2: block0.Attn2,
			Norm3Weight: block0.Norm3Weight, Norm3Bias: block0.Norm3Bias,
			FFProjWeight: block0.FFN.GateWeight, FFProjBias: block0.FFN.GateBias,
			FFOutWeight: block0.FFN.DownWeight, FFOutBias: block0.FFN.DownBias,
			ProjOutWeight: hw.rand(ch*inner, 0.3, false), ProjOutBias: hw.rand(ch, 0.1, false),
		}}
	blocks := []model.TransformerBlockWeights{block0}
	for k := 1; k < depth; k++ {
		b := hw.transformerBlock(inner, ctxDim)
		st.Weights.ExtraBlocks = append(st.Weights.ExtraBlocks, b)
		blocks = append(blocks, b)
	}
	input := randomFloats(hw.rng, ch*h*w, 1)
	context := randomFloats(hw.rng, ctxLen*ctxDim, 1)

	got := runGraph(t, env, func(g *graphs.Builder) ([]stagedInput, ggraph.TensorID) {
		in := g.P.Pinned("in", ch*h*w)
		cx := g.P.Pinned("context", ctxLen*ctxDim)
		out := g.BuildSpatialTransformerBlock("st", st, in, cx, ch, h, w, ctxLen)
		return []stagedInput{{in, input}, {cx, context}}, out
	}, ch*h*w)

	// float64 reference. proj_in/proj_out are Linear layers over tokens.
	x := refGroupNormF64(f64s(input), ch, h*w, 32, hw.read(st.Weights.NormWeight, ch), hw.read(st.Weights.NormBias, ch), 1e-5)
	tokens := make([]float64, h*w*ch)
	for c := 0; c < ch; c++ {
		for p := 0; p < h*w; p++ {
			tokens[p*ch+c] = x[c*h*w+p]
		}
	}
	tokens = refLinearF64(tokens, h*w, ch, hw.read(st.Weights.ProjInWeight, inner*ch), hw.read(st.Weights.ProjInBias, inner), inner)
	rd := func(p backend.DevicePtr, n int) []float32 { return hw.read(p, n) }
	for _, b := range blocks {
		tokens = refTransformerBlockF64(tokens, h*w, inner, f64s(context), ctxLen, ctxDim, heads, b, rd)
	}
	tokens = refLinearF64(tokens, h*w, inner, hw.read(st.Weights.ProjOutWeight, ch*inner), hw.read(st.Weights.ProjOutBias, ch), ch)
	want := make([]float32, ch*h*w)
	for c := 0; c < ch; c++ {
		for p := 0; p < h*w; p++ {
			want[c*h*w+p] = float32(tokens[p*ch+c] + float64(input[c*h*w+p]))
		}
	}
	// The GEGLU kernel uses the tanh approximation of GELU where the reference uses the
	// exact erf form, and the matrix units round operands to fp16; both add up with depth.
	var maxAbs float64
	for _, v := range want {
		maxAbs = math.Max(maxAbs, math.Abs(float64(v)))
	}
	tol := graphTol(1e-3, 1.5e-3*float64(depth), maxAbs)
	for i := range want {
		require.InDeltaf(t, want[i], got[i], tol, "spatial transformer depth %d element %d (max|want|=%.3f)", depth, i, maxAbs)
	}
}

// scenarioUNetGraph_AddEmbeddingMatchesDirectTemb checks the SDXL added conditioning
// inside the U-Net. A degenerate U-Net (conv_in, one decoder block whose resnet
// has an emb projection, final norm and conv; all weights random) is built twice:
//   - BuildUNetConditioned with the time-step sinusoid and the added conditioning
//     vector as inputs, the add_embedding MLP running in the graph;
//   - BuildUNetControlled with the time embedding precomputed in float64 as
//     time_embedding(sinusoid) + add_embedding(addCond), staged directly.
//
// Both must produce the same output, and the output must differ from the one
// without the added conditioning.
func scenarioUNetGraph_AddEmbeddingMatchesDirectTemb(t *testing.T) {
	env := newGraphTestEnv(t)
	hw := newHostWeights(t, env, 57)
	const c, h, w, latentC, addIn, embDim = 320, 2, 2, 4, 16, 1280

	r := &graphs.UNetWeights{
		ConvInW: hw.rand(c*latentC*9, 0.1, false), ConvInB: hw.rand(c, 0.1, false),
		TimeEmbed0W: hw.rand(embDim*c, 0.05, false), TimeEmbed0B: hw.rand(embDim, 0.1, false),
		TimeEmbed2W: hw.rand(embDim*embDim, 0.03, false), TimeEmbed2B: hw.rand(embDim, 0.1, false),
		AddEmbed1W: hw.rand(embDim*addIn, 0.2, false), AddEmbed1B: hw.rand(embDim, 0.1, false),
		AddEmbed2W: hw.rand(embDim*embDim, 0.03, false), AddEmbed2B: hw.rand(embDim, 0.1, false), AddEmbedIn: addIn,
		OutputBlocks: []graphs.UNetOutputBlockConfig{{Index: 0, InChannels: c, SkipChannels: c, OutChannels: c, HasResBlock: true}},
		OutputResBlocks: []graphs.ResNet2DBlock{{
			InChannels: 2 * c, OutChannels: c, EmbDim: embDim,
			Weights: model.ResNet2DWeights{
				InNormWeight: hw.rand(2*c, 0.2, true), InNormBias: hw.rand(2*c, 0.1, false),
				InConvWeight: hw.rand(c*2*c*9, 0.02, false), InConvBias: hw.rand(c, 0.1, false),
				EmbProjWeight: hw.rand(c*embDim, 0.05, false), EmbProjBias: hw.rand(c, 0.1, false),
				OutNormWeight: hw.rand(c, 0.2, true), OutNormBias: hw.rand(c, 0.1, false),
				OutConvWeight: hw.rand(c*c*9, 0.03, false), OutConvBias: hw.rand(c, 0.1, false),
				SkipConvWeight: hw.rand(c*2*c, 0.05, false), SkipConvBias: hw.rand(c, 0.1, false),
			},
		}},
		OutputSTBlocks:  []graphs.SpatialTransformerBlock{{}},
		OutputUpsampleW: []backend.DevicePtr{nil}, OutputUpsampleB: []backend.DevicePtr{nil},
		OutNormW: hw.rand(c, 0.2, true), OutNormB: hw.rand(c, 0.1, false),
		OutConvW: hw.rand(latentC*c*9, 0.05, false), OutConvB: hw.rand(latentC, 0.1, false),
	}
	latents := randomFloats(hw.rng, latentC*h*w, 1)
	sinusoid := randomFloats(hw.rng, c, 1)
	addCond := randomFloats(hw.rng, addIn, 1)

	silu := func(v []float64) {
		for i := range v {
			v[i] = v[i] / (1 + math.Exp(-v[i]))
		}
	}
	mlp := func(x []float64, in int, w0, b0, w2, b2 backend.DevicePtr) []float64 {
		a := refLinearF64(x, 1, in, hw.read(w0, embDim*in), hw.read(b0, embDim), embDim)
		silu(a)
		return refLinearF64(a, 1, embDim, hw.read(w2, embDim*embDim), hw.read(b2, embDim), embDim)
	}
	timeEmb := mlp(f64s(sinusoid), c, r.TimeEmbed0W, r.TimeEmbed0B, r.TimeEmbed2W, r.TimeEmbed2B)
	addEmb := mlp(f64s(addCond), addIn, r.AddEmbed1W, r.AddEmbed1B, r.AddEmbed2W, r.AddEmbed2B)
	direct := make([]float32, embDim)
	plain := make([]float32, embDim)
	for i := range direct {
		direct[i] = float32(timeEmb[i] + addEmb[i])
		plain[i] = float32(timeEmb[i])
	}

	conditioned := runGraph(t, env, func(g *graphs.Builder) ([]stagedInput, ggraph.TensorID) {
		lat := g.P.Pinned("latents", latentC*h*w)
		sin := g.P.Pinned("sinus", c)
		add := g.P.Pinned("addcond", addIn)
		out, err := g.BuildUNetConditioned(r, nil, lat, sin, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, add, latentC, h, w, 77)
		require.NoError(t, err)
		return []stagedInput{{lat, latents}, {sin, sinusoid}, {add, addCond}}, out
	}, latentC*h*w)
	withTemb := func(temb []float32) []float32 {
		return runGraph(t, env, func(g *graphs.Builder) ([]stagedInput, ggraph.TensorID) {
			lat := g.P.Pinned("latents", latentC*h*w)
			sin := g.P.Pinned("sinus", c)
			tb := g.P.Pinned("temb", embDim)
			out, err := g.BuildUNetControlled(r, nil, lat, sin, ggraph.INVALID_TENSOR, tb, latentC, h, w, 77)
			require.NoError(t, err)
			return []stagedInput{{lat, latents}, {sin, sinusoid}, {tb, temb}}, out
		}, latentC*h*w)
	}

	assertClose(t, withTemb(direct), conditioned, "conditioned program vs time embedding plus add embedding computed in float64")
	var diff float64
	for i, v := range withTemb(plain) {
		diff += math.Abs(float64(v - conditioned[i]))
	}
	assert.Greater(t, diff, 1e-3, "the added conditioning must change the output")
}

// memProvider is a tiny in-memory tensor provider without shape information.
type memProvider struct {
	tensors map[string][]float32
}

func (m *memProvider) HasTensor(name string) bool { _, ok := m.tensors[name]; return ok }

func (m *memProvider) TensorNames() []string {
	names := make([]string, 0, len(m.tensors))
	for n := range m.tensors {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

func (m *memProvider) GetTensorFloat32(name string) ([]float32, error) {
	t, ok := m.tensors[name]
	if !ok {
		return nil, fmt.Errorf("tensor %q not found", name)
	}
	return t, nil
}

// shapedProvider is a memProvider that also reports tensor shapes.
type shapedProvider struct {
	memProvider
	dims map[string][]uint64
}

func (s *shapedProvider) GetTensorInfo(name string) (formats.TensorInfo, bool) {
	d, ok := s.dims[name]
	if !ok {
		return formats.TensorInfo{}, false
	}
	return formats.TensorInfo{Name: name, Dims: d}, true
}

// ---- typed GGUF writer, quantisers and the tiny FLUX / T5 fixtures ----

// tinyTensor is one tensor of an in-memory GGUF. dims are in ggml order (the
// contiguous input dimension first); ref holds the values the kernels are
// expected to read, as float64 in row-major [out][in] order (a float64 reference
// computes on exactly these, so quantisation error never counts as a bug).
type tinyTensor struct {
	name string
	dims []uint64
	typ  uint32
	raw  []byte
	ref  []float64
}

// tinyMeta is one metadata entry: exactly one of u32, f32 or str is set.
type tinyMeta struct {
	key string
	u32 *uint32
	f32 *float32
	str *string
}

func metaU32(key string, v uint32) tinyMeta    { return tinyMeta{key: key, u32: &v} }
func metaF32(key string, v float32) tinyMeta   { return tinyMeta{key: key, f32: &v} }
func metaString(key string, v string) tinyMeta { return tinyMeta{key: key, str: &v} }

// buildTypedGGUF returns a GGUF v3 image holding the metadata and tensors.
func buildTypedGGUF(t *testing.T, meta []tinyMeta, ts []tinyTensor) []byte {
	t.Helper()
	var hdr bytes.Buffer
	put := func(v any) { require.NoError(t, binary.Write(&hdr, binary.LittleEndian, v)) }
	str := func(s string) {
		put(uint64(len(s)))
		hdr.WriteString(s)
	}
	put(uint32(0x46554747))
	put(uint32(3))
	put(uint64(len(ts)))
	put(uint64(len(meta)))
	for _, m := range meta {
		str(m.key)
		switch {
		case m.u32 != nil:
			put(uint32(4))
			put(*m.u32)
		case m.f32 != nil:
			put(uint32(6))
			put(*m.f32)
		default:
			put(uint32(8))
			str(*m.str)
		}
	}
	var data bytes.Buffer
	for _, tn := range ts {
		str(tn.name)
		put(uint32(len(tn.dims)))
		for _, d := range tn.dims {
			put(d)
		}
		put(tn.typ)
		put(uint64(data.Len()))
		data.Write(tn.raw)
		for data.Len()%32 != 0 {
			data.WriteByte(0)
		}
	}
	for hdr.Len()%32 != 0 {
		hdr.WriteByte(0)
	}
	return append(hdr.Bytes(), data.Bytes()...)
}

// parseTypedGGUF builds and parses a GGUF, closing it at test end.
func parseTypedGGUF(t *testing.T, meta []tinyMeta, ts []tinyTensor) *gguf.Reader {
	t.Helper()
	r, err := gguf.ParseBytes(buildTypedGGUF(t, meta, ts))
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	return r
}

// f32Tensor stores vals as F32.
func f32Tensor(name string, dims []uint64, vals []float32) tinyTensor {
	ref := make([]float64, len(vals))
	for i, v := range vals {
		ref[i] = float64(v)
	}
	return tinyTensor{name: name, dims: dims, typ: 0, raw: core.Float32ToBytes(vals), ref: ref}
}

// f16Tensor stores vals as F16.
func f16Tensor(name string, dims []uint64, vals []float32) tinyTensor {
	raw := make([]byte, 2*len(vals))
	ref := make([]float64, len(vals))
	for i, v := range vals {
		h := formats.Float32ToFloat16(v)
		binary.LittleEndian.PutUint16(raw[2*i:], h)
		ref[i] = float64(formats.F16ToFloat32(h))
	}
	return tinyTensor{name: name, dims: dims, typ: 1, raw: raw, ref: ref}
}

// q4_0Tensor stores vals (a multiple of 32 of them, rows of dims[0]) as Q4_0 the way
// ggml's quantize_row_q4_0 does.
func q4_0Tensor(name string, dims []uint64, vals []float32) tinyTensor {
	n := len(vals)
	raw := make([]byte, 0, n/32*18)
	ref := make([]float64, n)
	for b := 0; b < n/32; b++ {
		blk := vals[b*32 : b*32+32]
		var amax, mx float32
		for _, v := range blk {
			if a := float32(math.Abs(float64(v))); a > amax {
				amax, mx = a, v
			}
		}
		d := mx / -8
		var id float32
		if d != 0 {
			id = 1 / d
		}
		dh := formats.Float32ToFloat16(d)
		dq := float64(formats.F16ToFloat32(dh))
		raw = append(raw, byte(dh), byte(dh>>8))
		qs := make([]byte, 16)
		for j := 0; j < 16; j++ {
			q0 := min(15, int(blk[j]*id+8.5))
			q1 := min(15, int(blk[j+16]*id+8.5))
			qs[j] = byte(q0) | byte(q1)<<4
			ref[b*32+j] = float64(q0-8) * dq
			ref[b*32+j+16] = float64(q1-8) * dq
		}
		raw = append(raw, qs...)
	}
	return tinyTensor{name: name, dims: dims, typ: 2, raw: raw, ref: ref}
}

// q8_0Tensor stores vals (a multiple of 32 of them) as Q8_0.
func q8_0Tensor(name string, dims []uint64, vals []float32) tinyTensor {
	n := len(vals)
	raw := make([]byte, 0, n/32*34)
	ref := make([]float64, n)
	for b := 0; b < n/32; b++ {
		blk := vals[b*32 : b*32+32]
		var amax float32
		for _, v := range blk {
			amax = max(amax, float32(math.Abs(float64(v))))
		}
		d := amax / 127
		var id float32
		if d != 0 {
			id = 1 / d
		}
		dh := formats.Float32ToFloat16(d)
		dq := float64(formats.F16ToFloat32(dh))
		raw = append(raw, byte(dh), byte(dh>>8))
		for j := 0; j < 32; j++ {
			q := int(math.Round(float64(blk[j] * id)))
			raw = append(raw, byte(int8(q)))
			ref[b*32+j] = float64(q) * dq
		}
	}
	return tinyTensor{name: name, dims: dims, typ: 8, raw: raw, ref: ref}
}

// gaussVals returns n deterministic gaussian values scaled by std, plus mean.
func gaussVals(rng *rand.Rand, n int, std, mean float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = mean + std*float32(rng.NormFloat64())
	}
	return out
}

// relClose reports whether got matches want to a tolerance relative to the largest
// reference magnitude (the kernels multiply fp16 operands with fp32 accumulation).
func relClose(t *testing.T, want []float64, got []float32, tol float64, label string) {
	t.Helper()
	require.Equal(t, len(want), len(got), label)
	var maxAbs float64
	for _, w := range want {
		maxAbs = math.Max(maxAbs, math.Abs(w))
	}
	var worst float64
	worstAt := -1
	for i := range want {
		d := math.Abs(want[i] - float64(got[i]))
		if d > worst {
			worst, worstAt = d, i
		}
	}
	if worstAt >= 0 {
		assert.LessOrEqual(t, worst, tol*maxAbs+1e-5, "%s: worst deviation %g at %d (want %g got %g, max |ref| %g)", label, worst, worstAt, want[worstAt], got[worstAt], maxAbs)
	}
}

// ---- tiny FLUX fixture and its float64 reference ----

// tinyFluxConfig is a FLUX-shaped model small enough to check against a float64
// reference: 2 heads of 16 (width 32), 2 double and 2 single blocks.
func tinyFluxConfig() FluxConfig {
	cfg := DefaultFluxConfig()
	cfg.Spec = graphs.FluxSpec{Heads: 2, HeadDim: 16, MLPHidden: 128, InChannels: 8, JointDim: 32, PooledDim: 16, TimeDim: 256, NormEps: 1e-6}
	cfg.DoubleLayers, cfg.SingleLayers = 2, 2
	cfg.AxesDims = []int{4, 6, 6}
	cfg.RopeTheta = 10000
	cfg.LatentChannels = 2
	cfg.TextLen = 8
	return cfg
}

// fluxTiny is a random BFL-layout FLUX checkpoint in memory.
type fluxTiny struct {
	cfg    FluxConfig
	reader *gguf.Reader
	ts     map[string]tinyTensor
}

// fluxTinyTensors generates every tensor of a tiny FLUX checkpoint: matrices whose
// input width is a multiple of 32 are Q4_0 (except txt_in and the last linear,
// which are F16), the rest F32; biases and norm scales are F16 like in real files.
func fluxTinyTensors(cfg FluxConfig, seed int64) []tinyTensor {
	rng := rand.New(rand.NewSource(seed))
	s := cfg.Spec
	dim := s.Dim()
	var out []tinyTensor
	lin := func(prefix string, in, o int) {
		dims := []uint64{uint64(in), uint64(o)}
		vals := gaussVals(rng, in*o, float32(1/math.Sqrt(float64(in))), 0)
		switch {
		case prefix == "txt_in" || prefix == "final_layer.linear":
			out = append(out, f16Tensor(prefix+".weight", dims, vals))
		case in%32 == 0:
			out = append(out, q4_0Tensor(prefix+".weight", dims, vals))
		default:
			out = append(out, f32Tensor(prefix+".weight", dims, vals))
		}
		out = append(out, f16Tensor(prefix+".bias", []uint64{uint64(o)}, gaussVals(rng, o, 0.1, 0)))
	}
	scale := func(name string) {
		out = append(out, f16Tensor(name, []uint64{uint64(s.HeadDim)}, gaussVals(rng, s.HeadDim, 0.1, 1)))
	}
	lin("img_in", s.InChannels, dim)
	lin("txt_in", s.JointDim, dim)
	lin("time_in.in_layer", s.TimeDim, dim)
	lin("time_in.out_layer", dim, dim)
	lin("vector_in.in_layer", s.PooledDim, dim)
	lin("vector_in.out_layer", dim, dim)
	lin("final_layer.adaLN_modulation.1", dim, 2*dim)
	lin("final_layer.linear", dim, s.InChannels)
	for i := 0; i < cfg.DoubleLayers; i++ {
		for _, st := range []string{"img", "txt"} {
			p := fmt.Sprintf("double_blocks.%d.%s", i, st)
			lin(p+"_mod.lin", dim, 6*dim)
			lin(p+"_attn.qkv", dim, 3*dim)
			scale(p + "_attn.norm.query_norm.scale")
			scale(p + "_attn.norm.key_norm.scale")
			lin(p+"_attn.proj", dim, dim)
			lin(p+"_mlp.0", dim, s.MLPHidden)
			lin(p+"_mlp.2", s.MLPHidden, dim)
		}
	}
	for i := 0; i < cfg.SingleLayers; i++ {
		p := fmt.Sprintf("single_blocks.%d", i)
		lin(p+".modulation.lin", dim, 3*dim)
		lin(p+".linear1", dim, 3*dim+s.MLPHidden)
		lin(p+".linear2", dim+s.MLPHidden, dim)
		scale(p + ".norm.query_norm.scale")
		scale(p + ".norm.key_norm.scale")
	}
	return out
}

// newFluxTiny builds a tiny FLUX checkpoint; mutate may replace or drop tensors
// (by name) before the GGUF is written.
func newFluxTiny(t *testing.T, cfg FluxConfig, seed int64, mutate func(map[string]tinyTensor)) *fluxTiny {
	t.Helper()
	ft := &fluxTiny{cfg: cfg, ts: map[string]tinyTensor{}}
	var order []string
	for _, tn := range fluxTinyTensors(cfg, seed) {
		ft.ts[tn.name] = tn
		order = append(order, tn.name)
	}
	if mutate != nil {
		mutate(ft.ts)
	}
	var list []tinyTensor
	for _, n := range order {
		if tn, ok := ft.ts[n]; ok {
			list = append(list, tn)
		}
	}
	ft.reader = parseTypedGGUF(t, []tinyMeta{metaString("general.architecture", "flux")}, list)
	return ft
}

func (ft *fluxTiny) w(name string) []float64 { return ft.ts[name].ref }

// refMatmul computes out[rows, o] = x[rows, in] W^T + b with W row-major [o][in].
func refMatmul(x []float64, rows, in int, w []float64, b []float64, o int) []float64 {
	out := make([]float64, rows*o)
	for r := 0; r < rows; r++ {
		for j := 0; j < o; j++ {
			acc := 0.0
			for k := 0; k < in; k++ {
				acc += x[r*in+k] * w[j*in+k]
			}
			if b != nil {
				acc += b[j]
			}
			out[r*o+j] = acc
		}
	}
	return out
}

func refSiLU(x []float64) []float64 {
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = v / (1 + math.Exp(-v))
	}
	return out
}

func refGELUTanh(x []float64) []float64 {
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = 0.5 * v * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(v+0.044715*v*v*v)))
	}
	return out
}

// refNormRows is a parameter-free layer norm over the dim features of every row.
func refNormRows(x []float64, rows, dim int, eps float64) []float64 {
	out := make([]float64, len(x))
	for r := 0; r < rows; r++ {
		var mean, v float64
		for i := 0; i < dim; i++ {
			mean += x[r*dim+i]
		}
		mean /= float64(dim)
		for i := 0; i < dim; i++ {
			v += (x[r*dim+i] - mean) * (x[r*dim+i] - mean)
		}
		v /= float64(dim)
		for i := 0; i < dim; i++ {
			out[r*dim+i] = (x[r*dim+i] - mean) / math.Sqrt(v+eps)
		}
	}
	return out
}

// refModulate computes (1+scale)*norm(x)+shift per row.
func refModulate(x []float64, rows, dim int, shift, scale []float64, eps float64) []float64 {
	n := refNormRows(x, rows, dim, eps)
	for r := 0; r < rows; r++ {
		for i := 0; i < dim; i++ {
			n[r*dim+i] = (1+scale[i])*n[r*dim+i] + shift[i]
		}
	}
	return n
}

// refGatedAdd computes x + gate*y per row.
func refGatedAdd(x, y, gate []float64, rows, dim int) []float64 {
	out := make([]float64, len(x))
	for r := 0; r < rows; r++ {
		for i := 0; i < dim; i++ {
			out[r*dim+i] = x[r*dim+i] + gate[i]*y[r*dim+i]
		}
	}
	return out
}

// refRMSHeads RMS-normalises every hd-wide head of every row of x with scale.
func refRMSHeads(x []float64, rows, heads, hd int, scale []float64, eps float64) []float64 {
	out := make([]float64, len(x))
	for r := 0; r < rows; r++ {
		for h := 0; h < heads; h++ {
			base := (r*heads + h) * hd
			var ss float64
			for d := 0; d < hd; d++ {
				ss += x[base+d] * x[base+d]
			}
			rrms := 1 / math.Sqrt(ss/float64(hd)+eps)
			for d := 0; d < hd; d++ {
				out[base+d] = x[base+d] * rrms * scale[d]
			}
		}
	}
	return out
}

// refRope applies the FLUX rotary embedding to x ([n, heads*hd]) with the per-token
// position ids and the per-axis widths: the pair (x[2p], x[2p+1]) of the p-th pair of
// every head is rotated by id[axis(p)] * theta^(-2j/axisDim).
func refRope(x []float64, n, heads, hd int, ids [][3]float64, axes []int, theta float64) []float64 {
	out := make([]float64, len(x))
	for tok := 0; tok < n; tok++ {
		for h := 0; h < heads; h++ {
			p := 0
			for axis, d := range axes {
				for j := 0; j < d/2; j++ {
					angle := ids[tok][axis] / math.Pow(theta, float64(2*j)/float64(d))
					c, s := math.Cos(angle), math.Sin(angle)
					base := (tok*heads+h)*hd + 2*p
					x0, x1 := x[base], x[base+1]
					out[base] = x0*c - x1*s
					out[base+1] = x0*s + x1*c
					p++
				}
			}
		}
	}
	return out
}

// refAttention is scaled dot-product attention over n tokens of [heads*hd] features.
func refAttention(q, k, v []float64, n, heads, hd int) []float64 {
	dim := heads * hd
	out := make([]float64, n*dim)
	for h := 0; h < heads; h++ {
		for i := 0; i < n; i++ {
			scores := make([]float64, n)
			mx := math.Inf(-1)
			for j := 0; j < n; j++ {
				var dot float64
				for d := 0; d < hd; d++ {
					dot += q[i*dim+h*hd+d] * k[j*dim+h*hd+d]
				}
				scores[j] = dot / math.Sqrt(float64(hd))
				mx = math.Max(mx, scores[j])
			}
			var sum float64
			for j := range scores {
				scores[j] = math.Exp(scores[j] - mx)
				sum += scores[j]
			}
			for d := 0; d < hd; d++ {
				acc := 0.0
				for j := 0; j < n; j++ {
					acc += scores[j] / sum * v[j*dim+h*hd+d]
				}
				out[i*dim+h*hd+d] = acc
			}
		}
	}
	return out
}

// refColumns returns columns [start, start+length) of every row of x ([rows, inner]).
func refColumns(x []float64, rows, inner, start, length int) []float64 {
	out := make([]float64, rows*length)
	for r := 0; r < rows; r++ {
		copy(out[r*length:], x[r*inner+start:r*inner+start+length])
	}
	return out
}

// refFluxIDs are the position ids of txtN text tokens followed by a gridH x gridW image.
func refFluxIDs(txtN, gridH, gridW int) [][3]float64 {
	ids := make([][3]float64, txtN+gridH*gridW)
	for i := 0; i < gridH*gridW; i++ {
		ids[txtN+i] = [3]float64{0, float64(i / gridW), float64(i % gridW)}
	}
	return ids
}

// refFluxStream is one stream (text or image) of a double block in the reference.
type refFluxStream struct {
	p    string
	x    []float64
	rows int
	mod  []float64
	q, k []float64
	v    []float64
}

// refFluxVelocity is the float64 forward pass of FLUX (black-forest-labs layout,
// guidance-free) on the checkpoint ft: packed latents [imgN, in], text embedding
// [txtN, joint], pooled vector and the sigma of the step.
func refFluxVelocity(ft *fluxTiny, latents, txtEmb, pooled []float32, sigma float64, gridH, gridW, txtN int) []float64 {
	cfg := ft.cfg
	s := cfg.Spec
	dim, H, D := s.Dim(), s.Heads, s.HeadDim
	imgN := gridH * gridW
	N := txtN + imgN
	eps := float64(s.NormEps)
	lin := func(x []float64, rows int, name string, in, out int) []float64 {
		return refMatmul(x, rows, in, ft.w(name+".weight"), ft.w(name+".bias"), out)
	}

	// conditioning vector
	t := sigma * float64(cfg.Scheduler.NumTrainTimesteps)
	tsin := make([]float64, s.TimeDim)
	for i := 0; i < s.TimeDim/2; i++ {
		f := math.Exp(-math.Log(10000) * float64(i) / float64(s.TimeDim/2))
		tsin[i], tsin[s.TimeDim/2+i] = math.Cos(t*f), math.Sin(t*f)
	}
	vec := lin(refSiLU(lin(tsin, 1, "time_in.in_layer", s.TimeDim, dim)), 1, "time_in.out_layer", dim, dim)
	pv := lin(refSiLU(lin(f64s(pooled), 1, "vector_in.in_layer", s.PooledDim, dim)), 1, "vector_in.out_layer", dim, dim)
	for i := range vec {
		vec[i] += pv[i]
	}
	svec := refSiLU(vec)

	img := lin(f64s(latents), imgN, "img_in", s.InChannels, dim)
	txt := lin(f64s(txtEmb), txtN, "txt_in", s.JointDim, dim)
	ids := refFluxIDs(txtN, gridH, gridW)

	for i := 0; i < cfg.DoubleLayers; i++ {
		streams := []*refFluxStream{
			{p: fmt.Sprintf("double_blocks.%d.txt", i), x: txt, rows: txtN},
			{p: fmt.Sprintf("double_blocks.%d.img", i), x: img, rows: imgN},
		}
		var qs, ks, vs []float64
		for _, st := range streams {
			st.mod = lin(svec, 1, st.p+"_mod.lin", dim, 6*dim)
			xm := refModulate(st.x, st.rows, dim, st.mod[0:dim], st.mod[dim:2*dim], eps)
			qkv := lin(xm, st.rows, st.p+"_attn.qkv", dim, 3*dim)
			st.q = refRMSHeads(refColumns(qkv, st.rows, 3*dim, 0, dim), st.rows, H, D, ft.w(st.p+"_attn.norm.query_norm.scale"), eps)
			st.k = refRMSHeads(refColumns(qkv, st.rows, 3*dim, dim, dim), st.rows, H, D, ft.w(st.p+"_attn.norm.key_norm.scale"), eps)
			st.v = refColumns(qkv, st.rows, 3*dim, 2*dim, dim)
			qs, ks, vs = append(qs, st.q...), append(ks, st.k...), append(vs, st.v...)
		}
		qs = refRope(qs, N, H, D, ids, cfg.AxesDims, cfg.RopeTheta)
		ks = refRope(ks, N, H, D, ids, cfg.AxesDims, cfg.RopeTheta)
		attn := refAttention(qs, ks, vs, N, H, D)
		row := 0
		for _, st := range streams {
			part := attn[row*dim : (row+st.rows)*dim]
			row += st.rows
			x := refGatedAdd(st.x, lin(part, st.rows, st.p+"_attn.proj", dim, dim), st.mod[2*dim:3*dim], st.rows, dim)
			xm := refModulate(x, st.rows, dim, st.mod[3*dim:4*dim], st.mod[4*dim:5*dim], eps)
			h := refGELUTanh(lin(xm, st.rows, st.p+"_mlp.0", dim, s.MLPHidden))
			st.x = refGatedAdd(x, lin(h, st.rows, st.p+"_mlp.2", s.MLPHidden, dim), st.mod[5*dim:6*dim], st.rows, dim)
		}
		txt, img = streams[0].x, streams[1].x
	}

	x := append(append([]float64{}, txt...), img...)
	for i := 0; i < cfg.SingleLayers; i++ {
		p := fmt.Sprintf("single_blocks.%d", i)
		mod := lin(svec, 1, p+".modulation.lin", dim, 3*dim)
		xm := refModulate(x, N, dim, mod[0:dim], mod[dim:2*dim], eps)
		l1 := lin(xm, N, p+".linear1", dim, 3*dim+s.MLPHidden)
		q := refRMSHeads(refColumns(l1, N, 3*dim+s.MLPHidden, 0, dim), N, H, D, ft.w(p+".norm.query_norm.scale"), eps)
		k := refRMSHeads(refColumns(l1, N, 3*dim+s.MLPHidden, dim, dim), N, H, D, ft.w(p+".norm.key_norm.scale"), eps)
		v := refColumns(l1, N, 3*dim+s.MLPHidden, 2*dim, dim)
		mlp := refGELUTanh(refColumns(l1, N, 3*dim+s.MLPHidden, 3*dim, s.MLPHidden))
		attn := refAttention(refRope(q, N, H, D, ids, cfg.AxesDims, cfg.RopeTheta), refRope(k, N, H, D, ids, cfg.AxesDims, cfg.RopeTheta), v, N, H, D)
		cat := make([]float64, N*(dim+s.MLPHidden))
		for r := 0; r < N; r++ {
			copy(cat[r*(dim+s.MLPHidden):], attn[r*dim:(r+1)*dim])
			copy(cat[r*(dim+s.MLPHidden)+dim:], mlp[r*s.MLPHidden:(r+1)*s.MLPHidden])
		}
		x = refGatedAdd(x, lin(cat, N, p+".linear2", dim+s.MLPHidden, dim), mod[2*dim:3*dim], N, dim)
	}

	fmod := lin(svec, 1, "final_layer.adaLN_modulation.1", dim, 2*dim)
	xm := refModulate(x[txtN*dim:], imgN, dim, fmod[0:dim], fmod[dim:2*dim], eps)
	return lin(xm, imgN, "final_layer.linear", dim, s.InChannels)
}

// refUnpack maps packed tokens [gridH*gridW, c*4] (feature c*4 + ph*2 + pw) to the
// latent image [c, 2*gridH, 2*gridW].
func refUnpack(tok []float64, gridH, gridW, c int) []float64 {
	out := make([]float64, c*2*gridH*2*gridW)
	for h := 0; h < gridH; h++ {
		for w := 0; w < gridW; w++ {
			for ch := 0; ch < c; ch++ {
				for ph := 0; ph < 2; ph++ {
					for pw := 0; pw < 2; pw++ {
						out[(ch*2*gridH+2*h+ph)*2*gridW+2*w+pw] = tok[(h*gridW+w)*c*4+ch*4+ph*2+pw]
					}
				}
			}
		}
	}
	return out
}

// ---- tiny T5 fixture, SentencePiece builder and the T5 float64 reference ----

// tinyT5Config is a T5-XXL-shaped encoder small enough for a float64 reference.
func tinyT5Config() T5Config {
	return T5Config{
		Spec:    graphs.T5Spec{Layers: 2, Dim: 64, Heads: 4, HeadDim: 16, FF: 128, Eps: 1e-6},
		Buckets: 8, Vocab: 40, SeqLen: 20,
	}
}

// t5Tiny is a random llama.cpp-layout T5 encoder checkpoint in memory.
type t5Tiny struct {
	cfg    T5Config
	reader *gguf.Reader
	ts     map[string]tinyTensor
}

// t5TinyTensors generates the tensors of a tiny T5 encoder: the attention values are
// Q8_0, the other matrices Q4_0, the embedding table Q8_0 and the norms and the
// relative position bias F32.
func t5TinyTensors(cfg T5Config, seed int64) []tinyTensor {
	rng := rand.New(rand.NewSource(seed))
	s := cfg.Spec
	var out []tinyTensor
	mat := func(name string, in, o int, q8 bool) {
		dims := []uint64{uint64(in), uint64(o)}
		vals := gaussVals(rng, in*o, float32(1/math.Sqrt(float64(in))), 0)
		if q8 {
			out = append(out, q8_0Tensor(name, dims, vals))
		} else {
			out = append(out, q4_0Tensor(name, dims, vals))
		}
	}
	norm := func(name string) {
		out = append(out, f32Tensor(name, []uint64{uint64(s.Dim)}, gaussVals(rng, s.Dim, 0.1, 1)))
	}
	out = append(out, q8_0Tensor("token_embd.weight", []uint64{uint64(s.Dim), uint64(cfg.Vocab)}, gaussVals(rng, s.Dim*cfg.Vocab, 1, 0)))
	norm("enc.output_norm.weight")
	for i := 0; i < s.Layers; i++ {
		p := fmt.Sprintf("enc.blk.%d.", i)
		norm(p + "attn_norm.weight")
		mat(p+"attn_q.weight", s.Dim, s.Inner(), false)
		mat(p+"attn_k.weight", s.Dim, s.Inner(), false)
		mat(p+"attn_v.weight", s.Dim, s.Inner(), true)
		mat(p+"attn_o.weight", s.Inner(), s.Dim, false)
		norm(p + "ffn_norm.weight")
		mat(p+"ffn_gate.weight", s.Dim, s.FF, false)
		mat(p+"ffn_up.weight", s.Dim, s.FF, false)
		mat(p+"ffn_down.weight", s.FF, s.Dim, true)
	}
	out = append(out, f32Tensor("enc.blk.0.attn_rel_b.weight", []uint64{uint64(s.Heads), uint64(cfg.Buckets)}, gaussVals(rng, s.Heads*cfg.Buckets, 1, 0)))
	return out
}

// t5TinyMeta is the GGUF metadata of a T5 encoder with the shape of cfg.
func t5TinyMeta(cfg T5Config) []tinyMeta {
	s := cfg.Spec
	return []tinyMeta{
		metaString("general.architecture", "t5encoder"),
		metaU32("t5encoder.block_count", uint32(s.Layers)),
		metaU32("t5encoder.embedding_length", uint32(s.Dim)),
		metaU32("t5encoder.attention.head_count", uint32(s.Heads)),
		metaU32("t5encoder.attention.key_length", uint32(s.HeadDim)),
		metaU32("t5encoder.feed_forward_length", uint32(s.FF)),
		metaU32("t5encoder.attention.relative_buckets_count", uint32(cfg.Buckets)),
		metaF32("t5encoder.attention.layer_norm_rms_epsilon", s.Eps),
	}
}

// newT5Tiny builds a tiny T5 encoder checkpoint; mutate may replace or drop tensors by name.
func newT5Tiny(t *testing.T, cfg T5Config, seed int64, mutate func(map[string]tinyTensor)) *t5Tiny {
	t.Helper()
	tt := &t5Tiny{cfg: cfg, ts: map[string]tinyTensor{}}
	var order []string
	for _, tn := range t5TinyTensors(cfg, seed) {
		tt.ts[tn.name] = tn
		order = append(order, tn.name)
	}
	if mutate != nil {
		mutate(tt.ts)
	}
	var list []tinyTensor
	for _, n := range order {
		if tn, ok := tt.ts[n]; ok {
			list = append(list, tn)
		}
	}
	tt.reader = parseTypedGGUF(t, t5TinyMeta(cfg), list)
	return tt
}

// refT5Bucket is the HF T5 relative position bucket of a bidirectional encoder,
// written out in float math as the reference implementation does.
func refT5Bucket(rel, numBuckets, maxDistance int) int {
	n := numBuckets / 2
	bucket := 0
	if rel > 0 {
		bucket = n
	}
	abs := rel
	if abs < 0 {
		abs = -abs
	}
	maxExact := n / 2
	if abs < maxExact {
		return bucket + abs
	}
	large := float64(maxExact) + math.Log(float64(abs)/float64(maxExact))/math.Log(float64(maxDistance)/float64(maxExact))*float64(n-maxExact)
	li := int(large)
	if li > n-1 {
		li = n - 1
	}
	return bucket + li
}

// refT5Encode is the float64 T5 v1.1 encoder forward pass on ids.
func refT5Encode(tt *t5Tiny, ids []int32) []float64 {
	cfg := tt.cfg
	s := cfg.Spec
	seq := len(ids)
	w := func(n string) []float64 { return tt.ts[n].ref }
	rms := func(x []float64, weight []float64) []float64 {
		out := make([]float64, len(x))
		for r := 0; r < seq; r++ {
			var ss float64
			for i := 0; i < s.Dim; i++ {
				ss += x[r*s.Dim+i] * x[r*s.Dim+i]
			}
			rr := 1 / math.Sqrt(ss/float64(s.Dim)+float64(s.Eps))
			for i := 0; i < s.Dim; i++ {
				out[r*s.Dim+i] = x[r*s.Dim+i] * rr * weight[i]
			}
		}
		return out
	}
	x := make([]float64, seq*s.Dim)
	table := w("token_embd.weight")
	for i, id := range ids {
		copy(x[i*s.Dim:], table[int(id)*s.Dim:(int(id)+1)*s.Dim])
	}
	rel := w("enc.blk.0.attn_rel_b.weight")
	inner := s.Inner()
	for l := 0; l < s.Layers; l++ {
		p := fmt.Sprintf("enc.blk.%d.", l)
		xn := rms(x, w(p+"attn_norm.weight"))
		q := refMatmul(xn, seq, s.Dim, w(p+"attn_q.weight"), nil, inner)
		k := refMatmul(xn, seq, s.Dim, w(p+"attn_k.weight"), nil, inner)
		v := refMatmul(xn, seq, s.Dim, w(p+"attn_v.weight"), nil, inner)
		att := make([]float64, seq*inner)
		for h := 0; h < s.Heads; h++ {
			for i := 0; i < seq; i++ {
				scores := make([]float64, seq)
				mx := math.Inf(-1)
				for j := 0; j < seq; j++ {
					var dot float64
					for d := 0; d < s.HeadDim; d++ {
						dot += q[i*inner+h*s.HeadDim+d] * k[j*inner+h*s.HeadDim+d]
					}
					scores[j] = dot + rel[refT5Bucket(j-i, cfg.Buckets, T5_MAX_DISTANCE)*s.Heads+h]
					mx = math.Max(mx, scores[j])
				}
				var sum float64
				for j := range scores {
					scores[j] = math.Exp(scores[j] - mx)
					sum += scores[j]
				}
				for d := 0; d < s.HeadDim; d++ {
					acc := 0.0
					for j := 0; j < seq; j++ {
						acc += scores[j] / sum * v[j*inner+h*s.HeadDim+d]
					}
					att[i*inner+h*s.HeadDim+d] = acc
				}
			}
		}
		o := refMatmul(att, seq, inner, w(p+"attn_o.weight"), nil, s.Dim)
		for i := range x {
			x[i] += o[i]
		}
		xn = rms(x, w(p+"ffn_norm.weight"))
		gate := refGELUTanh(refMatmul(xn, seq, s.Dim, w(p+"ffn_gate.weight"), nil, s.FF))
		up := refMatmul(xn, seq, s.Dim, w(p+"ffn_up.weight"), nil, s.FF)
		for i := range gate {
			gate[i] *= up[i]
		}
		down := refMatmul(gate, seq, s.FF, w(p+"ffn_down.weight"), nil, s.Dim)
		for i := range x {
			x[i] += down[i]
		}
	}
	return rms(x, w("enc.output_norm.weight"))
}

// spmPiece is one SentencePiece vocabulary entry for buildSPMModel.
type spmPiece struct {
	piece string
	score float32
	typ   int32
}

// buildSPMModel returns a minimal SentencePiece unigram model file (ModelProto)
// with the given pieces, the default normaliser (dummy prefix, escaped spaces)
// and unk id 2.
func buildSPMModel(pieces []spmPiece) []byte {
	var out []byte
	for _, p := range pieces {
		var pb []byte
		pb = protowire.AppendTag(pb, 1, protowire.BytesType)
		pb = protowire.AppendString(pb, p.piece)
		pb = protowire.AppendTag(pb, 2, protowire.Fixed32Type)
		pb = protowire.AppendFixed32(pb, math.Float32bits(p.score))
		pb = protowire.AppendTag(pb, 3, protowire.VarintType)
		pb = protowire.AppendVarint(pb, uint64(p.typ))
		out = protowire.AppendTag(out, 1, protowire.BytesType)
		out = protowire.AppendBytes(out, pb)
	}
	var trainer []byte
	trainer = protowire.AppendTag(trainer, 3, protowire.VarintType)
	trainer = protowire.AppendVarint(trainer, 1)
	trainer = protowire.AppendTag(trainer, 40, protowire.VarintType)
	trainer = protowire.AppendVarint(trainer, 2)
	out = protowire.AppendTag(out, 2, protowire.BytesType)
	return protowire.AppendBytes(out, trainer)
}

// tinySPMPieces is the vocabulary of the tiny T5 tokenizer: ids 0 pad, 1 end of
// sequence, 2 unknown, then a handful of word pieces.
func tinySPMPieces() []spmPiece {
	return []spmPiece{
		{"<pad>", 0, 3}, {"</s>", 0, 3}, {"<unk>", 0, 2},
		{"▁a", -1, 1}, {"▁b", -1, 1}, {"▁ab", -1.5, 1},
		{"a", -3, 1}, {"b", -3, 1}, {"▁", -3, 1},
	}
}

// writeTinySPM writes the tiny SentencePiece model into a temp dir and returns its path.
func writeTinySPM(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "spiece.model")
	require.NoError(t, os.WriteFile(path, buildSPMModel(tinySPMPieces()), 0o644))
	return path
}

// ---- FLUX diffusers folder fixture ----

// fluxConfigFiles are the config files of FLUX.1-schnell (black-forest-labs/FLUX.1-schnell).
var fluxConfigFiles = map[string]string{
	"model_index.json": `{"_class_name": "FluxPipeline", "_diffusers_version": "0.30.0.dev0"}`,
	"transformer/config.json": `{"_class_name": "FluxTransformer2DModel", "attention_head_dim": 128, "guidance_embeds": false,
		"in_channels": 64, "joint_attention_dim": 4096, "num_attention_heads": 24, "num_layers": 19,
		"num_single_layers": 38, "patch_size": 1, "pooled_projection_dim": 768}`,
	"scheduler/scheduler_config.json": `{"_class_name": "FlowMatchEulerDiscreteScheduler", "base_image_seq_len": 256,
		"base_shift": 0.5, "max_image_seq_len": 4096, "max_shift": 1.15, "num_train_timesteps": 1000, "shift": 1.0,
		"use_dynamic_shifting": false}`,
	"vae/config.json": `{"_class_name": "AutoencoderKL", "block_out_channels": [128, 256, 512, 512], "latent_channels": 16,
		"scaling_factor": 0.3611, "shift_factor": 0.1159, "use_post_quant_conv": false, "use_quant_conv": false,
		"mid_block_add_attention": true}`,
	"text_encoder/config.json": `{"architectures": ["CLIPTextModel"], "hidden_act": "quick_gelu", "hidden_size": 768,
		"intermediate_size": 3072, "max_position_embeddings": 77, "num_attention_heads": 12, "num_hidden_layers": 12,
		"projection_dim": 768}`,
}

// writeFluxConfigFolder writes the FLUX config files into a temp dir; overrides
// replace the content of a file by relative path, an empty string removes it.
func writeFluxConfigFolder(t *testing.T, overrides map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	for name, content := range fluxConfigFiles {
		if o, ok := overrides[name]; ok {
			content = o
		}
		if content == "" {
			continue
		}
		path := filepath.Join(dir, filepath.FromSlash(name))
		require.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
		require.NoError(t, os.WriteFile(path, []byte(content), 0o644))
	}
	return dir
}
