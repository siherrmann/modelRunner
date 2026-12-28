package vlm

import (
	"fmt"
	"math"
	"sync"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// Gemma4VisionEncoder runs a real, GPU-dispatched forward pass of Google
// Gemma 4's vision tower (see gemma4VisionWeights.go's package doc comment
// for how every dimension/formula was confirmed against the real
// checkpoint and the real transformers source).
type Gemma4VisionEncoder struct {
	Driver  backend.GPUDriver
	Engine  backend.MathEngine
	Stream  backend.Stream
	Weights *Gemma4VisionWeights

	HiddenDim             int
	NumLayers             int
	NumHeads              int
	HeadDim               int
	IntermediateSize      int
	PatchSize             int
	PoolingKernelSize     int
	RMSNormEps            float32
	RopeTheta             float32
	LLMHiddenDim          int
	PositionEmbeddingSize int
	MaxSoftTokens         int

	onesHidden backend.DevicePtr // [HiddenDim] all-ones, for with_scale=False RMSNorms (v_norm's own head-dim variant is allocated separately)
	onesHead   backend.DevicePtr // [HeadDim] all-ones

	// weightMgr backs every core.GPUContext this encoder builds (see
	// gpuCtx): graph/ops.MathEngine(ctx) resolves the dispatch engine
	// from ctx.Weights, not from a Driver/Engine pair on the context
	// directly -- a bare core.GPUContext{Driver, Stream} with no Weights
	// set makes every GPUMatMul call in this file silently no-op (the
	// established "eng == nil -> return nil" convention every Eager*
	// wrapper in gpuer/core/engine follows), not error. Found by a smoke test
	// against the real checkpoint returning an all-zero projected
	// embedding with no error at all -- exactly the same class of bug as
	// this session's earlier AudioModelRunner.Gpuer-not-wired fix.
	weightMgr *core.WeightManager

	// compiled programs (by patch grid + position layout, by token count); mu serialises the runs.
	mu        sync.Mutex
	progs     *prog.Cache[g4vKey]
	projProgs *prog.Cache[g4pKey]
}

// TODO: add comment
func NewGemma4VisionEncoder(drv backend.GPUDriver, eng backend.MathEngine, stream backend.Stream, provider core.TensorFloat32Provider, spec *VisionEncoderSpec) (*Gemma4VisionEncoder, error) {
	w, err := loadGemma4VisionWeights(drv, eng, provider, spec.NumLayers)
	if err != nil {
		return nil, err
	}

	onesHidden, err := backend.AllocSlice(drv, onesFloat32(spec.HiddenDim))
	if err != nil {
		w.Close(drv)
		return nil, fmt.Errorf("gemma4 vision: alloc onesHidden failed: %w", err)
	}
	onesHead, err := backend.AllocSlice(drv, onesFloat32(spec.HeadDim))
	if err != nil {
		w.Close(drv)
		_ = drv.Free(onesHidden)
		return nil, fmt.Errorf("gemma4 vision: alloc onesHead failed: %w", err)
	}

	weightMgr := core.NewWeightManagerWithProvider(&core.BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: drv, Engine: eng}}, nil, nil)

	return &Gemma4VisionEncoder{
		Driver: drv, Engine: eng, Stream: stream, Weights: w,
		HiddenDim: spec.HiddenDim, NumLayers: spec.NumLayers, NumHeads: spec.NumHeads,
		HeadDim: spec.HeadDim, IntermediateSize: spec.IntermediateSize, PatchSize: spec.PatchSize,
		PoolingKernelSize: spec.PoolingKernelSize, RMSNormEps: spec.RMSNormEps, RopeTheta: spec.RopeTheta,
		LLMHiddenDim: spec.LLMHiddenDim, PositionEmbeddingSize: spec.PositionEmbeddingSize,
		MaxSoftTokens: spec.MaxSoftTokens,
		onesHidden:    onesHidden, onesHead: onesHead,
		weightMgr: weightMgr,
	}, nil
}

// VisionEncoderSpec is the small subset of model.VisionSpec's fields
// Gemma4VisionEncoder needs, decoupled from the model package so this file
// doesn't need to import it just to read seven ints.
type VisionEncoderSpec struct {
	HiddenDim, NumLayers, NumHeads, HeadDim, IntermediateSize, PatchSize, PoolingKernelSize int
	RMSNormEps, RopeTheta                                                                   float32
	LLMHiddenDim, PositionEmbeddingSize, MaxSoftTokens                                      int
}

func onesFloat32(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = 1.0
	}
	return out
}

func (v *Gemma4VisionEncoder) Close() {
	if v == nil {
		return
	}
	v.progs.Release()
	v.projProgs.Release()
	v.Weights.Close(v.Driver)
	core.FreeWeight(v.Driver, v.onesHidden)
	core.FreeWeight(v.Driver, v.onesHead)
	v.onesHidden, v.onesHead = nil, nil
}

func (v *Gemma4VisionEncoder) gpuCtx(stream backend.Stream) core.GPUContext {
	return core.GPUContext{Driver: v.Driver, Stream: stream, Weights: v.weightMgr}
}

// The vision tower is a compiled program (gpuer/backend/program.go) per patch grid and position layout: patch embedding,
// every encoder layer, the spatial pooling and the scale are recorded once and replayed. The pixels are the only per-call
// input; the position ids and the pooling pattern depend on the (xPos, yPos) layout, which is part of the program key.

type g4vKey struct {
	gridH, gridW int
	layout       string // xPos|yPos bytes
}

type g4vAux struct{ pixels, out backend.DevicePtr }

func positionLayoutKey(xPos, yPos []int32) string {
	return string(i32Bytes(xPos)) + string(i32Bytes(yPos))
}

// TODO: add comment
func (v *Gemma4VisionEncoder) EncodeRaw(ctx core.GPUContext, patches []float32, xPos, yPos []int32, gridH, gridW int) (backend.DevicePtr, int, error) {
	if v.Engine == nil || v.Driver == nil {
		return nil, 0, fmt.Errorf("Gemma4VisionEncoder: no GPU driver/engine")
	}
	numPatches := gridH * gridW
	patchDim := 3 * v.PatchSize * v.PatchSize
	if len(patches) != numPatches*patchDim {
		return nil, 0, fmt.Errorf("Gemma4VisionEncoder: patches length %d != numPatches*patchDim (%d*%d)", len(patches), numPatches, patchDim)
	}
	if len(xPos) != numPatches || len(yPos) != numPatches {
		return nil, 0, fmt.Errorf("Gemma4VisionEncoder: position length %d/%d != numPatches %d", len(xPos), len(yPos), numPatches)
	}
	if v.Weights.StdBias != nil && v.Weights.StdScale != nil {
		return nil, 0, fmt.Errorf("gemma4 vision: this checkpoint's standardize=true post-pooling affine step is not implemented")
	}
	outputLen := numPatches / (v.PoolingKernelSize * v.PoolingKernelSize)

	v.mu.Lock()
	defer v.mu.Unlock()
	if v.progs == nil {
		v.progs = prog.NewCache[g4vKey](8)
	}
	c, err := v.progs.GetOr(g4vKey{gridH, gridW, positionLayoutKey(xPos, yPos)}, func() (*prog.Compiled, error) {
		return v.buildEncode(ctx, xPos, yPos, gridH, gridW)
	})
	if err != nil {
		return nil, 0, fmt.Errorf("gemma4 vision program: %w", err)
	}
	aux := c.Aux.(*g4vAux)
	if err := v.Driver.MemcpyH2D(c.Ptr(aux.pixels), core.Float32ToBytes(patches)); err != nil {
		return nil, 0, fmt.Errorf("gemma4 vision: upload pixels failed: %w", err)
	}
	if err := c.Run(); err != nil {
		return nil, 0, fmt.Errorf("gemma4 vision run: %w", err)
	}
	outBytes := int64(outputLen*v.HiddenDim) * 4
	dPooled, err := v.Driver.Alloc(outBytes)
	if err != nil {
		return nil, 0, fmt.Errorf("gemma4 vision: alloc output failed: %w", err)
	}
	if err := v.Driver.MemcpyD2D(dPooled, 0, c.Ptr(aux.out), 0, outBytes); err != nil {
		_ = v.Driver.Free(dPooled)
		return nil, 0, err
	}
	return dPooled, outputLen, nil
}

func (v *Gemma4VisionEncoder) buildEncode(ctx core.GPUContext, xPos, yPos []int32, gridH, gridW int) (*prog.Compiled, error) {
	numPatches := gridH * gridW
	patchDim := 3 * v.PatchSize * v.PatchSize
	outputLen := numPatches / (v.PoolingKernelSize * v.PoolingKernelSize)
	p := prog.NewPlan(v.Engine, ctx.DriverContext())
	aux := &g4vAux{pixels: p.Input(int64(numPatches*patchDim) * 4), out: p.Input(int64(outputLen*v.HiddenDim) * 4)}
	dXPos, dYPos := p.Input(int64(numPatches)*4), p.Input(int64(numPatches)*4)

	// pixels: 2*(p-0.5) on the device (a bias of -0.5 per column, then scale 2)
	half := make([]float32, patchDim)
	for i := range half {
		half[i] = -0.5
	}
	dHalf, err := backend.AllocSlice(v.Driver, half)
	if err != nil {
		return nil, fmt.Errorf("gemma4 vision: upload pixel offset failed: %w", err)
	}
	p.Own(dHalf)
	pixels := p.Scratch(int64(numPatches*patchDim) * 4)
	p.BiasAdd(aux.pixels, dHalf, pixels, numPatches, patchDim)
	p.Scale(pixels, pixels, numPatches*patchDim, 2)

	hidden := v.recPatchEmbed(p, pixels, dXPos, dYPos, numPatches)
	for i := range v.Weights.Layers {
		hidden = v.recEncoderLayer(p, hidden, &v.Weights.Layers[i], dXPos, dYPos, numPatches)
	}
	pooled := v.recSpatialPool(p, hidden, xPos, yPos, gridH, gridW, outputLen)
	rootHidden := float32(math.Sqrt(float64(v.HiddenDim)))
	p.Scale(pooled, aux.out, outputLen*v.HiddenDim, rootHidden)

	c, err := p.Build()
	if err != nil {
		return nil, err
	}
	if err := v.Driver.MemcpyH2D(c.Ptr(dXPos), i32Bytes(xPos)); err != nil {
		c.Release()
		return nil, err
	}
	if err := v.Driver.MemcpyH2D(c.Ptr(dYPos), i32Bytes(yPos)); err != nil {
		c.Release()
		return nil, err
	}
	c.Aux = aux
	return c, nil
}

func i32Bytes(s []int32) []byte {
	b := make([]byte, len(s)*4)
	for i, x := range s {
		u := intconv.Wrap[uint32](x)
		b[i*4], b[i*4+1], b[i*4+2], b[i*4+3] = intconv.Wrap[byte](u), intconv.Wrap[byte](u>>8), intconv.Wrap[byte](u>>16), byte(u>>24)
	}
	return b
}

type g4pKey struct{ numTokens int }

type g4pAux struct{ in, out backend.DevicePtr }

// TODO: add comment
func (v *Gemma4VisionEncoder) Project(ctx core.GPUContext, dRaw backend.DevicePtr, numTokens int) (backend.DevicePtr, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.projProgs == nil {
		v.projProgs = prog.NewCache[g4pKey](8)
	}
	c, err := v.projProgs.GetOr(g4pKey{numTokens}, func() (*prog.Compiled, error) {
		p := prog.NewPlan(v.Engine, ctx.DriverContext())
		aux := &g4pAux{in: p.Input(int64(numTokens*v.HiddenDim) * 4), out: p.Input(int64(numTokens*v.LLMHiddenDim) * 4)}
		normed := p.Scratch(int64(numTokens*v.HiddenDim) * 4)
		p.RMSNorm(aux.in, v.onesHidden, normed, numTokens, v.HiddenDim, v.RMSNormEps)
		p.MatMul(normed, v.Weights.EmbeddingProjectionW, aux.out, numTokens, v.LLMHiddenDim, v.HiddenDim, false, true)
		c, err := p.Build()
		if err != nil {
			return nil, err
		}
		c.Aux = aux
		return c, nil
	})
	if err != nil {
		_ = v.Driver.Free(dRaw)
		return nil, fmt.Errorf("gemma4 vision: projection program: %w", err)
	}
	aux := c.Aux.(*g4pAux)
	err = v.Driver.MemcpyD2D(c.Ptr(aux.in), 0, dRaw, 0, int64(numTokens*v.HiddenDim)*4)
	_ = v.Driver.Free(dRaw)
	if err != nil {
		return nil, fmt.Errorf("gemma4 vision: embedding projection failed: %w", err)
	}
	if err := c.Run(); err != nil {
		return nil, fmt.Errorf("gemma4 vision: embedding projection failed: %w", err)
	}
	outBytes := int64(numTokens*v.LLMHiddenDim) * 4
	dProjected, err := v.Driver.Alloc(outBytes)
	if err != nil {
		return nil, err
	}
	if err := v.Driver.MemcpyD2D(dProjected, 0, c.Ptr(aux.out), 0, outBytes); err != nil {
		_ = v.Driver.Free(dProjected)
		return nil, err
	}
	return dProjected, nil
}

// TODO: add comment
func (v *Gemma4VisionEncoder) Forward(ctx core.GPUContext, patches []float32, xPos, yPos []int32, gridH, gridW int) (backend.DevicePtr, int, error) {
	dRaw, outputLen, err := v.EncodeRaw(ctx, patches, xPos, yPos, gridH, gridW)
	if err != nil {
		return nil, 0, err
	}
	dProjected, err := v.Project(ctx, dRaw, outputLen)
	if err != nil {
		return nil, 0, err
	}
	return dProjected, outputLen, nil
}

// recPatchEmbed records the patch input projection plus the factorised x / y position embeddings.
func (v *Gemma4VisionEncoder) recPatchEmbed(p *prog.Plan, pixels, dXPos, dYPos backend.DevicePtr, numPatches int) backend.DevicePtr {
	patchDim := 3 * v.PatchSize * v.PatchSize
	hiddenBytes := int64(numPatches*v.HiddenDim) * 4
	dHidden := p.Scratch(hiddenBytes)
	p.MatMul(pixels, v.Weights.PatchInputProjW, dHidden, numPatches, v.HiddenDim, patchDim, false, true)

	tableStride := int64(v.PositionEmbeddingSize*v.HiddenDim) * 4
	xTable := v.Weights.PatchPositionTable.Offset(0, tableStride)
	yTable := v.Weights.PatchPositionTable.Offset(tableStride, tableStride)
	dXEmb, dYEmb := p.Scratch(hiddenBytes), p.Scratch(hiddenBytes)
	p.Call("BatchEmbeddingLookup", xTable, dXEmb, dXPos, numPatches, v.HiddenDim, backend.QUANT_FP_32, float32(1.0))
	p.Call("BatchEmbeddingLookup", yTable, dYEmb, dYPos, numPatches, v.HiddenDim, backend.QUANT_FP_32, float32(1.0))
	p.Add(dHidden, dXEmb, dHidden, numPatches*v.HiddenDim)
	p.Add(dHidden, dYEmb, dHidden, numPatches*v.HiddenDim)
	return dHidden
}

// recPermute records a head permutation of [seqLen, heads, headDim].
func (v *Gemma4VisionEncoder) recPermute(p *prog.Plan, src backend.DevicePtr, seqLen int, perm []int) backend.DevicePtr {
	dst := p.Scratch(int64(seqLen*v.NumHeads*v.HeadDim) * 4)
	p.Transpose(src, dst, []int{seqLen, v.NumHeads, v.HeadDim}, perm)
	return dst
}

// recClippedMatMul records Gemma4ClippableLinear: clamp the input, matmul, clamp the output.
func (v *Gemma4VisionEncoder) recClippedMatMul(p *prog.Plan, dIn, w backend.DevicePtr, m, n, k int, clip Gemma4ClipBounds) backend.DevicePtr {
	clamped := p.Scratch(int64(m*k) * 4)
	p.Clamp(dIn, clamped, m*k, clip.InMin, clip.InMax)
	out := p.Scratch(int64(m*n) * 4)
	p.MatMul(clamped, w, out, m, n, k, false, true)
	p.Clamp(out, out, m*n, clip.OutMin, clip.OutMax)
	return out
}

// recEncoderLayer records one ViT block (sandwich norms, per-head QK norm, axial RoPE, attention, gated MLP).
func (v *Gemma4VisionEncoder) recEncoderLayer(p *prog.Plan, dIn backend.DevicePtr, l *Gemma4VisionEncoderLayer, dXPos, dYPos backend.DevicePtr, numPatches int) backend.DevicePtr {
	hidden := v.HiddenDim
	bytes := int64(numPatches*hidden) * 4

	dNormed := p.Scratch(bytes)
	p.RMSNorm(dIn, l.InputNormW, dNormed, numPatches, hidden, v.RMSNormEps)
	dQ := v.recClippedMatMul(p, dNormed, l.Wq, numPatches, hidden, hidden, l.QClip)
	dK := v.recClippedMatMul(p, dNormed, l.Wk, numPatches, hidden, hidden, l.KClip)
	dV := v.recClippedMatMul(p, dNormed, l.Wv, numPatches, hidden, hidden, l.VClip)

	p.RMSNorm(dQ, l.QNormW, dQ, numPatches*v.NumHeads, v.HeadDim, v.RMSNormEps)
	p.RMSNorm(dK, l.KNormW, dK, numPatches*v.NumHeads, v.HeadDim, v.RMSNormEps)
	p.RMSNorm(dV, v.onesHead, dV, numPatches*v.NumHeads, v.HeadDim, v.RMSNormEps)
	p.Call("Gemma4VisionRoPE", dQ, dK, dXPos, dYPos, numPatches, v.NumHeads, v.HeadDim, v.RopeTheta)

	dQp := v.recPermute(p, dQ, numPatches, []int{1, 0, 2})
	dKp := v.recPermute(p, dK, numPatches, []int{1, 2, 0})
	dVp := v.recPermute(p, dV, numPatches, []int{1, 0, 2})
	dAttnHM := p.Scratch(bytes)
	p.AttentionWithScores(dQp, dKp, dVp, dAttnHM, 1, numPatches, numPatches, v.NumHeads, v.HeadDim, 1.0)
	dAttnOut := p.Scratch(bytes)
	p.Transpose(dAttnHM, dAttnOut, []int{v.NumHeads, numPatches, v.HeadDim}, []int{1, 0, 2})

	dAttnProj := v.recClippedMatMul(p, dAttnOut, l.Wo, numPatches, hidden, hidden, l.OClip)
	p.RMSNorm(dAttnProj, l.PostAttnNormW, dAttnProj, numPatches, hidden, v.RMSNormEps)
	dRes1 := p.Scratch(bytes)
	p.Add(dIn, dAttnProj, dRes1, numPatches*hidden)

	dFFNorm := p.Scratch(bytes)
	p.RMSNorm(dRes1, l.PreFeedForwardNormW, dFFNorm, numPatches, hidden, v.RMSNormEps)
	dGate := v.recClippedMatMul(p, dFFNorm, l.GateProjW, numPatches, v.IntermediateSize, hidden, l.GateClip)
	dUp := v.recClippedMatMul(p, dFFNorm, l.UpProjW, numPatches, v.IntermediateSize, hidden, l.UpClip)
	p.GELUTanh(dGate, dGate, numPatches*v.IntermediateSize)
	p.Mul(dGate, dUp, dGate, numPatches*v.IntermediateSize)
	dDown := v.recClippedMatMul(p, dGate, l.DownProjW, numPatches, hidden, v.IntermediateSize, l.DownClip)
	p.RMSNorm(dDown, l.PostFeedForwardNormW, dDown, numPatches, hidden, v.RMSNormEps)

	dOut := p.Scratch(bytes)
	p.Add(dRes1, dDown, dOut, numPatches*hidden)
	return dOut
}

// recSpatialPool records the k x k average pooling: every patch row is accumulated into its pooled cell (the first patch of a
// cell is copied), then the sum is divided by k*k.
func (v *Gemma4VisionEncoder) recSpatialPool(p *prog.Plan, dHidden backend.DevicePtr, xPos, yPos []int32, gridH, gridW, outputLen int) backend.DevicePtr {
	hidden := v.HiddenDim
	k := v.PoolingKernelSize
	redGridW := gridW / k
	rowBytes := int64(hidden) * 4
	dPooled := p.Scratch(int64(outputLen*hidden) * 4)
	seen := make([]bool, outputLen)
	for i := 0; i < gridH*gridW; i++ {
		x, y := int(xPos[i]), int(yPos[i])
		outIdx := (y/k)*redGridW + x/k
		srcRow := dHidden.Offset(int64(i)*rowBytes, rowBytes)
		dstRow := dPooled.Offset(int64(outIdx)*rowBytes, rowBytes)
		if !seen[outIdx] {
			seen[outIdx] = true
			p.Copy(srcRow, dstRow, rowBytes)
			continue
		}
		p.Add(dstRow, srcRow, dstRow, hidden)
	}
	invK2 := float32(1.0) / float32(k*k)
	out := p.Scratch(int64(outputLen*hidden) * 4)
	p.Scale(dPooled, out, outputLen*hidden, invK2)
	return out
}
