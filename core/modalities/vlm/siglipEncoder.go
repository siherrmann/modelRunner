package vlm

import (
	"fmt"
	"math"
	"sync"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// SigLIPBlockWeights holds GPU device pointers for a single SigLIP Transformer layer.
type SigLIPBlockWeights struct {
	LN1W backend.DevicePtr
	LN1B backend.DevicePtr
	QW   backend.DevicePtr
	QB   backend.DevicePtr
	KW   backend.DevicePtr
	KB   backend.DevicePtr
	VW   backend.DevicePtr
	VB   backend.DevicePtr
	OutW backend.DevicePtr
	OutB backend.DevicePtr
	LN2W backend.DevicePtr
	LN2B backend.DevicePtr
	FC1W backend.DevicePtr
	FC1B backend.DevicePtr
	FC2W backend.DevicePtr
	FC2B backend.DevicePtr
}

// SigLIPWeights holds all pre-resolved GPU device pointers for the SigLIP Vision Encoder.
type SigLIPWeights struct {
	PatchW  backend.DevicePtr
	PatchB  backend.DevicePtr
	PosEmbW backend.DevicePtr
	PostLNW backend.DevicePtr
	PostLNB backend.DevicePtr
	Blocks  []SigLIPBlockWeights
}

// SigLIPVisionEncoder executes 100% GPU vision feature extraction for SigLIP ViT models.
type SigLIPVisionEncoder struct {
	Driver       backend.GPUDriver
	Engine       backend.MathEngine
	Stream       backend.Stream
	BufferPool   *gkvcache.BufferPool
	Weights      SigLIPWeights
	VisionDim    int
	ImageSize    int
	PatchSize    int
	NumLayers    int
	NumHeads     int
	HeadDim      int
	Intermediate int

	// progs are the compiled vision-tower programs by image size; mu serialises the runs (the programs own their buffers).
	mu    sync.Mutex
	progs *prog.Cache[siglipKey]
}

// TODO: add comment
func NewSigLIPVisionEncoderWithProvider(driver backend.GPUDriver, engine backend.MathEngine, stream backend.Stream, pool *gkvcache.BufferPool, provider core.TensorFloat32Provider) (*SigLIPVisionEncoder, error) {
	enc := &SigLIPVisionEncoder{
		Driver:       driver,
		Engine:       engine,
		Stream:       stream,
		BufferPool:   pool,
		VisionDim:    768,
		ImageSize:    512,
		PatchSize:    16,
		NumLayers:    12,
		NumHeads:     12,
		HeadDim:      64,
		Intermediate: 3072,
		progs:        prog.NewCache[siglipKey](8),
	}

	if provider != nil && driver != nil {
		enc.loadWeights(provider)
	}

	return enc, nil
}

// TODO: add comment
func NewSigLIPVisionEncoder(driver backend.GPUDriver, engine backend.MathEngine, stream backend.Stream, pool *gkvcache.BufferPool, reader *gguf.Reader) (*SigLIPVisionEncoder, error) {
	return NewSigLIPVisionEncoderWithProvider(driver, engine, stream, pool, reader)
}

func (v *SigLIPVisionEncoder) gpuCtx() core.GPUContext {
	return core.GPUContext{
		Driver:     v.Driver,
		Stream:     v.Stream,
		BufferPool: v.BufferPool,
	}
}

func (v *SigLIPVisionEncoder) loadWeights(provider core.TensorFloat32Provider) {
	upload := func(name string) backend.DevicePtr {
		f, err := provider.GetTensorFloat32(name)
		if err != nil || len(f) == 0 {
			return nil
		}
		ptr, errAlloc := v.Driver.Alloc(int64(len(f) * 4))
		if errAlloc != nil || ptr == nil {
			return nil
		}
		_ = v.Driver.MemcpyH2D(ptr, core.Float32ToBytes(f))
		return ptr
	}

	// The projection weights are ClassMatMul tensors of the weight-format rule (core/weightFormat.go): the Q8_0 of the mmproj stays Q8_0, an f16
	// or f32 file goes to fp16. Everything else (patch embedding, position table, norms, biases) is float32.
	g := &gpuer.Gpuer{Driver: v.Driver, Engine: v.Engine}
	matmul := func(name string) backend.DevicePtr {
		p, err := core.UploadMatMulWeight(g, provider, name)
		if err != nil {
			return nil // the encoder reports the missing weight when it runs
		}
		if p == nil {
			return upload(name) // a provider without raw access (synthetic test provider): float32
		}
		return p
	}

	v.Weights.PatchW = upload("v.patch_embd.weight")
	v.Weights.PatchB = upload("v.patch_embd.bias")
	v.Weights.PosEmbW = upload("v.position_embd.weight")
	v.Weights.PostLNW = upload("v.post_ln.weight")
	v.Weights.PostLNB = upload("v.post_ln.bias")

	v.Weights.Blocks = make([]SigLIPBlockWeights, v.NumLayers)
	for l := 0; l < v.NumLayers; l++ {
		prefix := fmt.Sprintf("v.blk.%d", l)
		var bw SigLIPBlockWeights
		bw.LN1W = upload(prefix + ".ln1.weight")
		bw.LN1B = upload(prefix + ".ln1.bias")
		bw.QW = matmul(prefix + ".attn_q.weight")
		bw.QB = upload(prefix + ".attn_q.bias")
		bw.KW = matmul(prefix + ".attn_k.weight")
		bw.KB = upload(prefix + ".attn_k.bias")
		bw.VW = matmul(prefix + ".attn_v.weight")
		bw.VB = upload(prefix + ".attn_v.bias")
		bw.OutW = matmul(prefix + ".attn_out.weight")
		bw.OutB = upload(prefix + ".attn_out.bias")
		bw.LN2W = upload(prefix + ".ln2.weight")
		bw.LN2B = upload(prefix + ".ln2.bias")
		bw.FC1W = matmul(prefix + ".ffn_down.weight")
		bw.FC1B = upload(prefix + ".ffn_down.bias")
		bw.FC2W = matmul(prefix + ".ffn_up.weight")
		bw.FC2B = upload(prefix + ".ffn_up.bias")
		v.Weights.Blocks[l] = bw
	}
}

type siglipKey struct{ width, height int }

type siglipAux struct{ in, out backend.DevicePtr }

// Forward runs the vision tower on dImage (CHW float32, width x height) and returns the features [numPatches, VisionDim] in a
// buffer the caller frees. The whole tower is one compiled program per image size (patch embedding, every transformer
// block, the final norm); the image is copied into the program's input buffer and the result copied out.
func (v *SigLIPVisionEncoder) Forward(ctx core.GPUContext, dImage backend.DevicePtr, width, height int) (backend.DevicePtr, error) {
	if ctx.Driver == nil || v.Engine == nil || dImage == nil {
		return nil, fmt.Errorf("SigLIPVisionEncoder Forward invalid arguments")
	}
	ctx = withEngine(ctx, v.Engine)
	numPatches := (height / v.PatchSize) * (width / v.PatchSize)

	v.mu.Lock()
	defer v.mu.Unlock()
	if v.progs == nil {
		v.progs = prog.NewCache[siglipKey](8)
	}
	c, err := v.progs.GetOr(siglipKey{width, height}, func() (*prog.Compiled, error) { return v.build(ctx, width, height) })
	if err != nil {
		return nil, fmt.Errorf("SigLIP program: %w", err)
	}
	aux := c.Aux.(*siglipAux)
	if err := ctx.Driver.MemcpyD2D(c.Ptr(aux.in), 0, dImage, 0, int64(3*width*height)*4); err != nil {
		return nil, fmt.Errorf("SigLIP stage image: %w", err)
	}
	if err := c.Run(); err != nil {
		return nil, fmt.Errorf("SigLIP run: %w", err)
	}
	outBytes := int64(numPatches*v.VisionDim) * 4
	dOut, err := ctx.AllocBuf(outBytes)
	if err != nil || dOut == nil {
		return nil, fmt.Errorf("SigLIP alloc output failed: %w", err)
	}
	if err := ctx.Driver.MemcpyD2D(dOut, 0, c.Ptr(aux.out), 0, outBytes); err != nil {
		ctx.FreeBuf(dOut)
		return nil, fmt.Errorf("SigLIP read output: %w", err)
	}
	return dOut, nil
}

func (v *SigLIPVisionEncoder) build(ctx core.GPUContext, width, height int) (*prog.Compiled, error) {
	w := &v.Weights
	if w.PatchW == nil || w.PostLNW == nil || len(w.Blocks) < v.NumLayers {
		return nil, fmt.Errorf("SigLIP weights not loaded")
	}
	patchesY := height / v.PatchSize
	patchesX := width / v.PatchSize
	numPatches := patchesY * patchesX
	featBytes := int64(numPatches*v.VisionDim) * 4
	D, I := v.VisionDim, v.Intermediate

	p := prog.NewPlan(v.Engine, ctx.DriverContext())
	aux := &siglipAux{in: p.Input(int64(3*width*height) * 4), out: p.Input(featBytes)}

	patches := p.Scratch(featBytes)
	p.Conv2D(w.PatchW, w.PatchB, aux.in, patches, 3, D, height, width, v.PatchSize, v.PatchSize, v.PatchSize, v.PatchSize, 0, 0)
	feat := p.Scratch(featBytes)
	p.Transpose(patches, feat, []int{1, D, patchesY, patchesX}, []int{0, 2, 3, 1})
	if w.PosEmbW != nil {
		p.Add(feat, w.PosEmbW, feat, numPatches*D)
	}

	scale := float32(1.0 / math.Sqrt(float64(v.HeadDim)))
	linear := func(in, wt, bias backend.DevicePtr, outDim, inDim int) backend.DevicePtr {
		out := p.Scratch(int64(numPatches*outDim) * 4)
		p.MatMul(in, wt, out, numPatches, outDim, inDim, false, true)
		p.BiasAdd(out, bias, out, numPatches, outDim)
		return out
	}
	for l := 0; l < v.NumLayers; l++ {
		bw := w.Blocks[l]
		norm1 := p.Scratch(featBytes)
		p.LayerNorm(bw.LN1W, bw.LN1B, feat, norm1, numPatches, D, 1e-6)
		q := linear(norm1, bw.QW, bw.QB, D, D)
		k := linear(norm1, bw.KW, bw.KB, D, D)
		vv := linear(norm1, bw.VW, bw.VB, D, D)
		qp, kp, vp := p.Scratch(featBytes), p.Scratch(featBytes), p.Scratch(featBytes)
		p.Transpose(q, qp, []int{1, numPatches, v.NumHeads, v.HeadDim}, []int{0, 2, 1, 3})
		p.Transpose(k, kp, []int{1, numPatches, v.NumHeads, v.HeadDim}, []int{0, 2, 3, 1})
		p.Transpose(vv, vp, []int{1, numPatches, v.NumHeads, v.HeadDim}, []int{0, 2, 1, 3})
		attn := p.Scratch(featBytes)
		p.AttentionWithScores(qp, kp, vp, attn, 1, numPatches, numPatches, v.NumHeads, v.HeadDim, scale)
		flat := p.Scratch(featBytes)
		p.Transpose(attn, flat, []int{1, v.NumHeads, numPatches, v.HeadDim}, []int{0, 2, 1, 3})
		proj := linear(flat, bw.OutW, bw.OutB, D, D)
		p.Add(feat, proj, feat, numPatches*D)

		norm2 := p.Scratch(featBytes)
		p.LayerNorm(bw.LN2W, bw.LN2B, feat, norm2, numPatches, D, 1e-6)
		fc1 := linear(norm2, bw.FC1W, bw.FC1B, I, D)
		p.GELUTanh(fc1, fc1, numPatches*I)
		fc2 := linear(fc1, bw.FC2W, bw.FC2B, D, I)
		p.Add(feat, fc2, feat, numPatches*D)
	}
	p.LayerNorm(w.PostLNW, w.PostLNB, feat, aux.out, numPatches, D, 1e-6)

	c, err := p.Build()
	if err != nil {
		return nil, err
	}
	c.Aux = aux
	return c, nil
}

// Close releases the compiled programs and every weight the encoder uploaded (core.FreeWeight unwraps the rule's FormattedWeight). A second
// Close, or a Close of a nil encoder, does nothing; the encoder is unusable afterwards.
func (v *SigLIPVisionEncoder) Close() {
	if v == nil {
		return
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	v.progs.Release()
	free := func(ps ...backend.DevicePtr) {
		for _, p := range ps {
			core.FreeWeight(v.Driver, p)
		}
	}
	w := &v.Weights
	free(w.PatchW, w.PatchB, w.PosEmbW, w.PostLNW, w.PostLNB)
	for _, b := range w.Blocks {
		free(b.LN1W, b.LN1B, b.QW, b.QB, b.KW, b.KB, b.VW, b.VB, b.OutW, b.OutB, b.LN2W, b.LN2B, b.FC1W, b.FC1B, b.FC2W, b.FC2B)
	}
	*w = SigLIPWeights{}
}
