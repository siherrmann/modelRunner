package vlm

import (
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// ProjectorWeights holds pre-resolved GPU weights for the multimodal projector.
type ProjectorWeights struct {
	FCWeight backend.DevicePtr
	FCBias   backend.DevicePtr
}

// Idefics3MultimodalProjector executes 100% GPU spatial patch merging and linear projection for Idefics3/SmolVLM.
type Idefics3MultimodalProjector struct {
	Driver      backend.GPUDriver
	Engine      backend.MathEngine
	Stream      backend.Stream
	BufferPool  *gkvcache.BufferPool
	Weights     ProjectorWeights
	ScaleFactor int // 4 for 4x4 spatial merge -> 12288 dim
	InDim       int // 768
	OutDim      int // 576

	// progs are the compiled projector programs by patch grid; mu serialises the runs.
	mu    sync.Mutex
	progs *prog.Cache[[2]int]
}

// TODO: add comment
func NewIdefics3ProjectorWithProvider(driver backend.GPUDriver, engine backend.MathEngine, stream backend.Stream, pool *gkvcache.BufferPool, provider core.TensorFloat32Provider) (*Idefics3MultimodalProjector, error) {
	p := &Idefics3MultimodalProjector{
		Driver:      driver,
		Engine:      engine,
		Stream:      stream,
		BufferPool:  pool,
		ScaleFactor: 4,
		InDim:       768,
		OutDim:      576,
	}

	if provider != nil && driver != nil {
		p.loadWeights(provider)
	}

	return p, nil
}

// TODO: add comment
func NewIdefics3Projector(driver backend.GPUDriver, engine backend.MathEngine, stream backend.Stream, pool *gkvcache.BufferPool, reader *gguf.Reader) (*Idefics3MultimodalProjector, error) {
	return NewIdefics3ProjectorWithProvider(driver, engine, stream, pool, reader)
}

func (p *Idefics3MultimodalProjector) loadWeights(provider core.TensorFloat32Provider) {
	upload := func(name string) backend.DevicePtr {
		f, err := provider.GetTensorFloat32(name)
		if err != nil || len(f) == 0 {
			return nil
		}
		ptr, errAlloc := p.Driver.Alloc(int64(len(f) * 4))
		if errAlloc != nil || ptr == nil {
			return nil
		}
		_ = p.Driver.MemcpyH2D(ptr, core.Float32ToBytes(f))
		return ptr
	}

	p.Weights.FCWeight = upload("mm.model.fc.weight")
	if p.Weights.FCWeight == nil {
		p.Weights.FCWeight = upload("mm.core.fc.weight")
	}
	if p.Weights.FCWeight == nil {
		p.Weights.FCWeight = upload("mm.0.weight")
	}

	p.Weights.FCBias = upload("mm.model.fc.bias")
	if p.Weights.FCBias == nil {
		p.Weights.FCBias = upload("mm.core.fc.bias")
	}
	if p.Weights.FCBias == nil {
		p.Weights.FCBias = upload("mm.0.bias")
	}
}

type projectorAux struct{ in, out backend.DevicePtr }

// Forward merges the patch grid into ScaleFactor x ScaleFactor groups and projects each group to the LLM width. Spatial merge,
// matmul and bias are one compiled program per grid size; the result is copied into a buffer the caller frees.
func (p *Idefics3MultimodalProjector) Forward(ctx core.GPUContext, dFeatures backend.DevicePtr, gridH, gridW int) (backend.DevicePtr, error) {
	if ctx.Driver == nil || p.Engine == nil || dFeatures == nil || p.Weights.FCWeight == nil {
		return nil, fmt.Errorf("Idefics3Projector Forward invalid arguments")
	}
	ctx = withEngine(ctx, p.Engine)
	numTokens := (gridH / p.ScaleFactor) * (gridW / p.ScaleFactor)

	p.mu.Lock()
	defer p.mu.Unlock()
	if p.progs == nil {
		p.progs = prog.NewCache[[2]int](8)
	}
	c, err := p.progs.GetOr([2]int{gridH, gridW}, func() (*prog.Compiled, error) { return p.build(ctx, gridH, gridW) })
	if err != nil {
		return nil, fmt.Errorf("Idefics3Projector program: %w", err)
	}
	aux := c.Aux.(*projectorAux)
	if err := ctx.Driver.MemcpyD2D(c.Ptr(aux.in), 0, dFeatures, 0, int64(gridH*gridW*p.InDim)*4); err != nil {
		return nil, fmt.Errorf("Idefics3Projector stage features: %w", err)
	}
	if err := c.Run(); err != nil {
		return nil, fmt.Errorf("Idefics3Projector run: %w", err)
	}
	outBytes := int64(numTokens*p.OutDim) * 4
	dOut, errAlloc := ctx.AllocBuf(outBytes)
	if errAlloc != nil || dOut == nil {
		return nil, fmt.Errorf("Idefics3Projector alloc output failed: %w", errAlloc)
	}
	if err := ctx.Driver.MemcpyD2D(dOut, 0, c.Ptr(aux.out), 0, outBytes); err != nil {
		ctx.FreeBuf(dOut)
		return nil, fmt.Errorf("Idefics3Projector read output: %w", err)
	}
	return dOut, nil
}

func (p *Idefics3MultimodalProjector) build(ctx core.GPUContext, gridH, gridW int) (*prog.Compiled, error) {
	numTokens := (gridH / p.ScaleFactor) * (gridW / p.ScaleFactor)
	mergedDim := p.ScaleFactor * p.ScaleFactor * p.InDim
	pl := prog.NewPlan(p.Engine, ctx.DriverContext())
	aux := &projectorAux{in: pl.Input(int64(gridH*gridW*p.InDim) * 4), out: pl.Input(int64(numTokens*p.OutDim) * 4)}
	merged := pl.Scratch(int64(numTokens*mergedDim) * 4)
	pl.Call("Idefics3Merge", aux.in, merged, gridH, gridW, p.ScaleFactor, p.InDim)
	pl.MatMul(merged, p.Weights.FCWeight, aux.out, numTokens, p.OutDim, mergedDim, false, true)
	pl.BiasAdd(aux.out, p.Weights.FCBias, aux.out, numTokens, p.OutDim)
	c, err := pl.Build()
	if err != nil {
		return nil, err
	}
	c.Aux = aux
	return c, nil
}

// Close releases the compiled programs and the projection weights; a second Close does nothing.
func (p *Idefics3MultimodalProjector) Close() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.progs.Release()
	core.FreeWeight(p.Driver, p.Weights.FCWeight)
	core.FreeWeight(p.Driver, p.Weights.FCBias)
	p.Weights = ProjectorWeights{}
}
