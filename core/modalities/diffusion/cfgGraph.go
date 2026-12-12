package diffusion

import (
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

// Classifier-free guidance as a graph region.
//
// CFG is the last step of every denoising iteration: it combines the
// conditional and unconditional predictions, optionally rescaling the result
// toward the conditional branch's standard deviation. It ran as two direct
// MathEngine dispatches, which made it the one part of the denoising loop that
// was not described by a graph — a second way to express an operation the op
// vocabulary already had (OpCFGGuidance), and therefore a second place for it
// to drift.
//
// The staging cost is two copies of the latent tensor (4x64x64 floats = 64 KB
// each at SD1.5's 512x512), against a step that streams roughly a gigabyte of
// weights: it does not register.

// cfgGraphKey includes the SCALARS, not just the shape: both are baked into the
// compiled region as constants, so a region compiled for one guidance scale
// computes the wrong thing for another. Keying only on shape would reuse it
// silently.
type cfgGraphKey struct {
	numElements    int
	scale, rescale float32
}

type compiledCFG struct {
	g                 *ggraph.Graph
	cond, uncond, out ggraph.TensorID
	numElements       int
}

// cfgGraphCache is embedded in each denoiser that applies guidance.
type cfgGraphCache struct {
	mu      sync.Mutex
	entries map[cfgGraphKey]*compiledCFG
}

func (c *cfgGraphCache) release(drv backend.GPUDriver) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for k, e := range c.entries {
		e.g.ReleasePools(drv)
		delete(c.entries, k)
	}
}

func buildCFGGraph(drv backend.GPUDriver, mod backend.Module, stream backend.Stream,
	key cfgGraphKey) (*compiledCFG, error) {
	exec := &ggraph.PlannedExecutor{Driver: drv, Module: mod}
	g := ggraph.NewGraph(exec, stream)

	var cond, uncond, out ggraph.TensorID
	prog, err := graphs.BuildProgram(g, func(bg *graphs.Builder) error {
		cond = bg.P.Pinned("cfg_cond", key.numElements)
		uncond = bg.P.Pinned("cfg_uncond", key.numElements)
		out = bg.P.Pinned("cfg_out", key.numElements)
		bg.BuildCFG(cond, uncond, out, key.numElements, key.scale, key.rescale)
		return nil
	})
	if err != nil {
		return nil, err
	}
	if err := g.Materialize(drv, gcompile.PlannedBuffers{}); err != nil {
		return nil, err
	}
	g.StartPlanned().AddProgram("cfg", prog)
	return &compiledCFG{g: g, cond: cond, uncond: uncond, out: out, numElements: key.numElements}, nil
}

// TODO: add comment
func applyCFGViaGraph(drv backend.GPUDriver, mod backend.Module, stream backend.Stream,
	cache *cfgGraphCache, dCond, dUncond, dOut backend.DevicePtr,
	numElements int, scale, rescaleFactor float32) error {
	if drv == nil || mod == nil {
		return fmt.Errorf("%w: CFG needs a driver and a loaded module", ggraph.ErrBatchUnsupported)
	}
	if dCond == nil || dUncond == nil || dOut == nil {
		return fmt.Errorf("applyCFGViaGraph: nil operand")
	}
	if rescaleFactor < 0 {
		rescaleFactor = 0
	}
	key := cfgGraphKey{numElements: numElements, scale: scale, rescale: rescaleFactor}

	cache.mu.Lock()
	if cache.entries == nil {
		cache.entries = map[cfgGraphKey]*compiledCFG{}
	}
	entry, ok := cache.entries[key]
	if !ok {
		built, err := buildCFGGraph(drv, mod, stream, key)
		if err != nil {
			cache.mu.Unlock()
			return err
		}
		cache.entries[key] = built
		entry = built
	}
	cache.mu.Unlock()

	if err := drv.CommitDeferred(stream); err != nil {
		return fmt.Errorf("applyCFGViaGraph: flush producers: %w", err)
	}
	if err := drv.SynchronizeDevice(); err != nil {
		return fmt.Errorf("applyCFGViaGraph: sync producers: %w", err)
	}
	if err := entry.g.StageDevice(drv, entry.cond, dCond, numElements); err != nil {
		return fmt.Errorf("applyCFGViaGraph: stage cond: %w", err)
	}
	if err := entry.g.StageDevice(drv, entry.uncond, dUncond, numElements); err != nil {
		return fmt.Errorf("applyCFGViaGraph: stage uncond: %w", err)
	}
	if err := entry.g.Rewind().ExecutePlanned(); err != nil {
		return err
	}
	return drv.MemcpyD2D(dOut, 0, entry.g.View(entry.out, numElements), 0, int64(numElements)*4)
}

// TODO: add comment
func graphModule(eng any) backend.Module {
	mp, ok := eng.(moduleProvider)
	if !ok {
		return nil
	}
	return mp.Module()
}

// --- dual-embedding concat (SDXL text conditioning) -------------------------

type concatGraphKey struct{ contextLen, dim1, dim2 int }

type compiledConcat struct {
	g         *ggraph.Graph
	a, b, out ggraph.TensorID
}

type concatGraphCache struct {
	mu      sync.Mutex
	entries map[concatGraphKey]*compiledConcat
}

func (c *concatGraphCache) release(drv backend.GPUDriver) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for k, e := range c.entries {
		e.g.ReleasePools(drv)
		delete(c.entries, k)
	}
}

// TODO: add comment
func concatDualEmbViaGraph(drv backend.GPUDriver, mod backend.Module, stream backend.Stream,
	cache *concatGraphCache, dA, dB, dOut backend.DevicePtr, contextLen, dim1, dim2 int) error {
	if drv == nil || mod == nil {
		return fmt.Errorf("%w: dual-embedding concat needs a driver and a loaded module", ggraph.ErrBatchUnsupported)
	}
	if dA == nil || dB == nil || dOut == nil {
		return fmt.Errorf("concatDualEmbViaGraph: nil operand")
	}
	key := concatGraphKey{contextLen, dim1, dim2}

	cache.mu.Lock()
	if cache.entries == nil {
		cache.entries = map[concatGraphKey]*compiledConcat{}
	}
	entry, ok := cache.entries[key]
	if !ok {
		exec := &ggraph.PlannedExecutor{Driver: drv, Module: mod}
		g := ggraph.NewGraph(exec, stream)
		var a, b, out ggraph.TensorID
		prog, err := graphs.BuildProgram(g, func(bg *graphs.Builder) error {
			a = bg.P.Pinned("concat_a", contextLen*dim1)
			b = bg.P.Pinned("concat_b", contextLen*dim2)
			out = bg.P.Pinned("concat_out", contextLen*(dim1+dim2))
			bg.BuildConcatDualEmb(a, b, out, contextLen, dim1, dim2)
			return nil
		})
		if err != nil {
			cache.mu.Unlock()
			return err
		}
		if err := g.Materialize(drv, gcompile.PlannedBuffers{}); err != nil {
			cache.mu.Unlock()
			return err
		}
		g.StartPlanned().AddProgram("concat_dual_emb", prog)
		entry = &compiledConcat{g: g, a: a, b: b, out: out}
		cache.entries[key] = entry
	}
	cache.mu.Unlock()

	if err := drv.CommitDeferred(stream); err != nil {
		return fmt.Errorf("concatDualEmbViaGraph: flush producers: %w", err)
	}
	if err := drv.SynchronizeDevice(); err != nil {
		return fmt.Errorf("concatDualEmbViaGraph: sync producers: %w", err)
	}
	if err := entry.g.StageDevice(drv, entry.a, dA, contextLen*dim1); err != nil {
		return fmt.Errorf("concatDualEmbViaGraph: stage a: %w", err)
	}
	if err := entry.g.StageDevice(drv, entry.b, dB, contextLen*dim2); err != nil {
		return fmt.Errorf("concatDualEmbViaGraph: stage b: %w", err)
	}
	if err := entry.g.Rewind().ExecutePlanned(); err != nil {
		return err
	}
	n := contextLen * (dim1 + dim2)
	return drv.MemcpyD2D(dOut, 0, entry.g.View(entry.out, n), 0, int64(n)*4)
}
