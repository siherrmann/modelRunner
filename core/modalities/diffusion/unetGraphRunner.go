package diffusion

import (
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

const (
	UNET_GRAPH_SEQ_LEN_KV = 77 // TODO: add info
)

// ICB execution of the U-Net, on the shared graph runtime.
//
// The host-driven form walked the block structs and issued every dispatch
// itself, allocating and freeing scratch as it went — thousands of driver calls
// per denoising step. Here the same computation is built once as a graph
// region, compiled to an indirect command buffer, and replayed for every step:
// the host only stages the three inputs and reads the result back.
//
// A program is specific to a latent resolution, so one graph is cached per
// (latentChannels, h, w, customTemb). The denoising loop runs at a fixed
// resolution, so the cache is populated once per generation and hit on every
// subsequent step — including both CFG branches.

// unetGraphKey identifies a compiled program.
type unetGraphKey struct {
	latentChannels, h, w, seqLenKV int
	// customTemb selects the variant that takes an already-projected
	// conditioning vector instead of computing it from the sinusoid.
	customTemb bool
	// addCond selects the SDXL variant that also takes the added conditioning vector
	// (pooled text embedding + time ids) and adds its add_embedding to the time embedding.
	addCond bool
	// ctrl, ctrlScale and hintH/hintW select the variant that also runs a
	// ControlNet: the scale is baked into the program, the hint is a staged input.
	ctrl         *ControlNetRunner
	ctrlScale    float32
	hintH, hintW int
}

type compiledUNetGraph struct {
	g                          *ggraph.Graph
	latents, sinusoid, context ggraph.TensorID
	addCond                    ggraph.TensorID
	hint                       ggraph.TensorID
	out                        ggraph.TensorID
	outFloats                  int
}

// unetGraphCache is held per runner.
type unetGraphCache struct {
	mu      sync.Mutex
	entries map[unetGraphKey]*compiledUNetGraph
}

func (c *unetGraphCache) release(drv backend.GPUDriver) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for k, e := range c.entries {
		e.g.ReleasePools(drv)
		delete(c.entries, k)
	}
}

type moduleProvider interface{ Module() backend.Module }

// TODO: add comment
func (u *UNetDenoisingRunner) buildCompiledUNet(key unetGraphKey) (*compiledUNetGraph, error) {
	r := u.initPreResolved()
	if r == nil {
		return nil, fmt.Errorf("unet graph: weights not resolved")
	}
	mp, ok := u.Engine.(moduleProvider)
	if !ok {
		return nil, fmt.Errorf("unet graph: math engine does not expose Module()")
	}

	const baseChannels = 320
	contextDim := u.graphContextDim()

	exec := &ggraph.PlannedExecutor{Driver: u.Driver, Module: mp.Module()}
	g := ggraph.NewGraph(exec, u.gpuCtx().DriverContext().Stream)

	var cw *graphs.ControlNetWeights
	if key.ctrl != nil {
		if key.customTemb {
			return nil, fmt.Errorf("unet graph: ControlNet cannot be combined with a custom time embedding")
		}
		var cerr error
		if cw, cerr = key.ctrl.Resolve(); cerr != nil {
			return nil, cerr
		}
	}

	var latents, sinusoid, context, hint, out ggraph.TensorID
	addCond := ggraph.INVALID_TENSOR
	prog, err := graphs.BuildProgram(g, func(bg *graphs.Builder) error {
		latents = bg.P.Pinned("latents", key.latentChannels*key.h*key.w)
		tembDirect := ggraph.INVALID_TENSOR
		if key.customTemb {
			sinusoid = bg.P.Pinned("temb", baseChannels*4)
			tembDirect = sinusoid
		} else {
			sinusoid = bg.P.Pinned("sinusoid", baseChannels)
		}
		context = bg.P.Pinned("context", key.seqLenKV*contextDim)
		if key.addCond {
			if r.AddEmbedIn <= 0 {
				return fmt.Errorf("unet graph: added conditioning requested but the U-Net has no add_embedding (set Config.AddEmbedIn)")
			}
			addCond = bg.P.Pinned("addcond", r.AddEmbedIn)
		}
		var res *graphs.ControlResiduals
		if cw != nil {
			hint = bg.P.Pinned("hint", 3*key.hintH*key.hintW)
			cr, cerr := bg.BuildControlNet(cw, latents, sinusoid, context, hint,
				key.latentChannels, key.h, key.w, key.hintH, key.hintW, key.seqLenKV, key.ctrlScale)
			if cerr != nil {
				return cerr
			}
			res = cr
		}
		o, berr := bg.BuildUNetConditioned(r, res, latents, sinusoid, context, tembDirect, addCond,
			key.latentChannels, key.h, key.w, key.seqLenKV)
		out = o
		return berr
	})
	if err != nil {
		return nil, err
	}
	if err := g.Materialize(u.Driver, gcompile.PlannedBuffers{}); err != nil {
		return nil, err
	}
	g.StartPlanned().AddProgram("unet", prog)

	return &compiledUNetGraph{
		g: g, latents: latents, sinusoid: sinusoid, context: context, addCond: addCond, hint: hint, out: out,
		outFloats: key.latentChannels * key.h * key.w,
	}, nil
}

// TODO: add comment
func (u *UNetDenoisingRunner) graphContextDim() int {
	r := u.initPreResolved()
	if r != nil {
		for i := range r.InputSTBlocks {
			if d := r.InputSTBlocks[i].ContextDim; d > 0 {
				return d
			}
		}
		if d := r.MidSTBlock1.ContextDim; d > 0 {
			return d
		}
	}
	return u.contextDim()
}

// unetGraphSeqLenKV mirrors the constant SpatialTransformerBlock.Forward
// hardcodes for the text context length.

// TODO: add comment
func (u *UNetDenoisingRunner) PredictNoiseDevICB(dLatents backend.DevicePtr, timestepFloat float64,
	dTextEmbeddings, dCustomTimeEmb backend.DevicePtr, latentChannels, h, w int) (backend.DevicePtr, error) {
	return u.PredictNoiseDevAdd(dLatents, timestepFloat, dTextEmbeddings, dCustomTimeEmb, nil, latentChannels, h, w)
}

// PredictNoiseDevAdd is PredictNoiseDevICB with the SDXL added conditioning vector
// dAdd (AddEmbedIn floats: pooled text embedding followed by the time-id
// embeddings); nil runs the SD 1.5 program.
func (u *UNetDenoisingRunner) PredictNoiseDevAdd(dLatents backend.DevicePtr, timestepFloat float64,
	dTextEmbeddings, dCustomTimeEmb, dAdd backend.DevicePtr, latentChannels, h, w int) (backend.DevicePtr, error) {
	if u.Driver == nil || u.Engine == nil || dLatents == nil {
		return nil, fmt.Errorf("PredictNoiseDevICB: runner not initialised")
	}
	key := unetGraphKey{latentChannels: latentChannels, h: h, w: w, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, customTemb: dCustomTimeEmb != nil, addCond: dAdd != nil}
	ctrl, ctrlScale, dHint, hintH, hintW := u.controlState()
	if ctrl != nil {
		if hintH != h*8 || hintW != w*8 {
			return nil, fmt.Errorf("PredictNoiseDevICB: control image is %dx%d but the latents are %dx%d (it must be 8x)", hintH, hintW, h, w)
		}
		key.ctrl, key.ctrlScale, key.hintH, key.hintW = ctrl, ctrlScale, hintH, hintW
	}

	u.graphCache.mu.Lock()
	if u.graphCache.entries == nil {
		u.graphCache.entries = map[unetGraphKey]*compiledUNetGraph{}
	}
	entry, ok := u.graphCache.entries[key]
	if !ok {
		built, err := u.buildCompiledUNet(key)
		if err != nil {
			u.graphCache.mu.Unlock()
			return nil, err
		}
		u.graphCache.entries[key] = built
		entry = built
	}
	u.graphCache.mu.Unlock()

	nnCtx := u.gpuCtx()
	stream := nnCtx.DriverContext().Stream

	if err := u.Driver.CommitDeferred(stream); err != nil {
		return nil, fmt.Errorf("PredictNoiseDevICB: flush producers: %w", err)
	}
	if err := u.Driver.SynchronizeDevice(); err != nil {
		return nil, fmt.Errorf("PredictNoiseDevICB: sync producers: %w", err)
	}

	if err := entry.g.StageDevice(u.Driver, entry.latents, dLatents, latentChannels*h*w); err != nil {
		return nil, fmt.Errorf("PredictNoiseDevICB: stage latents: %w", err)
	}

	if key.ctrl != nil {
		if err := entry.g.StageDevice(u.Driver, entry.hint, dHint, 3*hintH*hintW); err != nil {
			return nil, fmt.Errorf("PredictNoiseDevICB: stage control image: %w", err)
		}
	}

	if dCustomTimeEmb != nil {
		if err := entry.g.StageDevice(u.Driver, entry.sinusoid, dCustomTimeEmb,
			int(dCustomTimeEmb.Size()/4)); err != nil {
			return nil, fmt.Errorf("PredictNoiseDevICB: stage time embedding: %w", err)
		}
	} else {
		dSin, serr := u.ts.embed(nnCtx, []float64{timestepFloat}, 320)
		if serr != nil || dSin == nil {
			return nil, fmt.Errorf("PredictNoiseDevICB: timestep embedding: %v", serr)
		}
		defer nnCtx.FreeBuf(dSin)
		if err := entry.g.StageDevice(u.Driver, entry.sinusoid, dSin, 320); err != nil {
			return nil, fmt.Errorf("PredictNoiseDevICB: stage sinusoid: %w", err)
		}
	}

	if dAdd != nil {
		n := int(dAdd.Size() / 4)
		if want := u.initPreResolved().AddEmbedIn; n != want {
			return nil, fmt.Errorf("PredictNoiseDevICB: added conditioning has %d floats, the add_embedding takes %d", n, want)
		}
		if err := entry.g.StageDevice(u.Driver, entry.addCond, dAdd, n); err != nil {
			return nil, fmt.Errorf("PredictNoiseDevICB: stage added conditioning: %w", err)
		}
	}

	if dTextEmbeddings != nil {
		ctxFloats := UNET_GRAPH_SEQ_LEN_KV * u.graphContextDim()
		if have := int(dTextEmbeddings.Size() / 4); have < ctxFloats {
			ctxFloats = have
		}
		if err := entry.g.StageDevice(u.Driver, entry.context, dTextEmbeddings, ctxFloats); err != nil {
			return nil, fmt.Errorf("PredictNoiseDevICB: stage context: %w", err)
		}
	}

	if err := entry.g.Rewind().ExecutePlanned(); err != nil {
		return nil, err
	}

	outBytes := int64(entry.outFloats) * 4
	dOut, err := u.allocBuf(outBytes)
	if err != nil || dOut == nil {
		return nil, fmt.Errorf("PredictNoiseDevICB: alloc output: %v", err)
	}
	if err := u.Driver.MemcpyD2D(dOut, 0, entry.g.View(entry.out, entry.outFloats), 0, outBytes); err != nil {
		u.freeBuf(dOut)
		return nil, fmt.Errorf("PredictNoiseDevICB: read output: %w", err)
	}
	return dOut, nil
}

// --- timestep embedding as a graph region ----------------------------------

// tembGraph is the cached region for the standalone timestep-embedding MLP.
type compiledTembGraph struct {
	g             *ggraph.Graph
	sinusoid, out ggraph.TensorID
	outDim        int
}

// TODO: add comment
func (u *UNetDenoisingRunner) timeEmbeddingViaGraph(nnCtx core.GPUContext, timestepFloat float64) (backend.DevicePtr, error) {
	r := u.initPreResolved()
	if r == nil {
		return nil, fmt.Errorf("time embedding: weights not resolved")
	}
	mod := graphModule(u.Engine)
	if u.Driver == nil || mod == nil {
		return nil, fmt.Errorf("%w: time embedding needs a driver and a loaded module", ggraph.ErrBatchUnsupported)
	}
	if r.TimeEmbed0W == nil || r.TimeEmbed2W == nil {
		return nil, fmt.Errorf("time embedding: weights not resolved")
	}
	const inDim, outDim = 320, 1280
	stream := nnCtx.DriverContext().Stream

	u.tembMu.Lock()
	if u.tembGraph == nil {
		g := ggraph.NewGraph(&ggraph.PlannedExecutor{Driver: u.Driver, Module: mod}, stream)
		var sinusoid, out ggraph.TensorID
		prog, err := graphs.BuildProgram(g, func(bg *graphs.Builder) error {
			sinusoid = bg.P.Pinned("temb_sinusoid", inDim)
			out = bg.P.Pinned("temb_out", outDim)
			t := bg.BuildTimeEmbedding(r, sinusoid, inDim, outDim)
			bg.CopyInto("temb_out", t, out, outDim)
			return nil
		})
		if err != nil {
			u.tembMu.Unlock()
			return nil, err
		}
		if err := g.Materialize(u.Driver, gcompile.PlannedBuffers{}); err != nil {
			u.tembMu.Unlock()
			return nil, err
		}
		g.StartPlanned().AddProgram("temb", prog)
		u.tembGraph = &compiledTembGraph{g: g, sinusoid: sinusoid, out: out, outDim: outDim}
	}
	entry := u.tembGraph
	u.tembMu.Unlock()

	dSin, err := u.ts.embed(nnCtx, []float64{timestepFloat}, inDim)
	if err != nil || dSin == nil {
		return nil, fmt.Errorf("time embedding: sinusoid: %v", err)
	}
	defer nnCtx.FreeBuf(dSin)

	if err := u.Driver.CommitDeferred(stream); err != nil {
		return nil, err
	}
	if err := u.Driver.SynchronizeDevice(); err != nil {
		return nil, err
	}
	if err := entry.g.StageDevice(u.Driver, entry.sinusoid, dSin, inDim); err != nil {
		return nil, fmt.Errorf("time embedding: stage sinusoid: %w", err)
	}
	if err := entry.g.Rewind().ExecutePlanned(); err != nil {
		return nil, err
	}
	dOut, err := nnCtx.AllocBuf(int64(outDim) * 4)
	if err != nil || dOut == nil {
		return nil, fmt.Errorf("time embedding: alloc output: %v", err)
	}
	if err := u.Driver.MemcpyD2D(dOut, 0, entry.g.View(entry.out, outDim), 0, int64(outDim)*4); err != nil {
		nnCtx.FreeBuf(dOut)
		return nil, fmt.Errorf("time embedding: read output: %w", err)
	}
	return dOut, nil
}

// releaseStaleControl drops the compiled programs of ControlNet variants other
// than (keep, scale), so switching or rescaling the ControlNet does not leave
// old programs (and their packed weight copies) resident.
func (c *unetGraphCache) releaseStaleControl(drv backend.GPUDriver, keep *ControlNetRunner, scale float32) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for k, e := range c.entries {
		if k.ctrl != nil && (k.ctrl != keep || k.ctrlScale != scale) {
			e.g.ReleasePools(drv)
			delete(c.entries, k)
		}
	}
}
