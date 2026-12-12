package diffusion

import (
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

const (
	CLIP_SEQ_LEN = 77  // TODO: add info
	CLIP_EMB_DIM = 768 // TODO: add info
)

// ICB execution of the CLIP text encoder, on the shared graph runtime.
//
// Measured on SD1.5 at 512x512 this is ~7.6s of a 45.6s eight-step generation
// (17%) — it runs once per prompt, but "once" is not "free", and its share
// grows as step counts fall.
//
// The token+position embedding lookup happens on the GPU (EncodeTokensDev),
// but is staged into the graph's input pool rather than baked into the
// compiled program: it is a gather of 77 rows keyed by the tokenised prompt,
// i.e. data-dependent indexing that the compiled graph would have to be
// rebuilt for on every prompt. Everything after it — the transformer layers,
// the final norm and (SDXL) the text projection — is one cached region.

type compiledCLIPGraph struct {
	g       *ggraph.Graph
	in, out ggraph.TensorID
	// penult and pooled are the pinned SDXL outputs (INVALID_TENSOR when unused).
	penult, pooled ggraph.TensorID
}

type clipGraphCache struct {
	mu    sync.Mutex
	entry *compiledCLIPGraph
}

func (c *clipGraphCache) release(drv backend.GPUDriver) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.entry != nil {
		c.entry.g.ReleasePools(drv)
		c.entry = nil
	}
}

// ReleaseCompiled drops the compiled encoder, which holds packed copies of the
// weights; it is rebuilt on the next prompt. Call it after the resident weights
// were modified in place (see LoRAManager.Apply).
func (c *CLIPTextEncoder) ReleaseCompiled() {
	c.embMu.Lock()
	c.embProg.Release()
	c.embProg, c.embIn, c.embOut = nil, nil, nil
	c.embMu.Unlock()
	if c.Driver != nil {
		c.graphCache.release(c.Driver)
	}
}

func (c *CLIPTextEncoder) buildCompiledCLIP() (*compiledCLIPGraph, error) {
	cfg := c.cfg()
	r := c.initPreResolved()
	if r == nil {
		return nil, fmt.Errorf("clip graph: weights not resolved")
	}
	mp, ok := c.Engine.(moduleProvider)
	if !ok {
		return nil, fmt.Errorf("clip graph: math engine does not expose Module()")
	}

	exec := &ggraph.PlannedExecutor{Driver: c.Driver, Module: mp.Module()}
	g := ggraph.NewGraph(exec, c.gpuCtx().DriverContext().Stream)

	var in ggraph.TensorID
	outs := &graphs.CLIPOutputs{Final: ggraph.INVALID_TENSOR, Penultimate: ggraph.INVALID_TENSOR, Pooled: ggraph.INVALID_TENSOR}
	prog, err := graphs.BuildProgram(g, func(bg *graphs.Builder) error {
		in = bg.P.Pinned("embeddings", cfg.SeqLen*cfg.Hidden)
		o, berr := bg.BuildCLIPTextEncoderSpec(r, in, graphs.CLIPSpec{
			SeqLen: cfg.SeqLen, EmbDim: cfg.Hidden, MLPHidden: cfg.MLP, Heads: cfg.Heads, Layers: cfg.Layers,
			QuickGELU: !cfg.ExactGELU, ProjDim: cfg.ProjDim, Penultimate: cfg.Penultimate,
		})
		if o != nil {
			outs = o
		}
		return berr
	})
	if err != nil {
		return nil, err
	}
	if err := g.Materialize(c.Driver, gcompile.PlannedBuffers{}); err != nil {
		return nil, err
	}
	g.StartPlanned().AddProgram("clip", prog)

	return &compiledCLIPGraph{g: g, in: in, out: outs.Final, penult: outs.Penultimate, pooled: outs.Pooled}, nil
}

// compiledEntry returns the compiled graph, building it on first use.
func (c *CLIPTextEncoder) compiledEntry() (*compiledCLIPGraph, error) {
	c.graphCache.mu.Lock()
	defer c.graphCache.mu.Unlock()
	if c.graphCache.entry == nil {
		built, err := c.buildCompiledCLIP()
		if err != nil {
			return nil, err
		}
		c.graphCache.entry = built
	}
	return c.graphCache.entry, nil
}

// TODO: add comment
func (c *CLIPTextEncoder) runCLIPGraph(dEmbeddings backend.DevicePtr) (backend.DevicePtr, error) {
	final, _, _, err := c.runCLIPGraphOutputs(dEmbeddings, -1)
	return final, err
}

// runCLIPGraphOutputs stages the embeddings, executes the encoder and copies the
// outputs into fresh buffers the caller frees: the final-norm hidden state (only
// in the default mode; nil in the SDXL mode), and in the SDXL mode the
// penultimate hidden state and, with a text projection, the projected row at
// position eos.
func (c *CLIPTextEncoder) runCLIPGraphOutputs(dEmbeddings backend.DevicePtr, eos int) (final, penult, pooled backend.DevicePtr, err error) {
	cfg := c.cfg()
	entry, err := c.compiledEntry()
	if err != nil {
		return nil, nil, nil, err
	}

	n := cfg.SeqLen * cfg.Hidden
	if err := entry.g.StageDevice(c.Driver, entry.in, dEmbeddings, n); err != nil {
		return nil, nil, nil, fmt.Errorf("clip graph: stage embeddings: %w", err)
	}
	if err := entry.g.Rewind().ExecutePlanned(); err != nil {
		return nil, nil, nil, err
	}

	nnCtx := c.gpuCtx()
	copyOut := func(id ggraph.TensorID, srcFloats, srcOffFloats, floats int) (backend.DevicePtr, error) {
		d, aerr := nnCtx.AllocBuf(int64(floats) * 4)
		if aerr != nil || d == nil {
			return nil, fmt.Errorf("clip graph: alloc output: %v", aerr)
		}
		if cerr := c.Driver.MemcpyD2D(d, 0, entry.g.View(id, srcFloats), int64(srcOffFloats)*4, int64(floats)*4); cerr != nil {
			nnCtx.FreeBuf(d)
			return nil, fmt.Errorf("clip graph: read output: %w", cerr)
		}
		return d, nil
	}
	if !cfg.Penultimate {
		final, err = copyOut(entry.out, n, 0, n)
		return final, nil, nil, err
	}
	penult, err = copyOut(entry.penult, n, 0, n)
	if err != nil {
		return nil, nil, nil, err
	}
	if cfg.ProjDim > 0 {
		pooled, err = copyOut(entry.pooled, cfg.SeqLen*cfg.ProjDim, eos*cfg.ProjDim, cfg.ProjDim)
		if err != nil {
			nnCtx.FreeBuf(penult)
			return nil, nil, nil, err
		}
	}
	return nil, penult, pooled, nil
}
